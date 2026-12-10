// Index::Impl: public operations, search paths and the private maintenance jobs.
//
// Concurrency
//   - writers (Insert / Upsert / Update* / Delete) and maintenance jobs are serialized by m_write;
//   - readers load the current layout with one atomic shared_ptr load and never take m_write;
//   - the id map has its own reader/writer lock (only Get / Contains read it).
//
// Writer-side bookkeeping (under m_write): m_slotPart[slot] = partition holding the slot's entry (-1 none, kSnapshot
// = captured by a running flat -> partitioned switch), m_meta[pid] = deleted entries still in the partition.
#include "reflexdb/reflexdb.h"

#include "layout.h"
#include "rabitq.h"
#include "simd.h"
#include "store.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <execinfo.h>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace reflexdb
{

std::string Status::ToString() const
{
    static const char *names[] = {"OK", "InvalidArgument", "NotFound", "AlreadyExists", "CapacityExceeded"};
    std::string s = names[(int)m_code];
    if (!m_msg.empty()) s += ": " + m_msg;
    return s;
}

namespace
{
constexpr std::int32_t kNoPart = -1, kSnapshot = -2;
constexpr float kInf = std::numeric_limits<float>::max();

std::uint64_t NowNs()
{
    return (std::uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}
std::uint32_t RoundUp32(std::uint64_t p_n) { return (std::uint32_t)((p_n + 31) / 32 * 32); }

// k smallest (distance, slot) pairs, with a threshold that prunes once enough are held
struct TopK
{
    std::vector<std::pair<float, std::uint32_t>> &v;
    std::size_t kq;
    float thr = kInf;
    TopK(std::vector<std::pair<float, std::uint32_t>> &p_v, std::size_t p_kq) : v(p_v), kq(p_kq) { v.clear(); }
    void Push(float p_d, std::uint32_t p_s)
    {
        v.emplace_back(p_d, p_s);
        if (v.size() >= 4 * kq)
        {
            std::nth_element(v.begin(), v.begin() + (kq - 1), v.end());
            v.resize(kq);
            thr = v[kq - 1].first;
        }
    }
};

enum class JobKind
{
    kTransition,
    kSplit,
    kRebuild,
};
struct Job
{
    JobKind kind;
    std::int32_t part;
};
} // namespace

class Index::Impl
{
  public:
    explicit Impl(const Options &p_opt);
    ~Impl();

    Status Put(std::uint64_t p_id, const float *p_vec, std::string_view p_value, std::uint64_t p_ts, bool p_allowNew, bool p_allowExisting);
    Status UpdateVector(std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts);
    Status UpdateValue(std::uint64_t p_id, std::string_view p_value, std::uint64_t p_ts);
    Status Delete(std::uint64_t p_id);
    Status Get(std::uint64_t p_id, Record *p_out) const;
    bool Contains(std::uint64_t p_id) const;
    Status Search(const float *p_q, std::uint32_t p_k, std::vector<Hit> *p_out, const SearchParams &p_params) const;
    Stats GetStats() const;
    void WaitIdle();

    Options m_opt;

  private:
    // ---- helpers (m_write held unless noted)
    const float *Prepared(const float *p_v, std::vector<float> &p_buf) const; // normalized copy for kCosine (any thread)
    std::uint64_t MemoryTotalLocked() const;
    Status CheckCapacity(bool p_newRecord, std::size_t p_extraBytes) const;
    std::shared_ptr<const std::string> MakeValue(std::string_view p_v) const;
    std::uint32_t NewSlot(std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts, std::shared_ptr<const std::string> p_value, Status *p_st);
    void AddToIndex(std::uint32_t p_slot);   // add a stored, not yet published slot to the index
    void Unindex(std::uint32_t p_slot);  // the slot was killed: account for it
    void SetSlotPart(std::uint32_t p_slot, std::int32_t p_part);
    std::int32_t SlotPart(std::uint32_t p_slot) const { return p_slot < m_slotPart.size() ? m_slotPart[p_slot] : kNoPart; }

    LayoutPtr Current() const { return std::atomic_load_explicit(&m_layout, std::memory_order_acquire); }
    void Publish(LayoutPtr p_next);
    LayoutPtr NextLayout(bool p_routingChanged); // a copy of the current layout to modify, carrying the pending retirements
    std::shared_ptr<const Routing> BuildRouting(const std::vector<PartitionPtr> &p_parts) const;

    PartitionPtr NewPartition(CentrePtr p_centre, std::uint64_t p_cap);
    CentrePtr MakeCentre(const float *p_c) const;
    void CopyEntry(Partition &p_dst, const Partition &p_src, std::uint32_t p_i);
    void EncodeEntry(Partition &p_dst, std::uint32_t p_slot, std::vector<float> &p_work) const; // dst is not yet shared, or the caller publishes count after
    void Append(std::int32_t p_part, std::uint32_t p_slot);
    std::int32_t NearestPart(const Layout &p_l, const float *p_v, std::int32_t p_exclude = -1) const;

    // ---- maintenance
    void Enqueue(JobKind p_kind, std::int32_t p_part);
    void AfterWrite();      // run queued jobs (inline mode) or wake the worker
    void RunJob(const Job &p_job, std::unique_lock<std::mutex> &p_wlock);
    void Transition(std::unique_lock<std::mutex> &p_wlock);
    void Split(std::int32_t p_part, std::unique_lock<std::mutex> &p_wlock);
    void UnlockForWork(std::unique_lock<std::mutex> &p_wlock);
    void RelockAfterWork(std::unique_lock<std::mutex> &p_wlock);
    void Rebuild(std::int32_t p_part);
    void Merge(std::int32_t p_part);
    void TwoMeans(const std::vector<std::uint32_t> &p_slots, std::vector<float> &p_c0, std::vector<float> &p_c1, std::vector<std::uint8_t> &p_side) const;
    void KMeans(const std::vector<std::uint32_t> &p_slots, std::uint32_t p_k, std::vector<float> &p_centres, std::vector<std::uint32_t> &p_assign) const;
    void Worker();

    // ---- search paths (any thread)
    void SearchAll(const float *p_q, std::uint32_t p_k, std::vector<std::pair<float, std::uint32_t>> &p_cand) const;
    void SearchVectors(const Layout &p_l, const float *p_q, std::uint32_t p_k, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_cand) const;
    void SearchCodes(const Layout &p_l, const float *p_q, std::uint32_t p_k, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_cand) const;
    void Route(const Layout &p_l, const float *p_q, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_order) const;

    std::uint32_t m_dim;
    bool m_codes = false;
    const simd::Kernels *m_k = nullptr;
    RaBitQ m_codec;

    std::atomic<std::uint64_t> m_partBytes{0};
    RecordStore m_store;
    LayoutPtr m_layout; // accessed with atomic_load / atomic_store only

    mutable std::shared_mutex m_idLock;
    std::unordered_map<std::uint64_t, std::uint32_t> m_ids;

    std::mutex m_write;
    // set while the maintenance worker waits for m_write: writers step aside so a commit is not starved by a stream of
    // inserts (std::mutex is not fair)
    std::atomic<bool> m_maintWaiting{false};
    std::unique_lock<std::mutex> LockWrite()
    {
        while (m_maintWaiting.load(std::memory_order_acquire)) std::this_thread::yield();
        return std::unique_lock<std::mutex>(m_write);
    }
    std::vector<std::int32_t> m_slotPart;
    struct PartMeta
    {
        std::uint32_t dead = 0;
        bool splitQueued = false, rebuildQueued = false;
    };
    std::vector<PartMeta> m_meta;
    std::vector<std::int32_t> m_freeParts;
    std::vector<std::uint32_t> m_pendingRetire;
    std::vector<float> m_work;
    std::atomic<std::uint64_t> m_live{0};

    // flat -> partitioned switch
    bool m_transitionQueued = false, m_transitionRunning = false;
    std::vector<std::uint32_t> m_transitionLog;      // slots indexed while the switch was being built
    std::vector<std::uint32_t> m_transitionDeferred; // slots deleted meanwhile, released at the commit

    // jobs
    mutable std::mutex m_jobLock;
    std::condition_variable m_jobCv, m_idleCv;
    std::deque<Job> m_jobs;
    int m_running = 0;
    bool m_stop = false;
    std::thread m_worker;

    std::atomic<std::uint64_t> m_nTransitions{0}, m_nSplits{0}, m_nMerges{0}, m_nRebuilds{0}, m_nReassigned{0};
    // time maintenance holds the writer lock (what a concurrent insert may wait for)
    std::chrono::steady_clock::time_point m_lockSince;
    std::atomic<std::uint64_t> m_lockMaxUs{0}, m_lockTotalUs{0};
    void LockHeld(); // account the hold that ends now
    const char *m_jobName = "", *m_lockPhase = "";
};

// =====================================================================================================================
// construction
// =====================================================================================================================

Index::Impl::Impl(const Options &p_opt) : m_opt(p_opt), m_dim(p_opt.dim), m_store(p_opt.dim)
{
    m_k = &simd::GetKernels(m_opt.isa);
    m_codes = m_opt.payload == Payload::kCodes || (m_opt.payload == Payload::kAuto && m_dim > m_opt.code_min_dim);
    if (m_codes) m_codec.Init(m_dim, m_opt.seed);
    m_work.resize((std::size_t)2 * (m_codes ? m_codec.Padded() : m_dim));
    auto l = std::make_shared<Layout>();
    l->store = &m_store;
    std::atomic_store(&m_layout, l);
    if (m_opt.maintenance == Maintenance::kBackground) m_worker = std::thread([this] { Worker(); });
}

Index::Impl::~Impl()
{
    {
        std::lock_guard<std::mutex> lk(m_jobLock);
        m_stop = true;
    }
    m_jobCv.notify_all();
    if (m_worker.joinable()) m_worker.join();
    std::atomic_store(&m_layout, LayoutPtr());
}

// =====================================================================================================================
// helpers
// =====================================================================================================================

const float *Index::Impl::Prepared(const float *p_v, std::vector<float> &p_buf) const
{
    if (m_opt.metric != Metric::kCosine) return p_v;
    p_buf.assign(p_v, p_v + m_dim);
    const float n2 = m_k->dot(p_v, p_v, m_dim);
    if (n2 > 0)
    {
        const float s = 1.0f / std::sqrt(n2);
        for (float &x : p_buf) x *= s;
    }
    return p_buf.data();
}

std::uint64_t Index::Impl::MemoryTotalLocked() const
{
    return m_store.ChunkBytes() + m_store.ValueBytes() + m_partBytes.load(std::memory_order_relaxed) + m_ids.size() * 48 +
           m_ids.bucket_count() * 8 + m_slotPart.capacity() * 4 + m_meta.capacity() * sizeof(PartMeta);
}

Status Index::Impl::CheckCapacity(bool p_newRecord, std::size_t p_extraBytes) const
{
    if (p_newRecord && m_opt.max_records && m_live.load() >= m_opt.max_records)
        return Status(StatusCode::kCapacityExceeded, "max_records reached");
    if (m_opt.max_memory_bytes && MemoryTotalLocked() + p_extraBytes + m_store.NextAllocCost() > m_opt.max_memory_bytes)
        return Status(StatusCode::kCapacityExceeded, "max_memory_bytes reached");
    return Status::Ok();
}

std::shared_ptr<const std::string> Index::Impl::MakeValue(std::string_view p_v) const
{
    if (p_v.empty()) return nullptr;
    return std::make_shared<const std::string>(p_v);
}

void Index::Impl::SetSlotPart(std::uint32_t p_slot, std::int32_t p_part)
{
    if (p_slot >= m_slotPart.size()) m_slotPart.resize(std::max<std::size_t>((std::size_t)p_slot + 1, m_slotPart.size() * 2), kNoPart);
    m_slotPart[p_slot] = p_part;
}

CentrePtr Index::Impl::MakeCentre(const float *p_c) const
{
    auto c = std::make_shared<Centre>();
    c->c.assign(p_c, p_c + m_dim);
    c->c2 = m_k->dot(p_c, p_c, m_dim);
    if (m_codes)
    {
        c->crot.resize(m_codec.Padded());
        m_codec.Rot().Apply(p_c, c->crot.data());
    }
    return c;
}

PartitionPtr Index::Impl::NewPartition(CentrePtr p_centre, std::uint64_t p_cap)
{
    auto p = std::make_shared<Partition>();
    const std::uint32_t cap = RoundUp32(std::max<std::uint64_t>(p_cap, 32));
    auto align = [](std::size_t b) { return (b + 63) / 64 * 64; };
    const std::size_t bSlots = align((std::size_t)cap * 4);
    const std::size_t bVecs = m_codes ? 0 : align((std::size_t)cap * m_dim * 4);
    const std::size_t bScal = m_codes ? align((std::size_t)cap * 4) : 0;
    const std::size_t bSigns = m_codes ? align((std::size_t)cap * m_codec.Bytes()) : 0;
    p->bytes = bSlots + bVecs + 3 * bScal + bSigns;
    p->mem = std::aligned_alloc(64, p->bytes);
    char *m = (char *)p->mem;
    p->slots = (std::uint32_t *)m; m += bSlots;
    if (m_codes)
    {
        p->r2 = (float *)m; m += bScal;
        p->g = (float *)m; m += bScal;
        p->fc = (float *)m; m += bScal;
        p->signs = (std::uint8_t *)m;
    }
    else
        p->vecs = (float *)m;
    p->cap = cap;
    p->centre = std::move(p_centre);
    p->acct = &m_partBytes;
    m_partBytes.fetch_add(p->bytes + sizeof(Partition), std::memory_order_relaxed);
    p->bytes += sizeof(Partition);
    return p;
}

// the entry of p_src (same centre as p_dst) appended to p_dst; p_dst is not visible to readers yet
void Index::Impl::CopyEntry(Partition &p_dst, const Partition &p_src, std::uint32_t p_i)
{
    const std::uint32_t k = p_dst.count.load(std::memory_order_relaxed);
    p_dst.slots[k] = p_src.slots[p_i];
    if (m_codes)
    {
        p_dst.r2[k] = p_src.r2[p_i]; p_dst.g[k] = p_src.g[p_i]; p_dst.fc[k] = p_src.fc[p_i];
        const std::uint32_t B = m_codec.Bytes();
        const std::uint8_t *si = p_src.signs + (std::size_t)(p_i >> 5) * B * 32 + (p_i & 31);
        std::uint8_t *so = p_dst.signs + (std::size_t)(k >> 5) * B * 32 + (k & 31);
        for (std::uint32_t b = 0; b < B; b++) so[(std::size_t)b * 32] = si[(std::size_t)b * 32];
    }
    else
        std::memcpy(p_dst.vecs + (std::size_t)k * m_dim, p_src.vecs + (std::size_t)p_i * m_dim, sizeof(float) * m_dim);
    p_dst.count.store(k + 1, std::memory_order_release);
}

// the record in p_slot appended to p_dst, encoded against p_dst's centre; count is published with release
void Index::Impl::EncodeEntry(Partition &p_dst, std::uint32_t p_slot, std::vector<float> &p_work) const
{
    const std::uint32_t k = p_dst.count.load(std::memory_order_relaxed);
    const float *v = m_store.Vec(p_slot);
    p_dst.slots[k] = p_slot;
    if (m_codes)
    {
        const std::uint32_t B = m_codec.Bytes();
        std::uint8_t *so = p_dst.signs + (std::size_t)(k >> 5) * B * 32 + (k & 31);
        if (p_work.size() < 2 * (std::size_t)m_codec.Padded()) p_work.resize(2 * (std::size_t)m_codec.Padded());
        m_codec.Encode(v, p_dst.centre->c.data(), p_dst.centre->crot.data(), &p_dst.r2[k], &p_dst.g[k], &p_dst.fc[k], so, 32, p_work.data());
    }
    else
        std::memcpy(p_dst.vecs + (std::size_t)k * m_dim, v, sizeof(float) * m_dim);
    p_dst.count.store(k + 1, std::memory_order_release);
}

std::shared_ptr<const Routing> Index::Impl::BuildRouting(const std::vector<PartitionPtr> &p_parts) const
{
    auto r = std::make_shared<Routing>();
    for (std::size_t p = 0; p < p_parts.size(); p++)
    {
        if (!p_parts[p]) continue;
        r->part.push_back((std::uint32_t)p);
        r->cen.insert(r->cen.end(), p_parts[p]->centre->c.begin(), p_parts[p]->centre->c.end());
        r->c2.push_back(p_parts[p]->centre->c2);
    }
    return r;
}

LayoutPtr Index::Impl::NextLayout(bool p_routingChanged)
{
    LayoutPtr cur = Current();
    auto l = std::make_shared<Layout>();
    l->partitioned = cur->partitioned;
    l->parts = cur->parts;
    l->routing = cur->routing;
    l->store = &m_store;
    (void)p_routingChanged;
    return l;
}

void Index::Impl::Publish(LayoutPtr p_next)
{
    if (p_next->partitioned) p_next->routing = BuildRouting(p_next->parts);
    p_next->retired.insert(p_next->retired.end(), m_pendingRetire.begin(), m_pendingRetire.end());
    m_pendingRetire.clear();
    for (std::uint32_t s : p_next->retired) SetSlotPart(s, kNoPart);
    {
        static const bool s_check = std::getenv("REFLEXDB_CHECK_RELEASE") != nullptr;
        if (s_check)
        {
            std::unordered_set<std::uint32_t> seen;
            for (std::uint32_t s : p_next->retired)
                if (m_store.IsLive(s) || !seen.insert(s).second)
                {
                    std::fprintf(stderr, "[reflexdb] BUG at publish: slot %u %s (id %llu)\n", s, m_store.IsLive(s) ? "live" : "listed twice", (unsigned long long)m_store.Id(s));
                    void *bt[32];
                    backtrace_symbols_fd(bt, backtrace(bt, 32), 2);
                    std::abort();
                }
        }
    }
    LayoutPtr cur = Current();
    cur->newer = p_next;
    std::atomic_store_explicit(&m_layout, p_next, std::memory_order_release);
}

std::int32_t Index::Impl::NearestPart(const Layout &p_l, const float *p_v, std::int32_t p_exclude) const
{
    std::int32_t best = -1;
    float bd = kInf;
    for (std::size_t p = 0; p < p_l.parts.size(); p++)
    {
        if (!p_l.parts[p] || (std::int32_t)p == p_exclude) continue;
        const float d = m_k->l2(p_v, p_l.parts[p]->centre->c.data(), m_dim);
        if (d < bd) { bd = d; best = (std::int32_t)p; }
    }
    return best;
}

// append to the current object of the partition; a full partition is first replaced by a larger copy
void Index::Impl::Append(std::int32_t p_part, std::uint32_t p_slot)
{
    LayoutPtr cur = Current();
    Partition *p = cur->parts[p_part].get();
    if (p->count.load(std::memory_order_relaxed) == p->cap)
    {
        PartitionPtr g = NewPartition(p->centre, (std::uint64_t)p->cap * 2);
        const std::uint32_t n = p->count.load(std::memory_order_relaxed);
        for (std::uint32_t i = 0; i < n; i++) CopyEntry(*g, *p, i);
        LayoutPtr next = NextLayout(false);
        next->parts[p_part] = g;
        EncodeEntry(*g, p_slot, m_work);
        Publish(next);
    }
    else
        EncodeEntry(*p, p_slot, m_work);
    SetSlotPart(p_slot, p_part);
    if (Current()->parts[p_part]->count.load(std::memory_order_relaxed) > m_opt.partition_limit) Enqueue(JobKind::kSplit, p_part);
}

void Index::Impl::AddToIndex(std::uint32_t p_slot)
{
    LayoutPtr cur = Current();
    if (cur->partitioned)
    {
        Append(NearestPart(*cur, m_store.Vec(p_slot)), p_slot);
        return;
    }
    SetSlotPart(p_slot, kNoPart);
    if (m_transitionRunning) m_transitionLog.push_back(p_slot);
}

void Index::Impl::Unindex(std::uint32_t p_slot)
{
    const std::int32_t part = SlotPart(p_slot);
    if (part == kSnapshot) return; // captured by the running switch; accounted for when it commits
    if (part >= 0)
    {
        PartMeta &m = m_meta[part];
        m.dead++;
        const std::uint32_t n = Current()->parts[part]->count.load(std::memory_order_relaxed);
        if ((std::uint64_t)m.dead * 100 >= (std::uint64_t)m_opt.dead_rebuild_percent * n) Enqueue(JobKind::kRebuild, part);
        return;
    }
    // in no partition: no layout can lead to it after the next publish. During a flat -> partitioned switch the
    // slot may already be encoded in a partition being built: keep it until the switch commits.
    if (m_transitionRunning) { m_transitionDeferred.push_back(p_slot); return; }
    m_pendingRetire.push_back(p_slot);
    if (m_pendingRetire.size() >= 64) Publish(NextLayout(false));
}

std::uint32_t Index::Impl::NewSlot(std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts, std::shared_ptr<const std::string> p_value, Status *p_st)
{
    std::uint32_t s;
    if (!m_store.Allocate(&s))
    {
        *p_st = Status(StatusCode::kCapacityExceeded, "out of memory for the record store");
        return 0;
    }
    m_store.Write(s, p_id, p_vec, p_ts, std::move(p_value));
    AddToIndex(s);
    m_store.Publish(s);
    *p_st = Status::Ok();
    return s;
}

// =====================================================================================================================
// public writes
// =====================================================================================================================

Status Index::Impl::Put(std::uint64_t p_id, const float *p_vec, std::string_view p_value, std::uint64_t p_ts, bool p_allowNew, bool p_allowExisting)
{
    if (!p_vec) return Status(StatusCode::kInvalidArgument, "null vector");
    for (std::uint32_t j = 0; j < m_dim; j++)
        if (!std::isfinite(p_vec[j])) return Status(StatusCode::kInvalidArgument, "non-finite vector component");
    std::vector<float> buf;
    const float *v = Prepared(p_vec, buf);
    const std::uint64_t ts = p_ts ? p_ts : NowNs();
    {
        auto wl = LockWrite();
        auto it = m_ids.find(p_id);
        const bool exists = it != m_ids.end();
        if (exists && !p_allowExisting) return Status(StatusCode::kAlreadyExists);
        if (!exists && !p_allowNew) return Status(StatusCode::kNotFound);
        Status st = CheckCapacity(!exists, (std::size_t)m_dim * 4 + p_value.size());
        if (!st.ok()) return st;
        const std::uint32_t s = NewSlot(p_id, v, ts, MakeValue(p_value), &st);
        if (!st.ok()) return st;
        std::uint32_t old = 0;
        {
            std::unique_lock<std::shared_mutex> il(m_idLock);
            if (exists) old = it->second;
            m_ids[p_id] = s;
        }
        if (exists)
        {
            m_store.Kill(old);
            Unindex(old);
        }
        else
        {
            m_live.fetch_add(1, std::memory_order_relaxed);
            if (!Current()->partitioned && !m_transitionQueued && !m_transitionRunning && m_opt.flat_threshold &&
                m_live.load() >= m_opt.flat_threshold)
                Enqueue(JobKind::kTransition, -1);
        }
    }
    AfterWrite();
    return Status::Ok();
}

Status Index::Impl::UpdateVector(std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts)
{
    if (!p_vec) return Status(StatusCode::kInvalidArgument, "null vector");
    for (std::uint32_t j = 0; j < m_dim; j++)
        if (!std::isfinite(p_vec[j])) return Status(StatusCode::kInvalidArgument, "non-finite vector component");
    std::vector<float> buf;
    const float *v = Prepared(p_vec, buf);
    const std::uint64_t ts = p_ts ? p_ts : NowNs();
    {
        auto wl = LockWrite();
        auto it = m_ids.find(p_id);
        if (it == m_ids.end()) return Status(StatusCode::kNotFound);
        const std::uint32_t old = it->second;
        Status st = CheckCapacity(false, (std::size_t)m_dim * 4);
        if (!st.ok()) return st;
        const std::uint32_t s = NewSlot(p_id, v, ts, m_store.Value(old), &st);
        if (!st.ok()) return st;
        {
            std::unique_lock<std::shared_mutex> il(m_idLock);
            it->second = s;
        }
        m_store.Kill(old);
        Unindex(old);
    }
    AfterWrite();
    return Status::Ok();
}

Status Index::Impl::UpdateValue(std::uint64_t p_id, std::string_view p_value, std::uint64_t p_ts)
{
    auto wl = LockWrite();
    auto it = m_ids.find(p_id);
    if (it == m_ids.end()) return Status(StatusCode::kNotFound);
    auto cur = m_store.Value(it->second);
    if (p_value.size() > (cur ? cur->size() : 0))
    {
        Status st = CheckCapacity(false, p_value.size());
        if (!st.ok()) return st;
    }
    m_store.SetValue(it->second, MakeValue(p_value), p_ts ? p_ts : NowNs());
    return Status::Ok();
}

Status Index::Impl::Delete(std::uint64_t p_id)
{
    {
        auto wl = LockWrite();
        std::uint32_t s;
        {
            std::unique_lock<std::shared_mutex> il(m_idLock);
            auto it = m_ids.find(p_id);
            if (it == m_ids.end()) return Status(StatusCode::kNotFound);
            s = it->second;
            m_ids.erase(it);
        }
        m_store.Kill(s);
        m_live.fetch_sub(1, std::memory_order_relaxed);
        Unindex(s);
    }
    AfterWrite();
    return Status::Ok();
}

Status Index::Impl::Get(std::uint64_t p_id, Record *p_out) const
{
    // the id lock keeps the slot from being deleted (and so reused) while it is copied
    std::shared_lock<std::shared_mutex> il(m_idLock);
    auto it = m_ids.find(p_id);
    if (it == m_ids.end()) return Status(StatusCode::kNotFound);
    const std::uint32_t s = it->second;
    p_out->id = p_id;
    p_out->timestamp = m_store.Timestamp(s);
    const float *v = m_store.Vec(s);
    p_out->vector.assign(v, v + m_dim);
    auto val = m_store.Value(s);
    p_out->value = val ? *val : std::string();
    return Status::Ok();
}

bool Index::Impl::Contains(std::uint64_t p_id) const
{
    std::shared_lock<std::shared_mutex> il(m_idLock);
    return m_ids.count(p_id) != 0;
}

// =====================================================================================================================
// search
// =====================================================================================================================

Status Index::Impl::Search(const float *p_q, std::uint32_t p_k, std::vector<Hit> *p_out, const SearchParams &p_params) const
{
    if (!p_q || !p_out) return Status(StatusCode::kInvalidArgument, "null argument");
    p_out->clear();
    if (p_k == 0) return Status::Ok();
    std::vector<float> buf;
    const float *q = Prepared(p_q, buf);
    LayoutPtr l = Current(); // held to the end: keeps every slot reachable from it from being reused
    static thread_local std::vector<std::pair<float, std::uint32_t>> t_cand;
    const std::uint64_t live = m_live.load(std::memory_order_relaxed);
    const bool exact = !l->partitioned || p_params.exact || live <= m_opt.scan_below ||
                       (std::uint64_t)p_k * 100 >= (std::uint64_t)m_opt.scan_share_percent * live;
    const std::uint32_t nprobe = p_params.nprobe ? p_params.nprobe : m_opt.nprobe;
    if (exact) SearchAll(q, p_k, t_cand);
    else if (m_codes) SearchCodes(*l, q, p_k, nprobe, t_cand);
    else SearchVectors(*l, q, p_k, nprobe, t_cand);

    // live records only, one hit per id (a record whose vector is being replaced can be seen twice for a moment)
    std::sort(t_cand.begin(), t_cand.end());
    static thread_local std::unordered_set<std::uint64_t> t_seen;
    t_seen.clear();
    const bool cosine = m_opt.metric == Metric::kCosine;
    for (const auto &c : t_cand)
    {
        if (p_out->size() >= p_k) break;
        const std::uint32_t s = c.second;
        if (!m_store.IsLive(s)) continue;
        const std::uint64_t id = m_store.Id(s);
        if (!t_seen.insert(id).second) continue;
        Hit h;
        h.id = id;
        h.distance = cosine ? 0.5f * c.first : c.first;
        h.timestamp = m_store.Timestamp(s);
        if (p_params.with_values)
        {
            auto v = m_store.Value(s);
            if (v) h.value = *v;
        }
        p_out->push_back(std::move(h));
    }
    return Status::Ok();
}

void Index::Impl::SearchAll(const float *p_q, std::uint32_t p_k, std::vector<std::pair<float, std::uint32_t>> &p_cand) const
{
    const std::size_t kq = (std::size_t)p_k + p_k / 4 + 16;
    TopK top(p_cand, kq);
    const std::uint32_t hwm = m_store.HighWater();
    for (std::uint32_t s = 0; s < hwm; s++)
    {
        if (!m_store.IsLive(s)) continue;
        const float d = m_k->l2(p_q, m_store.Vec(s), m_dim);
        if (d < top.thr) top.Push(d, s);
    }
}

void Index::Impl::Route(const Layout &p_l, const float *p_q, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_order) const
{
    const Routing &r = *p_l.routing;
    const std::size_t rows = r.part.size();
    p_order.resize(rows);
    const float q2 = m_k->dot(p_q, p_q, m_dim);
    for (std::size_t i = 0; i < rows; i++)
        p_order[i] = {q2 + r.c2[i] - 2.0f * m_k->dot(p_q, r.cen.data() + i * m_dim, m_dim), r.part[i]};
    const std::size_t probe = std::min<std::size_t>(rows, std::max<std::uint32_t>(1, p_nprobe));
    std::partial_sort(p_order.begin(), p_order.begin() + probe, p_order.end());
    p_order.resize(probe);
}

void Index::Impl::SearchVectors(const Layout &p_l, const float *p_q, std::uint32_t p_k, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_cand) const
{
    static thread_local std::vector<std::pair<float, std::uint32_t>> t_order;
    Route(p_l, p_q, p_nprobe, t_order);
    const std::size_t kq = (std::size_t)p_k + p_k / 4 + 16;
    TopK top(p_cand, kq);
    for (const auto &o : t_order)
    {
        const Partition &p = *p_l.parts[o.second];
        const std::uint32_t n = p.count.load(std::memory_order_acquire);
        const float *x = p.vecs;
        for (std::uint32_t i = 0; i < n; i++, x += m_dim)
        {
            const float d = m_k->l2(p_q, x, m_dim);
            if (d < top.thr && m_store.IsLive(p.slots[i])) top.Push(d, p.slots[i]);
        }
    }
}

// Coded search:
//   1. estimates of every entry of the nprobe nearest partitions (FastScan over 32-entry blocks);
//   2. entries that may be among the k nearest within the error bar: lower bound (estimate - bar) <= tau, tau = the
//      kq-th smallest upper bound (estimate + bar); at most rerank_factor * k + rerank_per_probe * nprobe, best lower
//      bounds first;
//   3. exact distances for those, from the record store.
void Index::Impl::SearchCodes(const Layout &p_l, const float *p_q, std::uint32_t p_k, std::uint32_t p_nprobe, std::vector<std::pair<float, std::uint32_t>> &p_cand) const
{
    static thread_local std::vector<std::pair<float, std::uint32_t>> t_order;
    static thread_local RaBitQ::Query t_query;
    static thread_local std::vector<float> t_est, t_tmp, t_ub;
    static thread_local std::vector<int> t_idx;
    struct Seg { const Partition *p; std::uint32_t off, n; float dq; };
    static thread_local std::vector<Seg> t_seg;
    struct Cand { float e; float bar; std::uint32_t seg, i; };
    static thread_local std::vector<Cand> t_c;

    Route(p_l, p_q, p_nprobe, t_order);
    m_codec.Prepare(p_q, &t_query);
    const std::uint32_t B = m_codec.Bytes();
    t_seg.clear();
    std::uint32_t total = 0;
    alignas(64) std::uint16_t acc[32];
    for (const auto &o : t_order)
    {
        const Partition &p = *p_l.parts[o.second];
        const std::uint32_t n = p.count.load(std::memory_order_acquire);
        if (n == 0) continue;
        const float dq = m_k->l2(p_q, p.centre->c.data(), m_dim);
        if (t_est.size() < (std::size_t)total + RoundUp32(n)) t_est.resize(((std::size_t)total + RoundUp32(n)) * 2);
        float *e = t_est.data() + total;
        const std::uint8_t *blk = p.signs;
        for (std::uint32_t base = 0; base < n; base += 32, blk += (std::size_t)B * 32)
        {
            m_k->block_sums(blk, t_query.nib.data(), t_query.nib512.data(), (int)B, acc);
            for (int s = 0; s < 32; s++)
                e[base + s] = p.r2[base + s] + dq - p.g[base + s] * (t_query.bias + t_query.scale * (float)acc[s] - p.fc[base + s]);
        }
        t_seg.push_back({&p, total, n, dq});
        total += n; // the next partition overwrites this one's padding
    }
    const std::size_t kq = (std::size_t)p_k + p_k / 4 + 16;
    const bool exact = m_opt.code_eps > 0;
    auto barOf = [&](std::uint32_t seg, std::uint32_t i) {
        const Seg &sg = t_seg[seg];
        return exact ? m_opt.code_eps * m_codec.BarCoef(sg.p->r2[i], sg.p->g[i]) * std::sqrt(std::max(sg.dq, 0.0f)) : 0.0f;
    };
    // entries with estimate <= limit (live only)
    auto collect = [&](float p_limit) {
        t_c.clear();
        for (std::uint32_t g = 0; g < t_seg.size(); g++)
        {
            const Seg &sg = t_seg[g];
            if (t_idx.size() < (std::size_t)sg.n + 16) t_idx.resize((std::size_t)sg.n + 16);
            const int m = m_k->collect_le(t_est.data() + sg.off, (int)sg.n, p_limit, t_idx.data());
            for (int j = 0; j < m; j++)
            {
                const std::uint32_t i = (std::uint32_t)t_idx[j];
                if (!m_store.IsLive(sg.p->slots[i])) continue;
                t_c.push_back({t_est[sg.off + i], 0.0f, g, i});
            }
        }
    };
    // a set holding the p_kx smallest estimates without ranking all: a limit from every 8th estimate, aimed at ~3 p_kx
    auto collectTop = [&](std::size_t p_kx) {
        float limit = kInf;
        if (total > 8 * p_kx)
        {
            t_tmp.clear();
            for (const Seg &sg : t_seg)
                for (std::uint32_t i = 0; i < sg.n; i += 8) t_tmp.push_back(t_est[sg.off + i]);
            const std::size_t pos = std::min(t_tmp.size() - 1, (3 * p_kx) / 8 + 8);
            std::nth_element(t_tmp.begin(), t_tmp.begin() + pos, t_tmp.end());
            limit = t_tmp[pos];
        }
        collect(limit);
        if (t_c.size() < p_kx && limit < kInf) { limit = kInf; collect(limit); }
        return limit;
    };
    auto byE = [](const Cand &a, const Cand &b) { return a.e < b.e; };

    p_cand.clear();
    if (total == 0) return;
    const float had = collectTop(kq);
    if (t_c.empty()) return;
    const std::size_t kk = std::min(kq, t_c.size());
    std::nth_element(t_c.begin(), t_c.begin() + (kk - 1), t_c.end(), byE);
    if (!exact)
    {
        t_c.resize(kk);
        for (const Cand &c : t_c) p_cand.emplace_back(std::max(c.e, 0.0f), t_seg[c.seg].p->slots[c.i]);
        return;
    }
    // tau0 = max upper bound among the kq best estimates >= the kq-th smallest upper bound overall; B = their largest
    // bar. An entry with estimate > tau0 + 2B would need a bar over twice the largest seen to matter.
    float tau0 = 0, Bmax = 0;
    for (std::size_t i = 0; i < kk; i++)
    {
        const float b = barOf(t_c[i].seg, t_c[i].i);
        tau0 = std::max(tau0, t_c[i].e + b);
        Bmax = std::max(Bmax, b);
    }
    const float limit = tau0 + 2 * Bmax;
    if (limit > had) collect(limit);
    else
    {
        std::size_t w = 0;
        for (std::size_t i = 0; i < t_c.size(); i++) if (t_c[i].e <= limit) t_c[w++] = t_c[i];
        t_c.resize(w);
    }
    if (t_c.size() > kq)
    {
        const std::size_t ne = t_c.size();
        t_ub.resize(ne);
        for (std::size_t i = 0; i < ne; i++)
        {
            const float b = barOf(t_c[i].seg, t_c[i].i);
            t_ub[i] = t_c[i].e + b;
            t_c[i].e -= b; // now the lower bound
        }
        std::nth_element(t_ub.begin(), t_ub.begin() + (kq - 1), t_ub.end());
        const float tau = t_ub[kq - 1];
        std::size_t keep = 0;
        for (std::size_t i = 0; i < ne; i++) if (t_c[i].e <= tau) t_c[keep++] = t_c[i];
        t_c.resize(keep);
        std::size_t cap = std::numeric_limits<std::size_t>::max();
        if (m_opt.rerank_factor > 0) cap = (std::size_t)std::ceil(m_opt.rerank_factor * p_k) + (std::size_t)m_opt.rerank_per_probe * p_nprobe;
        cap = std::max<std::size_t>(cap, p_k);
        if (keep > cap)
        {
            std::nth_element(t_c.begin(), t_c.begin() + (cap - 1), t_c.end(), byE);
            t_c.resize(cap);
        }
    }
    // exact distances, in slot order (walks the store forward)
    for (const Cand &c : t_c) p_cand.emplace_back(0.0f, t_seg[c.seg].p->slots[c.i]);
    std::sort(p_cand.begin(), p_cand.end(), [](const auto &a, const auto &b) { return a.second < b.second; });
    const std::size_t nc = p_cand.size();
    for (std::size_t i = 0; i < nc; i++)
    {
        if (i + 4 < nc)
        {
            const char *nx = (const char *)m_store.Vec(p_cand[i + 4].second);
            for (std::size_t o = 0; o < (std::size_t)m_dim * 4; o += 64) __builtin_prefetch(nx + o);
        }
        p_cand[i].first = m_k->l2(p_q, m_store.Vec(p_cand[i].second), m_dim);
    }
}

// =====================================================================================================================
// maintenance
// =====================================================================================================================

void Index::Impl::Enqueue(JobKind p_kind, std::int32_t p_part)
{
    if (p_kind == JobKind::kTransition)
    {
        if (m_transitionQueued || m_transitionRunning) return;
        m_transitionQueued = true;
    }
    else
    {
        if ((std::size_t)p_part >= m_meta.size()) m_meta.resize((std::size_t)p_part + 1);
        bool &q = p_kind == JobKind::kSplit ? m_meta[p_part].splitQueued : m_meta[p_part].rebuildQueued;
        if (q) return;
        q = true;
    }
    std::lock_guard<std::mutex> lk(m_jobLock);
    m_jobs.push_back({p_kind, p_part});
}

void Index::Impl::AfterWrite()
{
    if (m_opt.maintenance == Maintenance::kBackground)
    {
        bool any;
        {
            std::lock_guard<std::mutex> lk(m_jobLock);
            any = !m_jobs.empty();
        }
        if (any) m_jobCv.notify_one();
        return;
    }
    std::unique_lock<std::mutex> wl(m_write);
    for (;;)
    {
        Job j;
        {
            std::lock_guard<std::mutex> lk(m_jobLock);
            if (m_jobs.empty()) return;
            j = m_jobs.front();
            m_jobs.pop_front();
        }
        RunJob(j, wl);
    }
}

void Index::Impl::Worker()
{
    for (;;)
    {
        Job j;
        {
            std::unique_lock<std::mutex> lk(m_jobLock);
            m_jobCv.wait(lk, [&] { return m_stop || !m_jobs.empty(); });
            if (m_stop) return;
            j = m_jobs.front();
            m_jobs.pop_front();
            m_running++;
        }
        {
            m_maintWaiting.store(true, std::memory_order_release);
            std::unique_lock<std::mutex> wl(m_write);
            m_maintWaiting.store(false, std::memory_order_release);
            m_lockSince = std::chrono::steady_clock::now();
            m_lockPhase = "whole job";
            m_jobName = j.kind == JobKind::kTransition ? "transition" : j.kind == JobKind::kSplit ? "split" : "rebuild";
            RunJob(j, wl);
            LockHeld();
        }
        std::this_thread::yield(); // let a waiting writer in before the next job
        {
            std::lock_guard<std::mutex> lk(m_jobLock);
            m_running--;
        }
        m_idleCv.notify_all();
    }
}

void Index::Impl::WaitIdle()
{
    if (m_opt.maintenance != Maintenance::kBackground) return;
    std::unique_lock<std::mutex> lk(m_jobLock);
    m_jobCv.notify_one();
    m_idleCv.wait(lk, [&] { return m_jobs.empty() && m_running == 0; });
}

void Index::Impl::LockHeld()
{
    const std::uint64_t us = (std::uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - m_lockSince).count();
    m_lockTotalUs += us;
    static const bool s_debug = std::getenv("REFLEXDB_DEBUG") != nullptr;
    if (s_debug && us > 20000) std::fprintf(stderr, "[reflexdb] %s held the writer lock %.1f ms (%s)\n", m_jobName, us / 1000.0, m_lockPhase);
    std::uint64_t m = m_lockMaxUs.load();
    while (us > m && !m_lockMaxUs.compare_exchange_weak(m, us)) {}
}

void Index::Impl::UnlockForWork(std::unique_lock<std::mutex> &p_wlock)
{
    m_lockPhase = "before unlock";
    LockHeld();
    m_lockPhase = "commit";
    p_wlock.unlock();
}

void Index::Impl::RelockAfterWork(std::unique_lock<std::mutex> &p_wlock)
{
    m_maintWaiting.store(true, std::memory_order_release);
    p_wlock.lock();
    m_maintWaiting.store(false, std::memory_order_release);
    m_lockSince = std::chrono::steady_clock::now();
}

// a job is re-validated when it runs: the partition may have changed since it was queued
void Index::Impl::RunJob(const Job &p_job, std::unique_lock<std::mutex> &p_wlock)
{
    if (p_job.kind == JobKind::kTransition)
    {
        m_transitionQueued = false;
        if (!Current()->partitioned) Transition(p_wlock);
        return;
    }
    const std::int32_t p = p_job.part;
    if (p_job.kind == JobKind::kSplit) m_meta[p].splitQueued = false;
    else m_meta[p].rebuildQueued = false;
    LayoutPtr cur = Current();
    if ((std::size_t)p >= cur->parts.size() || !cur->parts[p]) return;
    const std::uint32_t n = cur->parts[p]->count.load(std::memory_order_relaxed);
    if (p_job.kind == JobKind::kSplit)
    {
        if (n > m_opt.partition_limit) Split(p, p_wlock);
    }
    else if ((std::uint64_t)m_meta[p].dead * 100 >= (std::uint64_t)m_opt.dead_rebuild_percent * n)
        Rebuild(p);
}

// Lloyd's k-means on a sample (at most 64 per centre, 10 rounds), then every slot to its nearest centre.
void Index::Impl::KMeans(const std::vector<std::uint32_t> &p_slots, std::uint32_t p_k, std::vector<float> &p_centres, std::vector<std::uint32_t> &p_assign) const
{
    const std::size_t n = p_slots.size(), d = m_dim;
    std::mt19937_64 gen(m_opt.seed ^ (n * 0x9E3779B97F4A7C15ull));
    std::vector<std::uint32_t> smp = p_slots;
    std::shuffle(smp.begin(), smp.end(), gen);
    if (smp.size() > (std::size_t)p_k * 64) smp.resize((std::size_t)p_k * 64);
    p_centres.assign((std::size_t)p_k * d, 0.0f);
    for (std::uint32_t c = 0; c < p_k; c++) std::memcpy(&p_centres[c * d], m_store.Vec(smp[c % smp.size()]), d * 4);
    auto nearest = [&](const float *v) {
        std::uint32_t best = 0;
        float bd = kInf;
        for (std::uint32_t c = 0; c < p_k; c++)
        {
            const float dd = m_k->l2(v, &p_centres[c * d], d);
            if (dd < bd) { bd = dd; best = c; }
        }
        return best;
    };
    std::vector<std::uint32_t> as(smp.size());
    std::vector<double> acc((std::size_t)p_k * d);
    std::vector<std::uint32_t> cnt(p_k);
    for (int it = 0; it < 10; it++)
    {
        for (std::size_t i = 0; i < smp.size(); i++) as[i] = nearest(m_store.Vec(smp[i]));
        std::fill(acc.begin(), acc.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (std::size_t i = 0; i < smp.size(); i++)
        {
            const float *v = m_store.Vec(smp[i]);
            double *a = &acc[(std::size_t)as[i] * d];
            for (std::size_t j = 0; j < d; j++) a[j] += v[j];
            cnt[as[i]]++;
        }
        for (std::uint32_t c = 0; c < p_k; c++)
            if (cnt[c]) for (std::size_t j = 0; j < d; j++) p_centres[c * d + j] = (float)(acc[c * d + j] / cnt[c]);
    }
    p_assign.resize(n);
    for (std::size_t i = 0; i < n; i++) p_assign[i] = nearest(m_store.Vec(p_slots[i]));
}

// Flat -> partitioned. The k-means runs without the writer lock (background mode); inserts continue meanwhile and are
// logged, then appended when the new layout is published. Slots captured here are marked kSnapshot so that a delete
// during the build does not release them (they are in the new partitions as dead entries).
void Index::Impl::Transition(std::unique_lock<std::mutex> &p_wlock)
{
    std::vector<std::uint32_t> snap;
    const std::uint32_t hwm = m_store.HighWater();
    for (std::uint32_t s = 0; s < hwm; s++)
        if (m_store.IsLive(s)) { snap.push_back(s); SetSlotPart(s, kSnapshot); }
    if (snap.empty()) return;
    m_transitionRunning = true;
    m_transitionLog.clear();
    const bool unlock = m_opt.maintenance == Maintenance::kBackground;
    if (unlock) UnlockForWork(p_wlock);

    // ---- build (no lock: the snapshot slots cannot be released, and a slot's vector never changes)
    const std::uint32_t half = std::max<std::uint32_t>(32, m_opt.partition_limit / 2);
    const std::uint32_t K = (std::uint32_t)std::max<std::size_t>(1, (snap.size() + half - 1) / half);
    std::vector<float> cen;
    std::vector<std::uint32_t> as;
    KMeans(snap, K, cen, as);
    std::vector<std::vector<std::uint32_t>> members(K);
    for (std::size_t i = 0; i < snap.size(); i++) members[as[i]].push_back(snap[i]);
    std::vector<PartitionPtr> parts;
    std::vector<float> mean(m_dim), work;
    for (std::uint32_t c = 0; c < K; c++)
    {
        if (members[c].empty()) continue;
        std::vector<double> a(m_dim, 0.0);
        for (std::uint32_t s : members[c]) { const float *v = m_store.Vec(s); for (std::uint32_t j = 0; j < m_dim; j++) a[j] += v[j]; }
        for (std::uint32_t j = 0; j < m_dim; j++) mean[j] = (float)(a[j] / members[c].size());
        PartitionPtr p = NewPartition(MakeCentre(mean.data()), members[c].size() + members[c].size() / 4 + 32);
        for (std::uint32_t s : members[c]) EncodeEntry(*p, s, work);
        parts.push_back(p);
    }

    // ---- catch up with the records logged during the build: unlocked rounds while the backlog is large, then the
    // last slice under the lock. A logged slot cannot be reused meanwhile (deletes defer their release, see Unindex),
    // so an entry encoded here always describes its slot's record.
    std::unordered_set<std::uint32_t> placed;
    auto catchUp = [&](const std::vector<std::uint32_t> &p_slots, std::vector<float> &p_work) {
        for (std::uint32_t s : p_slots)
        {
            if (!m_store.IsLive(s) || !placed.insert(s).second) continue;
            const float *v = m_store.Vec(s);
            std::size_t best = 0;
            float bd = kInf;
            for (std::size_t p = 0; p < parts.size(); p++)
            {
                const float d = m_k->l2(v, parts[p]->centre->c.data(), m_dim);
                if (d < bd) { bd = d; best = p; }
            }
            if (parts[best]->count.load() == parts[best]->cap)
            {
                PartitionPtr g = NewPartition(parts[best]->centre, (std::uint64_t)parts[best]->cap * 2);
                for (std::uint32_t j = 0; j < parts[best]->count.load(); j++) CopyEntry(*g, *parts[best], j);
                parts[best] = g;
            }
            EncodeEntry(*parts[best], s, p_work);
        }
    };
    std::size_t logDone = 0;
    if (unlock) RelockAfterWork(p_wlock);
    for (int round = 0; unlock && round < 16 && m_transitionLog.size() - logDone >= 256; round++)
    {
        // the log may grow (and reallocate) while unlocked: take a copy of the new slice
        const std::vector<std::uint32_t> slice(m_transitionLog.begin() + logDone, m_transitionLog.end());
        logDone = m_transitionLog.size();
        UnlockForWork(p_wlock);
        catchUp(slice, work);
        RelockAfterWork(p_wlock);
    }
    catchUp(std::vector<std::uint32_t>(m_transitionLog.begin() + logDone, m_transitionLog.end()), m_work);

    // ---- commit (lock held)
    LayoutPtr next = NextLayout(true);
    next->partitioned = true;
    next->parts = parts;
    m_meta.assign(parts.size(), PartMeta());
    m_freeParts.clear();
    for (std::size_t p = 0; p < parts.size(); p++)
    {
        const std::uint32_t n = parts[p]->count.load();
        for (std::uint32_t i = 0; i < n; i++)
        {
            const std::uint32_t s = parts[p]->slots[i];
            SetSlotPart(s, (std::int32_t)p);
            if (!m_store.IsLive(s)) m_meta[p].dead++;
        }
    }
    // slots deleted during the build that are in no partition can now be released
    for (std::uint32_t s : m_transitionDeferred)
        if (SlotPart(s) == kNoPart) m_pendingRetire.push_back(s);
    m_transitionDeferred.clear();
    Publish(next);
    m_transitionRunning = false;
    m_transitionLog.clear();
    m_transitionLog.shrink_to_fit();
    m_nTransitions++;
    LayoutPtr cur = Current();
    for (std::size_t p = 0; p < cur->parts.size(); p++)
    {
        const std::uint32_t n = cur->parts[p]->count.load();
        if (n > m_opt.partition_limit) Enqueue(JobKind::kSplit, (std::int32_t)p);
        else if ((std::uint64_t)m_meta[p].dead * 100 >= (std::uint64_t)m_opt.dead_rebuild_percent * n) Enqueue(JobKind::kRebuild, (std::int32_t)p);
    }
}

// 2-means over the slots, 8 rounds from two random members; side[i] = 0 / 1
void Index::Impl::TwoMeans(const std::vector<std::uint32_t> &p_slots, std::vector<float> &p_c0, std::vector<float> &p_c1, std::vector<std::uint8_t> &p_side) const
{
    const std::size_t n = p_slots.size(), d = m_dim;
    std::mt19937_64 gen(m_opt.seed ^ (n * 2654435761u));
    const float *s0 = m_store.Vec(p_slots[gen() % n]);
    p_c0.assign(s0, s0 + d);
    const float *s1 = m_store.Vec(p_slots[gen() % n]);
    p_c1.assign(s1, s1 + d);
    for (float &x : p_c1) x += 1e-3f;
    p_side.assign(n, 0);
    std::vector<double> a0(d), a1(d);
    for (int it = 0; it < 8; it++)
    {
        std::fill(a0.begin(), a0.end(), 0.0);
        std::fill(a1.begin(), a1.end(), 0.0);
        std::size_t n0 = 0, n1 = 0;
        for (std::size_t i = 0; i < n; i++)
        {
            const float *v = m_store.Vec(p_slots[i]);
            p_side[i] = m_k->l2(v, p_c1.data(), d) < m_k->l2(v, p_c0.data(), d);
            double *a = p_side[i] ? a1.data() : a0.data();
            for (std::size_t j = 0; j < d; j++) a[j] += v[j];
            (p_side[i] ? n1 : n0)++;
        }
        if (n0 == 0 || n1 == 0) break;
        for (std::size_t j = 0; j < d; j++) { p_c0[j] = (float)(a0[j] / n0); p_c1[j] = (float)(a1[j] / n1); }
    }
    std::size_t n1 = 0;
    for (auto s : p_side) n1 += s;
    if (n1 == 0 || n1 == n)
    {
        // identical vectors: halve by position
        for (std::size_t i = 0; i < n; i++) p_side[i] = i >= n / 2;
        std::fill(a0.begin(), a0.end(), 0.0);
        std::fill(a1.begin(), a1.end(), 0.0);
        for (std::size_t i = 0; i < n; i++) { const float *v = m_store.Vec(p_slots[i]); double *a = p_side[i] ? a1.data() : a0.data(); for (std::size_t j = 0; j < d; j++) a[j] += v[j]; }
        const std::size_t c0 = n - n / 2, c1 = n / 2;
        for (std::size_t j = 0; j < d; j++) { p_c0[j] = (float)(a0[j] / c0); p_c1[j] = (float)(a1[j] / std::max<std::size_t>(c1, 1)); }
    }
}

// Split a partition by 2-means, then reassign around it: entries of the two halves
// that are nearer to a neighbouring centre move there, and entries of the neighbours nearer to a new centre than to
// their own move in. Dead entries of every partition touched are dropped. All of it is published as one layout.
//
// In background mode the work runs without the writer lock, on a snapshot of the partitions involved (entry counts
// n0). That is safe because only this worker changes partitions structurally; writers meanwhile only append (in place
// or into a grown copy with the same prefix) and mark records dead. The commit, under the lock, places the entries
// appended since the snapshot, recounts dead entries and publishes.
void Index::Impl::Split(std::int32_t p_part, std::unique_lock<std::mutex> &p_wlock)
{
    LayoutPtr snap = Current();
    const Partition &src = *snap->parts[p_part];
    const std::uint32_t n0 = src.count.load();
    std::vector<std::uint32_t> live, dead;
    for (std::uint32_t i = 0; i < n0; i++)
    {
        const std::uint32_t s = src.slots[i];
        (m_store.IsLive(s) ? live : dead).push_back(s);
    }
    if (live.size() < 64)
    {
        Rebuild(p_part);
        return;
    }
    // neighbours: the nearest partitions to the old centre, with their entry counts at the snapshot
    std::vector<std::pair<float, std::int32_t>> nb;
    for (std::size_t p = 0; p < snap->parts.size(); p++)
        if (snap->parts[p] && (std::int32_t)p != p_part) nb.emplace_back(m_k->l2(src.centre->c.data(), snap->parts[p]->centre->c.data(), m_dim), (std::int32_t)p);
    const std::size_t nn = std::min<std::size_t>(nb.size(), m_opt.reassign_neighbors);
    std::partial_sort(nb.begin(), nb.begin() + nn, nb.end());
    nb.resize(nn);
    std::vector<std::uint32_t> nbN0(nn);
    for (std::size_t j = 0; j < nn; j++) nbN0[j] = snap->parts[nb[j].second]->count.load();

    const bool unlock = m_opt.maintenance == Maintenance::kBackground;
    if (unlock) UnlockForWork(p_wlock);

    // ---- compute (no lock in background mode)
    std::vector<float> c0, c1, work;
    std::vector<std::uint8_t> side;
    TwoMeans(live, c0, c1, side);
    const CentrePtr cs[2] = {MakeCentre(c0.data()), MakeCentre(c1.data())};
    // destination of an entry: 0 = A, 1 = B, 2 + j = neighbour j
    auto destOfSplit = [&](const float *v, int p_side) {
        std::size_t best = p_side < 0 ? (m_k->l2(v, c1.data(), m_dim) < m_k->l2(v, c0.data(), m_dim) ? 1 : 0) : (std::size_t)p_side;
        float bd = m_k->l2(v, cs[best]->c.data(), m_dim);
        for (std::size_t j = 0; j < nn; j++)
        {
            const float d = m_k->l2(v, snap->parts[nb[j].second]->centre->c.data(), m_dim);
            if (d < bd) { bd = d; best = 2 + j; }
        }
        return best;
    };
    auto destOfNeighbour = [&](const float *v, const Partition &p_own) -> int { // -1 = stays
        const float dOwn = m_k->l2(v, p_own.centre->c.data(), m_dim);
        const float dA = m_k->l2(v, c0.data(), m_dim), dB = m_k->l2(v, c1.data(), m_dim);
        return std::min(dA, dB) < dOwn ? (dA <= dB ? 0 : 1) : -1;
    };
    std::vector<std::vector<std::uint32_t>> into(2 + nn);   // slots to encode into each new partition
    std::vector<std::vector<std::uint32_t>> stay(nn);       // entry numbers kept by each neighbour (codes copied)
    std::uint64_t moved = 0;
    for (std::size_t i = 0; i < live.size(); i++)
    {
        const std::size_t d = destOfSplit(m_store.Vec(live[i]), side[i]);
        into[d].push_back(live[i]);
        moved += d >= 2;
    }
    for (std::size_t j = 0; j < nn; j++)
    {
        const Partition &p = *snap->parts[nb[j].second];
        for (std::uint32_t i = 0; i < nbN0[j]; i++)
        {
            const std::uint32_t s = p.slots[i];
            if (!m_store.IsLive(s)) { dead.push_back(s); continue; }
            const int d = destOfNeighbour(m_store.Vec(s), p);
            if (d >= 0) { into[d].push_back(s); moved++; }
            else stay[j].push_back(i);
        }
    }
    // new partitions, with room for what is appended meanwhile
    std::vector<PartitionPtr> fresh(2 + nn);
    for (std::size_t t = 0; t < 2 + nn; t++)
    {
        const std::size_t cnt = into[t].size() + (t >= 2 ? stay[t - 2].size() : 0);
        fresh[t] = NewPartition(t < 2 ? cs[t] : snap->parts[nb[t - 2].second]->centre, cnt + cnt / 4 + 64);
        if (t >= 2) for (std::uint32_t i : stay[t - 2]) CopyEntry(*fresh[t], *snap->parts[nb[t - 2].second], i);
        for (std::uint32_t s : into[t]) EncodeEntry(*fresh[t], s, work);
    }

    // ---- entries appended since the snapshot (the current object may be a grown copy with the same prefix). They
    // are taken in unlocked rounds while many arrive, then the last few under the lock. Appended entries cannot be
    // released meanwhile: only this worker removes entries from partitions. Unlocked, the newest entry of a partition
    // may belong to an insert still in progress (appended, not yet marked live): its state is kFree, not kDead, and the
    // scan stops there instead of treating it as deleted. Under the lock every entry is complete.
    std::uint32_t doneP = n0;
    std::vector<std::uint32_t> doneNb = nbN0;
    auto place = [&](std::size_t t, std::uint32_t s, std::vector<float> &p_work) {
        if (fresh[t]->count.load() == fresh[t]->cap)
        {
            PartitionPtr g = NewPartition(fresh[t]->centre, (std::uint64_t)fresh[t]->cap * 2);
            for (std::uint32_t i = 0; i < fresh[t]->count.load(); i++) CopyEntry(*g, *fresh[t], i);
            fresh[t] = g;
        }
        EncodeEntry(*fresh[t], s, p_work);
    };
    auto tails = [&](std::vector<float> &p_work) {
        std::size_t done = 0;
        LayoutPtr cur = Current();
        const Partition &c = *cur->parts[p_part];
        const std::uint32_t nc = c.count.load();
        for (; doneP < nc; doneP++, done++)
        {
            const std::uint32_t s = c.slots[doneP];
            const SlotState st = m_store.StateOf(s);
            if (st == kFree) break; // an insert in progress (entry visible, record not yet live): taken at the commit
            if (st == kDead) { dead.push_back(s); continue; }
            const std::size_t d = destOfSplit(m_store.Vec(s), -1);
            place(d, s, p_work);
            moved += d >= 2;
        }
        for (std::size_t j = 0; j < nn; j++)
        {
            const Partition &cj = *cur->parts[nb[j].second];
            const std::uint32_t ncj = cj.count.load();
            for (; doneNb[j] < ncj; doneNb[j]++, done++)
            {
                const std::uint32_t s = cj.slots[doneNb[j]];
                const SlotState st = m_store.StateOf(s);
                if (st == kFree) break; // insert in progress, see above
                if (st == kDead) { dead.push_back(s); continue; }
                const int d = destOfNeighbour(m_store.Vec(s), cj);
                place(d >= 0 ? (std::size_t)d : 2 + j, s, p_work);
                moved += d >= 0;
            }
        }
        return done;
    };
    for (int round = 0; unlock && round < 16; round++)
        if (tails(work) < 64) break;

    // ---- commit. If many entries arrived while the lock was being acquired, take them unlocked again (bounded).
    auto pendingTail = [&]() {
        LayoutPtr cur = Current();
        std::size_t n = cur->parts[p_part]->count.load() - doneP;
        for (std::size_t j = 0; j < nn; j++) n += cur->parts[nb[j].second]->count.load() - doneNb[j];
        return n;
    };
    if (unlock)
        for (int attempt = 0;; attempt++)
        {
            RelockAfterWork(p_wlock);
            if (attempt >= 8 || pendingTail() < 256) break;
            UnlockForWork(p_wlock);
            while (tails(work) >= 64) {}
        }
    auto T = [] { return std::chrono::steady_clock::now(); };
    const auto tc0 = T();
    const std::size_t nTail = tails(m_work);
    const auto tc1 = T();
    m_pendingRetire.insert(m_pendingRetire.end(), dead.begin(), dead.end());
    LayoutPtr next = NextLayout(true);
    // A keeps the partition id, B takes a free id or a new one
    std::int32_t idB;
    if (!m_freeParts.empty()) { idB = m_freeParts.back(); m_freeParts.pop_back(); }
    else { idB = (std::int32_t)next->parts.size(); next->parts.emplace_back(); }
    if ((std::size_t)idB >= m_meta.size()) m_meta.resize((std::size_t)idB + 1);
    std::vector<std::int32_t> ids = {p_part, idB};
    for (std::size_t j = 0; j < nn; j++) ids.push_back(nb[j].second);
    for (std::size_t t = 0; t < ids.size(); t++)
    {
        const Partition &p = *fresh[t];
        std::uint32_t deadNow = 0;
        for (std::uint32_t i = 0; i < p.count.load(); i++)
        {
            SetSlotPart(p.slots[i], ids[t]);
            deadNow += !m_store.IsLive(p.slots[i]);
        }
        m_meta[ids[t]].dead = deadNow;
        next->parts[ids[t]] = fresh[t];
    }
    const auto tc2 = T();
    Publish(next);
    const auto tc3 = T();
    {
        static const bool s_dbg = std::getenv("REFLEXDB_DEBUG") != nullptr;
        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        if (s_dbg && ms(tc0, tc3) > 5) std::fprintf(stderr, "[reflexdb] split commit: tails %zu in %.1f ms, build %.1f ms, publish %.1f ms\n", nTail, ms(tc0, tc1), ms(tc1, tc2), ms(tc2, tc3));
    }
    m_nSplits++;
    m_nReassigned += moved;
    for (std::size_t t = 0; t < ids.size(); t++)
    {
        const std::uint32_t n = fresh[t]->count.load();
        if (n > m_opt.partition_limit) Enqueue(JobKind::kSplit, ids[t]);
        else if ((std::uint64_t)m_meta[ids[t]].dead * 100 >= (std::uint64_t)m_opt.dead_rebuild_percent * n) Enqueue(JobKind::kRebuild, ids[t]);
    }
}

// Compaction: the partition without its dead entries (codes copied: same centre). A partition left small is merged.
void Index::Impl::Rebuild(std::int32_t p_part)
{
    LayoutPtr cur = Current();
    const Partition &old = *cur->parts[p_part];
    std::vector<std::uint32_t> keep, dead;
    const std::uint32_t n = old.count.load();
    for (std::uint32_t i = 0; i < n; i++)
    {
        if (m_store.IsLive(old.slots[i])) keep.push_back(i);
        else dead.push_back(old.slots[i]);
    }
    const bool small = m_opt.merge_percent && (std::uint64_t)keep.size() * 100 < (std::uint64_t)m_opt.merge_percent * m_opt.partition_limit;
    std::size_t others = 0;
    for (const auto &p : cur->parts) others += p != nullptr;
    if (small && others > 1)
    {
        Merge(p_part);
        return;
    }
    m_pendingRetire.insert(m_pendingRetire.end(), dead.begin(), dead.end());
    PartitionPtr p = NewPartition(old.centre, keep.size() + keep.size() / 4 + 32);
    for (std::uint32_t i : keep) CopyEntry(*p, old, i);
    LayoutPtr next = NextLayout(false);
    next->parts[p_part] = p;
    m_meta[p_part].dead = 0;
    Publish(next);
    m_nRebuilds++;
}

// Dissolve a partition: every live entry goes to the nearest other partition (encoded against that centre). Dead
// entries of the targets are dropped on the way.
void Index::Impl::Merge(std::int32_t p_part)
{
    m_jobName = "merge";
    LayoutPtr cur = Current();
    const Partition &old = *cur->parts[p_part];
    std::unordered_map<std::int32_t, std::vector<std::uint32_t>> to;
    const std::uint32_t n = old.count.load();
    for (std::uint32_t i = 0; i < n; i++)
    {
        const std::uint32_t s = old.slots[i];
        if (!m_store.IsLive(s)) { m_pendingRetire.push_back(s); continue; }
        to[NearestPart(*cur, m_store.Vec(s), p_part)].push_back(s);
    }
    LayoutPtr next = NextLayout(true);
    for (auto &kv : to)
    {
        const Partition &t = *cur->parts[kv.first];
        const std::uint32_t m = t.count.load();
        PartitionPtr p = NewPartition(t.centre, m + kv.second.size() + 32);
        for (std::uint32_t i = 0; i < m; i++)
        {
            if (m_store.IsLive(t.slots[i])) CopyEntry(*p, t, i);
            else m_pendingRetire.push_back(t.slots[i]);
        }
        for (std::uint32_t s : kv.second) { EncodeEntry(*p, s, m_work); SetSlotPart(s, kv.first); }
        next->parts[kv.first] = p;
        m_meta[kv.first].dead = 0;
    }
    next->parts[p_part].reset();
    m_meta[p_part] = PartMeta();
    m_freeParts.push_back(p_part);
    Publish(next);
    m_nMerges++;
    LayoutPtr now = Current();
    for (auto &kv : to)
        if (now->parts[kv.first]->count.load() > m_opt.partition_limit) Enqueue(JobKind::kSplit, kv.first);
}

// =====================================================================================================================
// stats
// =====================================================================================================================

Stats Index::Impl::GetStats() const
{
    Stats st;
    LayoutPtr l = Current();
    st.partitioned = l->partitioned;
    st.payload = m_codes ? Payload::kCodes : Payload::kVectors;
    st.isa = m_k->isa;
    st.live = m_live.load();
    st.slots = m_store.HighWater();
    st.code_bytes = m_codes ? m_codec.Bytes() : 0;
    std::uint32_t mn = std::numeric_limits<std::uint32_t>::max(), mx = 0;
    for (const auto &p : l->parts)
    {
        if (!p) continue;
        const std::uint32_t c = p->count.load();
        st.partitions++;
        mn = std::min(mn, c);
        mx = std::max(mx, c);
    }
    st.min_partition = st.partitions ? mn : 0;
    st.max_partition = mx;
    st.memory.vectors = m_store.ChunkBytes();
    st.memory.values = m_store.ValueBytes();
    {
        std::shared_lock<std::shared_mutex> il(m_idLock);
        st.memory.id_map = m_ids.size() * 48 + m_ids.bucket_count() * 8;
    }
    st.memory.partitions = m_partBytes.load();
    std::uint64_t other = m_codes ? m_codec.Rot().MemoryBytes() : 0;
    if (l->routing) other += l->routing->cen.size() * 4 + l->routing->c2.size() * 4 + l->routing->part.size() * 4;
    for (const auto &p : l->parts)
        if (p) other += p->centre->c.size() * 4 + p->centre->crot.size() * 4;
    st.memory.other = other;
    st.transitions = m_nTransitions;
    st.splits = m_nSplits;
    st.merges = m_nMerges;
    st.rebuilds = m_nRebuilds;
    st.reassigned = m_nReassigned;
    st.maint_lock_max_us = m_lockMaxUs;
    st.maint_lock_total_us = m_lockTotalUs;
    {
        std::lock_guard<std::mutex> lk(m_jobLock);
        st.pending_jobs = m_jobs.size() + m_running;
    }
    return st;
}

// =====================================================================================================================
// Index facade
// =====================================================================================================================

Index::Index(std::unique_ptr<Impl> p_impl) : m_impl(std::move(p_impl)) {}
Index::~Index() = default;

Status Index::Create(const Options &p_options, std::unique_ptr<Index> *p_out)
{
    if (!p_out) return Status(StatusCode::kInvalidArgument, "null output");
    if (p_options.dim == 0 || p_options.dim > 65536) return Status(StatusCode::kInvalidArgument, "dim must be in [1, 65536]");
    if (p_options.partition_limit < 64) return Status(StatusCode::kInvalidArgument, "partition_limit must be >= 64");
    p_out->reset(new Index(std::make_unique<Impl>(p_options)));
    return Status::Ok();
}

Status Index::Insert(std::uint64_t p_id, const float *p_v, std::string_view p_value, std::uint64_t p_ts) { return m_impl->Put(p_id, p_v, p_value, p_ts, true, false); }
Status Index::Upsert(std::uint64_t p_id, const float *p_v, std::string_view p_value, std::uint64_t p_ts) { return m_impl->Put(p_id, p_v, p_value, p_ts, true, true); }
Status Index::UpdateVector(std::uint64_t p_id, const float *p_v, std::uint64_t p_ts) { return m_impl->UpdateVector(p_id, p_v, p_ts); }
Status Index::UpdateValue(std::uint64_t p_id, std::string_view p_value, std::uint64_t p_ts) { return m_impl->UpdateValue(p_id, p_value, p_ts); }
Status Index::Delete(std::uint64_t p_id) { return m_impl->Delete(p_id); }
Status Index::Get(std::uint64_t p_id, Record *p_out) const { return p_out ? m_impl->Get(p_id, p_out) : Status(StatusCode::kInvalidArgument); }
bool Index::Contains(std::uint64_t p_id) const { return m_impl->Contains(p_id); }
Status Index::Search(const float *p_q, std::uint32_t p_k, std::vector<Hit> *p_out, const SearchParams &p_params) const { return m_impl->Search(p_q, p_k, p_out, p_params); }
Stats Index::GetStats() const { return m_impl->GetStats(); }
const Options &Index::options() const { return m_impl->m_opt; }
void Index::WaitIdle() { m_impl->WaitIdle(); }

} // namespace reflexdb
