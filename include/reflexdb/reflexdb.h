// reflexdb: a lightweight, in-memory, updatable vector index for streams of (context vector -> experience) records.
//
// A record is (id, vector, value, timestamp):
//   id        - unique 64-bit key chosen by the caller (distinct from the vector, which is only a search key);
//   vector    - the context vector, `dim` floats; the distance is fixed per index (Options::metric);
//   value     - opaque bytes (sensor settings, deltas, quality / reward ... as the application encodes them);
//   timestamp - caller-supplied (0 = now, nanoseconds since the epoch).
//
// Behaviour in brief:
//   - starts empty; until `flat_threshold` live records it is a flat (exact) scan, then it switches to a partitioned
//     (IVF) index in the background; searches and updates continue during the switch;
//   - a record is visible to every search that starts after its Insert returned (no indexing backlog);
//   - partitions hold the vectors themselves for short vectors and 1-bit RaBitQ codes for long ones (Payload::kAuto);
//     coded searches re-rank with exact distances;
//   - split / merge / reassign / compaction run privately (a background thread, or inline: Options::maintenance);
//   - thread safety: any number of concurrent readers (Search, Get, Contains, GetStats) and writers; writers are
//     serialized internally, readers never wait for writers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace reflexdb
{

enum class Metric
{
    kL2,     // squared Euclidean distance
    kCosine, // vectors are normalized on insert and query; reported distance = 1 - cos
};

enum class Payload
{
    kAuto,    // codes when dim > code_min_dim, else vectors (codes pad to 64 bits: no gain for tiny vectors)
    kVectors, // partitions hold exact vectors
    kCodes,   // partitions hold 1-bit RaBitQ codes; exact re-rank from the record store
};

enum class Isa
{
    kAuto,
    kScalar,
    kAvx2,
    kAvx512,
    kNeon,
};
const char *IsaName(Isa p_isa);
Isa DetectIsa();                 // best instruction set this CPU / OS supports
bool IsaSupported(Isa p_isa);

enum class Maintenance
{
    kBackground, // split / merge / reassign / flat->IVF run on an internal thread
    kInline,     // they run inside the call that triggered them (deterministic; for tests)
};

struct Options
{
    std::uint32_t dim = 0;
    Metric metric = Metric::kL2;
    Payload payload = Payload::kAuto;
    std::uint32_t code_min_dim = 32;

    // flat -> partitioned switch, when this many records are live (0 = never switch)
    std::uint32_t flat_threshold = 4096;
    // partitions: split above this many entries; new partitions are built at about half of it
    std::uint32_t partition_limit = 2048;
    // default number of partitions probed per search (SearchParams::nprobe overrides)
    std::uint32_t nprobe = 32;
    // exact scan of every record instead of the partitions when live <= scan_below or k >= scan_share_percent % of live
    std::uint32_t scan_below = 2000;
    std::uint32_t scan_share_percent = 8;

    // coded search: entries whose lower bound (estimate - code_eps * RaBitQ error bar) cannot beat the k-th upper bound
    // are dropped; at most rerank_factor * k + rerank_per_probe * nprobe are re-ranked exactly (the cap grows with the
    // partitions probed, so a larger nprobe can raise recall). code_eps <= 0: rank by estimate only.
    float code_eps = 1.4f;
    float rerank_factor = 3.0f;
    std::uint32_t rerank_per_probe = 8; // 8 x the default nprobe 32 = 256

    // maintenance
    std::uint32_t dead_rebuild_percent = 25; // a partition is compacted when this share of its entries is deleted
    std::uint32_t merge_percent = 12;        // ... and dissolved into its neighbours if then below this % of the limit
    std::uint32_t reassign_neighbors = 8;    // partitions examined for reassignment around a split (0 = off)
    Maintenance maintenance = Maintenance::kBackground;

    // limits (0 = none). When reached, Insert / Upsert of a new id and growing value updates return kCapacityExceeded;
    // deletes and searches always work.
    std::uint64_t max_records = 0;
    std::uint64_t max_memory_bytes = 0;

    Isa isa = Isa::kAuto; // kAuto = DetectIsa(); an unsupported request falls back to the best supported one
    std::uint64_t seed = 20261130;
};

enum class StatusCode
{
    kOk = 0,
    kInvalidArgument,
    kNotFound,
    kAlreadyExists,
    kCapacityExceeded,
};

class Status
{
  public:
    Status() = default;
    Status(StatusCode p_code, std::string p_msg = {}) : m_code(p_code), m_msg(std::move(p_msg)) {}
    static Status Ok() { return {}; }
    bool ok() const { return m_code == StatusCode::kOk; }
    StatusCode code() const { return m_code; }
    const std::string &message() const { return m_msg; }
    std::string ToString() const;

  private:
    StatusCode m_code = StatusCode::kOk;
    std::string m_msg;
};

struct SearchParams
{
    std::uint32_t nprobe = 0;  // 0 = Options::nprobe
    bool with_values = false;  // copy each hit's value
    bool exact = false;        // force the exact scan of every record
};

struct Hit
{
    std::uint64_t id = 0;
    float distance = 0;
    std::uint64_t timestamp = 0;
    std::string value; // only with SearchParams::with_values
};

struct Record
{
    std::uint64_t id = 0;
    std::uint64_t timestamp = 0;
    std::vector<float> vector; // as stored (normalized for kCosine)
    std::string value;
};

struct MemoryUsage
{
    std::uint64_t vectors = 0;    // record store: vectors, ids, timestamps, states (allocated chunks)
    std::uint64_t values = 0;     // value bytes and their holders
    std::uint64_t id_map = 0;     // id -> slot map (estimate)
    std::uint64_t partitions = 0; // entries (vector copies or codes) and centres, incl. snapshots readers still hold
    std::uint64_t other = 0;      // rotation signs, routing table, bookkeeping
    std::uint64_t total() const { return vectors + values + id_map + partitions + other; }
};

struct Stats
{
    bool partitioned = false;     // false = flat
    Payload payload = Payload::kVectors; // resolved
    Isa isa = Isa::kScalar;              // resolved
    std::uint64_t live = 0;
    std::uint64_t slots = 0;             // allocated record slots (live + deleted not yet reusable + free)
    std::uint32_t partitions = 0;
    std::uint32_t min_partition = 0, max_partition = 0;
    std::uint32_t code_bytes = 0;        // per coded entry (sign bits only), 0 for the vector payload
    MemoryUsage memory;
    // maintenance counters since creation
    std::uint64_t transitions = 0, splits = 0, merges = 0, rebuilds = 0, reassigned = 0, pending_jobs = 0;
    // background maintenance: longest and total time it held the writer lock (a concurrent write may wait this long)
    std::uint64_t maint_lock_max_us = 0, maint_lock_total_us = 0;
};

class Index
{
  public:
    static Status Create(const Options &p_options, std::unique_ptr<Index> *p_out);
    ~Index();
    Index(const Index &) = delete;
    Index &operator=(const Index &) = delete;

    // new id only (kAlreadyExists otherwise)
    Status Insert(std::uint64_t p_id, const float *p_vector, std::string_view p_value = {}, std::uint64_t p_timestamp = 0);
    // insert, or replace vector + value + timestamp of an existing id
    Status Upsert(std::uint64_t p_id, const float *p_vector, std::string_view p_value = {}, std::uint64_t p_timestamp = 0);
    // replace the vector of an existing id (the value is kept); timestamp 0 = now
    Status UpdateVector(std::uint64_t p_id, const float *p_vector, std::uint64_t p_timestamp = 0);
    // replace the value of an existing id (the vector is kept); timestamp 0 = now
    Status UpdateValue(std::uint64_t p_id, std::string_view p_value, std::uint64_t p_timestamp = 0);
    Status Delete(std::uint64_t p_id);

    Status Get(std::uint64_t p_id, Record *p_out) const;
    bool Contains(std::uint64_t p_id) const;
    // the k nearest live records, nearest first
    Status Search(const float *p_query, std::uint32_t p_k, std::vector<Hit> *p_out, const SearchParams &p_params = {}) const;

    Stats GetStats() const;
    const Options &options() const;
    // block until the maintenance queue is empty (no-op with Maintenance::kInline)
    void WaitIdle();

    class Impl;

  private:
    explicit Index(std::unique_ptr<Impl> p_impl);
    std::unique_ptr<Impl> m_impl;
};

} // namespace reflexdb
