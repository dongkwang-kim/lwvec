// Correctness tests: SIMD kernels against scalar, the RaBitQ estimator, cold start and immediate visibility, record
// semantics, flat -> partitioned switch, churn against a reference model, concurrent readers and writers, limits.
#include "reflexdb/reflexdb.h"

#include "rabitq.h"
#include "simd.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace reflexdb;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        g_checks++;                                                                                                    \
        if (!(c)) { g_fail++; std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); }                            \
    } while (0)

static std::vector<float> RandVecs(std::size_t n, std::uint32_t d, std::uint64_t seed, int clusters = 0)
{
    std::mt19937_64 g(seed);
    std::normal_distribution<float> nd(0, 1);
    std::vector<float> c((std::size_t)std::max(clusters, 1) * d);
    for (auto &x : c) x = nd(g) * 4;
    std::vector<float> v(n * d);
    for (std::size_t i = 0; i < n; i++)
    {
        const float *cc = c.data() + (clusters ? (g() % clusters) * d : 0);
        for (std::uint32_t j = 0; j < d; j++) v[i * d + j] = (clusters ? cc[j] : 0) + nd(g);
    }
    return v;
}

static float L2(const float *a, const float *b, std::uint32_t d)
{
    double s = 0;
    for (std::uint32_t j = 0; j < d; j++) s += (double)(a[j] - b[j]) * (a[j] - b[j]);
    return (float)s;
}

static std::vector<std::uint64_t> BruteForce(const std::map<std::uint64_t, std::vector<float>> &p_m, const float *q, std::uint32_t d, std::uint32_t k)
{
    std::vector<std::pair<float, std::uint64_t>> all;
    for (const auto &kv : p_m) all.emplace_back(L2(q, kv.second.data(), d), kv.first);
    std::sort(all.begin(), all.end());
    std::vector<std::uint64_t> r;
    for (std::size_t i = 0; i < all.size() && i < k; i++) r.push_back(all[i].second);
    return r;
}

static double Overlap(const std::vector<Hit> &h, const std::vector<std::uint64_t> &t)
{
    if (t.empty()) return 1.0;
    std::set<std::uint64_t> s(t.begin(), t.end());
    std::size_t c = 0;
    for (const auto &x : h) c += s.count(x.id);
    return (double)c / t.size();
}

static std::string ValueOf(std::uint64_t id, int ver) { return "id=" + std::to_string(id) + ";v=" + std::to_string(ver); }
static bool ValueMatches(const Hit &h) { return h.value.rfind("id=" + std::to_string(h.id) + ";", 0) == 0; }

// ---------------------------------------------------------------------------------------------------------------------
static void TestKernels()
{
    std::printf("[kernels] detected %s\n", IsaName(DetectIsa()));
    const auto &sc = simd::GetKernels(Isa::kScalar);
    std::mt19937 g(1);
    std::uniform_real_distribution<float> u(-1, 1);
    for (Isa isa : {Isa::kAvx2, Isa::kAvx512, Isa::kNeon})
    {
        if (!IsaSupported(isa)) { std::printf("  %s: not supported here, skipped\n", IsaName(isa)); continue; }
        const auto &k = simd::GetKernels(isa);
        CHECK(k.isa == isa);
        for (std::size_t n : {1, 3, 7, 8, 15, 16, 17, 31, 33, 64, 100, 128, 300, 1536})
        {
            std::vector<float> a(n), b(n);
            for (auto &x : a) x = u(g);
            for (auto &x : b) x = u(g);
            const float l2 = sc.l2(a.data(), b.data(), n), dt = sc.dot(a.data(), b.data(), n);
            CHECK(std::fabs(k.l2(a.data(), b.data(), n) - l2) <= 1e-4f * (1 + std::fabs(l2)));
            CHECK(std::fabs(k.dot(a.data(), b.data(), n) - dt) <= 1e-4f * (1 + std::fabs(dt)));
        }
        for (int bytes : {2, 8, 16, 24, 192, 256})
        {
            std::vector<std::uint8_t> blk((std::size_t)bytes * 32), nib((std::size_t)bytes * 64), nib512((std::size_t)bytes / 2 * 128);
            for (auto &x : blk) x = (std::uint8_t)g();
            for (int b = 0; b < bytes; b++)
                for (int h = 0; h < 2; h++)
                    for (int v = 0; v < 16; v++) nib[(std::size_t)b * 64 + h * 32 + v] = nib[(std::size_t)b * 64 + h * 32 + 16 + v] = (std::uint8_t)(g() % 128);
            for (int p = 0; p < bytes / 2; p++)
            {
                const std::uint8_t *a = nib.data() + (std::size_t)(2 * p) * 64, *b2 = a + 64;
                std::uint8_t *o = nib512.data() + (std::size_t)p * 128;
                std::memcpy(o, a, 32); std::memcpy(o + 32, b2, 32); std::memcpy(o + 64, a + 32, 32); std::memcpy(o + 96, b2 + 32, 32);
            }
            std::uint16_t r0[32], r1[32];
            sc.block_sums(blk.data(), nib.data(), nib512.data(), bytes, r0);
            k.block_sums(blk.data(), nib.data(), nib512.data(), bytes, r1);
            CHECK(std::memcmp(r0, r1, sizeof(r0)) == 0);
        }
        std::vector<float> v(1000);
        for (auto &x : v) x = u(g);
        std::vector<int> o0(1016), o1(1016);
        const int c0 = sc.collect_le(v.data(), 1000, 0.1f, o0.data()), c1 = k.collect_le(v.data(), 1000, 0.1f, o1.data());
        CHECK(c0 == c1 && std::equal(o0.begin(), o0.begin() + c0, o1.begin()));
        std::printf("  %s: matches scalar\n", IsaName(isa));
    }
}

static void TestRaBitQ()
{
    for (std::uint32_t d : {100u, 128u, 300u, 1536u})
    {
        RaBitQ q;
        q.Init(d, 7);
        // rotation is orthogonal: norms and inner products are kept
        auto x = RandVecs(2, d, d);
        std::vector<float> rx(q.Padded()), ry(q.Padded());
        q.Rot().Apply(x.data(), rx.data());
        q.Rot().Apply(x.data() + d, ry.data());
        double n0 = 0, n1 = 0, ip0 = 0, ip1 = 0;
        for (std::uint32_t j = 0; j < d; j++) { n0 += x[j] * x[j]; ip0 += x[j] * x[d + j]; }
        for (std::uint32_t j = 0; j < q.Padded(); j++) { n1 += rx[j] * rx[j]; ip1 += rx[j] * ry[j]; }
        CHECK(std::fabs(n0 - n1) < 1e-3 * n0);
        CHECK(std::fabs(ip0 - ip1) < 1e-3 * std::sqrt(n0) * std::sqrt(n0));

        // estimator: inside eps * bar for most entries, unbiased-ish
        const int n = 2000;
        auto data = RandVecs(n, d, d + 1);
        auto qs = RandVecs(1, d, d + 2);
        std::vector<float> c(d, 0.0f), crot(q.Padded());
        for (int i = 0; i < n; i++) for (std::uint32_t j = 0; j < d; j++) c[j] += data[(std::size_t)i * d + j] / n;
        q.Rot().Apply(c.data(), crot.data());
        RaBitQ::Query pq;
        q.Prepare(qs.data(), &pq);
        std::vector<float> work(2 * q.Padded());
        std::vector<std::uint8_t> sign(q.Bytes());
        int inside = 0, inside26 = 0;
        double bias = 0, scale = 0;
        const float dq = L2(qs.data(), c.data(), d);
        for (int i = 0; i < n; i++)
        {
            float r2, gg, fc;
            q.Encode(data.data() + (std::size_t)i * d, c.data(), crot.data(), &r2, &gg, &fc, sign.data(), 1, work.data());
            float sq = 0;
            for (std::uint32_t j = 0; j < q.Padded(); j++) sq += ((sign[j / 8] >> (j % 8)) & 1) ? pq.rot[j] : -pq.rot[j];
            const float est = r2 + dq - gg * (sq - fc), tru = L2(qs.data(), data.data() + (std::size_t)i * d, d);
            const float bar = 1.9f * q.BarCoef(r2, gg) * std::sqrt(dq);
            inside += std::fabs(est - tru) <= bar;
            inside26 += std::fabs(est - tru) <= bar * 2.6f / 1.9f;
            bias += est - tru;
            scale += tru;
        }
        std::printf("[rabitq] d=%u padded=%u: %.1f%% within 1.9x bar, %.1f%% within 2.6x, mean rel. bias %.4f\n", d, q.Padded(), 100.0 * inside / n, 100.0 * inside26 / n, bias / scale);
        CHECK(inside >= 0.90 * n && inside26 >= 0.98 * n);
        CHECK(std::fabs(bias / scale) < 0.01);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
static Options SmallOptions(std::uint32_t d, Payload pl, Maintenance m)
{
    Options o;
    o.dim = d;
    o.payload = pl;
    o.flat_threshold = 1000;
    o.partition_limit = 256;
    o.nprobe = 8;
    o.scan_below = 0;
    o.scan_share_percent = 100;
    o.maintenance = m;
    return o;
}

static void TestColdStartAndVisibility(Payload pl, std::uint32_t d)
{
    std::printf("[stream] payload=%s d=%u\n", pl == Payload::kCodes ? "codes" : "vectors", d);
    std::unique_ptr<Index> ix;
    CHECK(Index::Create(SmallOptions(d, pl, Maintenance::kInline), &ix).ok());
    std::vector<Hit> hits;
    auto v = RandVecs(8000, d, 42, 40);
    CHECK(ix->Search(v.data(), 5, &hits).ok() && hits.empty());
    int misses = 0;
    for (std::uint64_t i = 0; i < 8000; i++)
    {
        CHECK(ix->Insert(i, v.data() + i * d, ValueOf(i, 0)).ok());
        // the record just inserted is found by the very next search (as its own nearest neighbour)
        ix->Search(v.data() + i * d, 1, &hits, {0, true, false});
        if (hits.empty() || hits[0].id != i || !ValueMatches(hits[0])) misses++;
    }
    CHECK(misses == 0);
    Stats st = ix->GetStats();
    std::printf("  live %llu partitions %u (min %u max %u) splits %llu reassigned %llu transitions %llu misses %d\n", (unsigned long long)st.live, st.partitions,
                st.min_partition, st.max_partition, (unsigned long long)st.splits, (unsigned long long)st.reassigned, (unsigned long long)st.transitions, misses);
    CHECK(st.partitioned && st.transitions == 1 && st.splits > 0);
    CHECK(st.max_partition <= 256);
    // every record is in exactly one partition: probing all partitions finds each one
    std::map<std::uint64_t, std::vector<float>> model;
    for (std::uint64_t i = 0; i < 8000; i++) model[i].assign(v.data() + i * d, v.data() + (i + 1) * d);
    double rec = 0;
    auto qs = RandVecs(50, d, 43, 40);
    for (int q = 0; q < 50; q++)
    {
        ix->Search(qs.data() + (std::size_t)q * d, 10, &hits, {100000, false, false});
        rec += Overlap(hits, BruteForce(model, qs.data() + (std::size_t)q * d, d, 10));
    }
    std::printf("  recall@10 probing all partitions: %.4f\n", rec / 50);
    CHECK(rec / 50 >= (pl == Payload::kCodes ? 0.98 : 0.9999));
}

static void TestRecordSemantics()
{
    std::printf("[records]\n");
    const std::uint32_t d = 16;
    std::unique_ptr<Index> ix;
    CHECK(Index::Create(SmallOptions(d, Payload::kVectors, Maintenance::kInline), &ix).ok());
    auto v = RandVecs(3, d, 5);
    CHECK(ix->Insert(7, v.data(), "hello", 123).ok());
    CHECK(ix->Insert(7, v.data()).code() == StatusCode::kAlreadyExists);
    CHECK(ix->UpdateValue(8, "x").code() == StatusCode::kNotFound);
    Record r;
    CHECK(ix->Get(7, &r).ok() && r.value == "hello" && r.timestamp == 123 && r.vector == std::vector<float>(v.begin(), v.begin() + d));
    CHECK(ix->UpdateValue(7, "world", 200).ok());
    CHECK(ix->Get(7, &r).ok() && r.value == "world" && r.timestamp == 200);
    CHECK(ix->UpdateVector(7, v.data() + d, 300).ok());
    CHECK(ix->Get(7, &r).ok() && r.value == "world" && r.timestamp == 300 && r.vector[0] == v[d]);
    std::vector<Hit> h;
    ix->Search(v.data() + d, 3, &h, {0, true, false});
    CHECK(h.size() == 1 && h[0].id == 7 && h[0].distance == 0.0f && h[0].value == "world");
    CHECK(ix->Upsert(9, v.data() + 2 * d, "nine").ok());
    CHECK(ix->Upsert(9, v.data(), "nine2").ok());
    CHECK(ix->Get(9, &r).ok() && r.value == "nine2");
    CHECK(ix->Delete(7).ok());
    CHECK(ix->Delete(7).code() == StatusCode::kNotFound);
    CHECK(!ix->Contains(7) && ix->Contains(9));
    ix->Search(v.data() + d, 3, &h);
    CHECK(h.size() == 1 && h[0].id == 9);
    std::vector<float> bad(d, 0.0f);
    bad[3] = std::nanf("");
    CHECK(ix->Insert(10, bad.data()).code() == StatusCode::kInvalidArgument);

    // cosine
    Options oc = SmallOptions(2, Payload::kVectors, Maintenance::kInline);
    oc.metric = Metric::kCosine;
    std::unique_ptr<Index> cx;
    CHECK(Index::Create(oc, &cx).ok());
    const float a[2] = {3, 0}, b[2] = {0, 5}, q[2] = {1, 0};
    cx->Insert(1, a);
    cx->Insert(2, b);
    cx->Search(q, 2, &h);
    CHECK(h.size() == 2 && h[0].id == 1 && std::fabs(h[0].distance) < 1e-6f && std::fabs(h[1].distance - 1.0f) < 1e-5f);

    // limits
    Options ol = SmallOptions(d, Payload::kVectors, Maintenance::kInline);
    ol.max_records = 100;
    std::unique_ptr<Index> lx;
    CHECK(Index::Create(ol, &lx).ok());
    auto w = RandVecs(101, d, 9);
    for (int i = 0; i < 100; i++) CHECK(lx->Insert(i, w.data() + (std::size_t)i * d).ok());
    CHECK(lx->Insert(100, w.data() + 100 * d).code() == StatusCode::kCapacityExceeded);
    CHECK(lx->UpdateVector(5, w.data() + 100 * d).ok());
    CHECK(lx->Delete(0).ok());
    CHECK(lx->Insert(100, w.data() + 100 * d).ok());
    Options om = SmallOptions(d, Payload::kVectors, Maintenance::kInline);
    om.max_memory_bytes = 1 << 20;
    CHECK(Index::Create(om, &lx).ok());
    int inserted = 0;
    for (int i = 0; i < 100000; i++)
    {
        std::vector<float> x(d, (float)i);
        Status s = lx->Insert(i, x.data(), std::string(100, 'x'));
        if (!s.ok()) { CHECK(s.code() == StatusCode::kCapacityExceeded); break; }
        inserted++;
    }
    std::printf("  memory limit 1 MiB: %d records accepted, accounted %llu B\n", inserted, (unsigned long long)lx->GetStats().memory.total());
    CHECK(inserted > 100 && inserted < 100000 && lx->GetStats().memory.total() <= (1u << 20));
}

// random inserts, deletes, vector and value updates against a std::map model; then all-partition search == brute force
static void TestChurn(Payload pl, std::uint32_t d, Maintenance m)
{
    std::printf("[churn] payload=%s d=%u %s\n", pl == Payload::kCodes ? "codes" : "vectors", d, m == Maintenance::kInline ? "inline" : "background");
    std::unique_ptr<Index> ix;
    Options o = SmallOptions(d, pl, m);
    CHECK(Index::Create(o, &ix).ok());
    std::mt19937_64 g(11);
    auto pool = RandVecs(60000, d, 77, 30);
    std::map<std::uint64_t, std::vector<float>> model;
    std::map<std::uint64_t, int> ver;
    std::uint64_t next = 0;
    std::size_t vi = 0;
    for (int op = 0; op < 40000; op++)
    {
        const int r = (int)(g() % 100);
        const float *x = pool.data() + (vi++ % 60000) * d;
        if (r < 55 || model.size() < 50)
        {
            CHECK(ix->Insert(next, x, ValueOf(next, 0)).ok());
            model[next].assign(x, x + d);
            ver[next] = 0;
            next++;
        }
        else
        {
            auto it = model.begin();
            std::advance(it, g() % model.size());
            const std::uint64_t id = it->first;
            if (r < 85) { CHECK(ix->Delete(id).ok()); model.erase(id); ver.erase(id); }
            else if (r < 95) { CHECK(ix->UpdateVector(id, x).ok()); model[id].assign(x, x + d); }
            else { ver[id]++; CHECK(ix->UpdateValue(id, ValueOf(id, ver[id])).ok()); }
        }
    }
    ix->WaitIdle();
    Stats st = ix->GetStats();
    std::printf("  live %llu (model %zu) partitions %u splits %llu merges %llu rebuilds %llu reassigned %llu slots %llu\n", (unsigned long long)st.live, model.size(), st.partitions,
                (unsigned long long)st.splits, (unsigned long long)st.merges, (unsigned long long)st.rebuilds, (unsigned long long)st.reassigned, (unsigned long long)st.slots);
    CHECK(st.live == model.size());
    if (m == Maintenance::kInline) CHECK(st.slots < next); // slots of deleted records were reused (in background mode
                                                           // this depends on timing: compaction may finish after the stream)
    for (const auto &kv : model)
    {
        Record rr;
        const bool found = ix->Get(kv.first, &rr).ok();
        if (!found || rr.vector != kv.second || rr.value != ValueOf(kv.first, ver[kv.first]))
        {
            std::printf("  record %llu: %s (value '%s', expected '%s')\n", (unsigned long long)kv.first,
                        !found ? "missing" : rr.vector != kv.second ? "vector differs" : "value differs", found ? rr.value.c_str() : "",
                        ValueOf(kv.first, ver[kv.first]).c_str());
            CHECK(false);
            break;
        }
    }
    auto qs = RandVecs(40, d, 78, 30);
    double recAll = 0, recExact = 0, recDefault = 0;
    std::vector<Hit> h;
    for (int q = 0; q < 40; q++)
    {
        const float *qq = qs.data() + (std::size_t)q * d;
        auto t = BruteForce(model, qq, d, 10);
        ix->Search(qq, 10, &h, {0, true, true});
        recExact += Overlap(h, t);
        for (const auto &x : h) CHECK(ValueMatches(x));
        ix->Search(qq, 10, &h, {100000, true, false});
        recAll += Overlap(h, t);
        for (const auto &x : h) CHECK(model.count(x.id) && ValueMatches(x));
        ix->Search(qq, 10, &h);
        recDefault += Overlap(h, t);
    }
    std::printf("  recall@10 exact %.4f, all partitions %.4f, nprobe %u %.4f\n", recExact / 40, recAll / 40, o.nprobe, recDefault / 40);
    CHECK(recExact / 40 > 0.9999);
    CHECK(recAll / 40 >= (pl == Payload::kCodes ? 0.98 : 0.9999));
}

// readers and writers at once; every hit must be a live-looking record whose value names its id (catches slot reuse
// while readable), and a record must be found right after its insert returned
static void TestConcurrent(Payload pl, std::uint32_t d)
{
    std::printf("[concurrent] payload=%s d=%u\n", pl == Payload::kCodes ? "codes" : "vectors", d);
    std::unique_ptr<Index> ix;
    Options o = SmallOptions(d, pl, Maintenance::kBackground);
    CHECK(Index::Create(o, &ix).ok());
    auto pool = RandVecs(40000, d, 99, 50);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> searches{0}, bad{0}, missed{0}, writes{0};
    std::vector<std::thread> th;
    for (int t = 0; t < 4; t++)
        th.emplace_back([&, t] {
            std::vector<Hit> h;
            std::mt19937 g(t);
            while (!stop.load())
            {
                const float *q = pool.data() + (g() % 40000) * d;
                ix->Search(q, 10, &h, {0, true, false});
                std::set<std::uint64_t> ids;
                for (const auto &x : h) if (!ValueMatches(x) || !ids.insert(x.id).second) bad++;
                searches++;
            }
        });
    for (int w = 0; w < 2; w++)
        th.emplace_back([&, w] {
            std::vector<Hit> h;
            std::mt19937 g(100 + w);
            std::vector<std::uint64_t> mine;
            for (int i = 0; i < 20000; i++)
            {
                const std::uint64_t id = (std::uint64_t)w << 32 | (std::uint64_t)i;
                const float *x = pool.data() + ((std::size_t)w * 20000 + i) * d;
                if (ix->Insert(id, x, ValueOf(id, 0)).ok()) mine.push_back(id);
                ix->Search(x, 1, &h);
                if (h.empty() || h[0].id != id) missed++;
                if (mine.size() > 100 && g() % 3 == 0)
                {
                    const std::size_t k = g() % mine.size();
                    ix->Delete(mine[k]);
                    mine[k] = mine.back();
                    mine.pop_back();
                }
                writes++;
            }
        });
    for (std::size_t i = 4; i < th.size(); i++) th[i].join();
    stop = true;
    for (int i = 0; i < 4; i++) th[i].join();
    ix->WaitIdle();
    Stats st = ix->GetStats();
    std::printf("  searches %llu writes %llu bad hits %llu missed-after-insert %llu | live %llu partitions %u splits %llu merges %llu rebuilds %llu\n",
                (unsigned long long)searches, (unsigned long long)writes, (unsigned long long)bad, (unsigned long long)missed, (unsigned long long)st.live, st.partitions,
                (unsigned long long)st.splits, (unsigned long long)st.merges, (unsigned long long)st.rebuilds);
    CHECK(bad == 0);
    CHECK(missed == 0);
}

int main()
{
    const auto t0 = std::chrono::steady_clock::now();
    TestKernels();
    TestRaBitQ();
    TestRecordSemantics();
    TestColdStartAndVisibility(Payload::kVectors, 32);
    TestColdStartAndVisibility(Payload::kCodes, 256);
    TestChurn(Payload::kVectors, 24, Maintenance::kInline);
    TestChurn(Payload::kCodes, 300, Maintenance::kInline);
    TestChurn(Payload::kVectors, 24, Maintenance::kBackground);
    TestChurn(Payload::kCodes, 300, Maintenance::kBackground);
    TestConcurrent(Payload::kVectors, 32);
    TestConcurrent(Payload::kCodes, 256);
    std::printf("\n%d / %d checks passed (%.1f s), isa %s\n", g_checks - g_fail, g_checks,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), IsaName(simd::GetKernels(Isa::kAuto).isa));
    return g_fail ? 1 : 0;
}
