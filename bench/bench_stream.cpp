// Streaming benchmark: starts empty, inserts base vectors in order, and at each checkpoint measures search recall@k
// (against brute force over what has been inserted), latency percentiles, QPS and memory. Optionally a mixed phase
// (search / insert / delete from several threads) follows, then recall over the live set.
//
//   bench_stream --base F --query F --n N [--nq 1000] [--k 10] [--checkpoints a,b,..] [--nprobe 8,16,..]
//                [--payload auto|vectors|codes] [--threads 8] [--limit 2048] [--flat 4096] [--isa auto|scalar|avx2|avx512]
//                [--mixed OPS] [--csv FILE] [--label NAME]
// File formats: .fbin (uint32 n, uint32 d, float32 rows) and .u8bin (same header, uint8 rows).
#include "reflexdb/reflexdb.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace reflexdb;
using Clock = std::chrono::steady_clock;

static std::vector<float> Load(const std::string &p_path, std::size_t p_max, std::uint32_t *p_dim, std::size_t *p_n)
{
    FILE *f = std::fopen(p_path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", p_path.c_str()); std::exit(1); }
    std::uint32_t hdr[2];
    if (std::fread(hdr, 4, 2, f) != 2) std::exit(1);
    const std::size_t n = std::min<std::size_t>(hdr[0], p_max);
    const std::uint32_t d = hdr[1];
    const bool u8 = p_path.size() > 6 && p_path.substr(p_path.size() - 6) == ".u8bin";
    std::vector<float> v(n * d);
    if (u8)
    {
        std::vector<std::uint8_t> b(n * d);
        if (std::fread(b.data(), 1, b.size(), f) != b.size()) std::exit(1);
        for (std::size_t i = 0; i < b.size(); i++) v[i] = b[i];
    }
    else if (std::fread(v.data(), 4, v.size(), f) != v.size()) std::exit(1);
    std::fclose(f);
    *p_dim = d;
    *p_n = n;
    return v;
}

static std::vector<std::uint32_t> ParseList(const std::string &p_s)
{
    std::vector<std::uint32_t> r;
    std::size_t i = 0;
    while (i < p_s.size())
    {
        std::size_t j = p_s.find(',', i);
        if (j == std::string::npos) j = p_s.size();
        r.push_back((std::uint32_t)std::stoul(p_s.substr(i, j - i)));
        i = j + 1;
    }
    return r;
}

template <typename F> static void ParallelFor(std::size_t p_n, int p_threads, F p_f)
{
    std::atomic<std::size_t> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < p_threads; t++)
        th.emplace_back([&] {
            for (std::size_t i; (i = next.fetch_add(1)) < p_n;) p_f(i);
        });
    for (auto &x : th) x.join();
}

// exact top-k ids among the given base rows
static std::vector<std::vector<std::uint64_t>> Truth(const std::vector<float> &p_base, const std::vector<std::uint64_t> &p_rows, const std::vector<float> &p_q, std::size_t p_nq,
                                                     std::uint32_t p_d, std::uint32_t p_k, int p_threads)
{
    std::vector<std::vector<std::uint64_t>> t(p_nq);
    ParallelFor(p_nq, p_threads, [&](std::size_t qi) {
        const float *q = p_q.data() + qi * p_d;
        std::vector<std::pair<float, std::uint64_t>> best;
        float thr = std::numeric_limits<float>::max();
        for (std::uint64_t r : p_rows)
        {
            const float *x = p_base.data() + r * p_d;
            float s = 0;
            for (std::uint32_t j = 0; j < p_d; j++) { const float df = q[j] - x[j]; s += df * df; }
            if (s >= thr) continue;
            best.emplace_back(s, r);
            if (best.size() >= 4 * (std::size_t)p_k)
            {
                std::nth_element(best.begin(), best.begin() + (p_k - 1), best.end());
                best.resize(p_k);
                thr = best[p_k - 1].first;
            }
        }
        std::sort(best.begin(), best.end());
        for (std::size_t i = 0; i < best.size() && i < p_k; i++) t[qi].push_back(best[i].second);
    });
    return t;
}

struct Pct { double p50, p95, p99, mean; };
static Pct Percentiles(std::vector<double> p_v)
{
    if (p_v.empty()) return {0, 0, 0, 0};
    std::sort(p_v.begin(), p_v.end());
    auto at = [&](double q) { return p_v[std::min(p_v.size() - 1, (std::size_t)(q * p_v.size()))]; };
    double s = 0;
    for (double x : p_v) s += x;
    return {at(0.50), at(0.95), at(0.99), s / p_v.size()};
}

static FILE *g_csv = nullptr;
static std::string g_label;

static void MeasureSearch(const Index &p_ix, const std::vector<float> &p_q, std::size_t p_nq, std::uint32_t p_d, std::uint32_t p_k, const std::vector<std::vector<std::uint64_t>> &p_truth,
                          std::uint32_t p_nprobe, bool p_exact, int p_threads, std::size_t p_n, const char *p_phase)
{
    std::vector<double> lat(p_nq);
    std::vector<double> rec(p_nq);
    const auto t0 = Clock::now();
    ParallelFor(p_nq, p_threads, [&](std::size_t qi) {
        std::vector<Hit> h;
        SearchParams sp;
        sp.nprobe = p_nprobe;
        sp.exact = p_exact;
        const auto a = Clock::now();
        p_ix.Search(p_q.data() + qi * p_d, p_k, &h, sp);
        lat[qi] = std::chrono::duration<double, std::micro>(Clock::now() - a).count();
        std::set<std::uint64_t> t(p_truth[qi].begin(), p_truth[qi].end());
        std::size_t c = 0;
        for (const auto &x : h) c += t.count(x.id);
        rec[qi] = p_truth[qi].empty() ? 1.0 : (double)c / p_truth[qi].size();
    });
    const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
    double r = 0;
    for (double x : rec) r += x;
    r /= p_nq;
    const Pct p = Percentiles(lat);
    std::printf("  %-7s n=%-8zu %-6s nprobe=%-4u recall@%u=%.4f  lat us p50=%.0f p95=%.0f p99=%.0f  qps=%.0f\n", p_phase, p_n, p_exact ? "exact" : "index", p_nprobe, p_k, r, p.p50,
                p.p95, p.p99, p_nq / wall);
    if (g_csv)
        std::fprintf(g_csv, "%s,%s,search,%zu,%s,%u,%u,%.5f,%.1f,%.1f,%.1f,%.1f,%.0f\n", g_label.c_str(), p_phase, p_n, p_exact ? "exact" : "index", p_nprobe, p_k, r, p.p50, p.p95, p.p99,
                     p.mean, p_nq / wall);
}

static void PrintStats(const Index &p_ix, std::size_t p_n, const char *p_phase)
{
    const Stats s = p_ix.GetStats();
    const double mb = 1.0 / (1 << 20);
    std::printf("  %-7s n=%-8zu %s payload=%s isa=%s live=%llu partitions=%u (min %u max %u) splits=%llu merges=%llu rebuilds=%llu reassigned=%llu pending=%llu\n", p_phase, p_n,
                s.partitioned ? "partitioned" : "flat", s.payload == Payload::kCodes ? "codes" : "vectors", IsaName(s.isa), (unsigned long long)s.live, s.partitions, s.min_partition,
                s.max_partition, (unsigned long long)s.splits, (unsigned long long)s.merges, (unsigned long long)s.rebuilds, (unsigned long long)s.reassigned,
                (unsigned long long)s.pending_jobs);
    std::printf("          maintenance held the writer lock: max %.1f ms, total %.1f ms\n", s.maint_lock_max_us / 1000.0, s.maint_lock_total_us / 1000.0);
    std::printf("          memory MiB: total %.1f = vectors %.1f + partitions %.1f + values %.1f + ids %.1f + other %.1f  (%.0f B/record)\n", s.memory.total() * mb,
                s.memory.vectors * mb, s.memory.partitions * mb, s.memory.values * mb, s.memory.id_map * mb, s.memory.other * mb,
                s.live ? (double)s.memory.total() / s.live : 0.0);
    if (g_csv)
        std::fprintf(g_csv, "%s,%s,memory,%zu,%s,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n", g_label.c_str(), p_phase, p_n, s.partitioned ? "partitioned" : "flat", s.partitions,
                     (unsigned long long)s.memory.total(), (unsigned long long)s.memory.vectors, (unsigned long long)s.memory.partitions, (unsigned long long)s.memory.values,
                     (unsigned long long)s.memory.id_map, (unsigned long long)s.memory.other, (unsigned long long)s.splits);
}

int main(int argc, char **argv)
{
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const char *k, const char *def) { return a.count(k) ? a[k] : std::string(def); };
    const std::size_t n = std::stoull(get("--n", "100000")), nqMax = std::stoull(get("--nq", "1000"));
    const std::uint32_t k = (std::uint32_t)std::stoul(get("--k", "10"));
    const int threads = std::stoi(get("--threads", "8")), gtThreads = std::stoi(get("--gt-threads", "32"));
    const std::size_t mixed = std::stoull(get("--mixed", "0"));
    g_label = get("--label", "run");
    if (a.count("--csv"))
    {
        g_csv = std::fopen(a["--csv"].c_str(), "a");
    }

    std::uint32_t d, dq;
    std::size_t nb, nq;
    // the mixed phase inserts rows after the first n
    const std::vector<float> base = Load(get("--base", ""), n + mixed / 4 + 1, &d, &nb);
    const std::vector<float> qs = Load(get("--query", ""), nqMax, &dq, &nq);
    if (d != dq || nb < n) { std::fprintf(stderr, "dimension mismatch or too few rows\n"); return 1; }

    Options o;
    o.dim = d;
    const std::string pl = get("--payload", "auto");
    o.payload = pl == "vectors" ? Payload::kVectors : pl == "codes" ? Payload::kCodes : Payload::kAuto;
    o.partition_limit = (std::uint32_t)std::stoul(get("--limit", "2048"));
    o.flat_threshold = (std::uint32_t)std::stoul(get("--flat", "4096"));
    const std::string isa = get("--isa", "auto");
    for (Isa c : {Isa::kScalar, Isa::kAvx2, Isa::kAvx512, Isa::kNeon})
        if (isa == IsaName(c)) o.isa = c;
    std::unique_ptr<Index> ix;
    Status st = Index::Create(o, &ix);
    if (!st.ok()) { std::fprintf(stderr, "%s\n", st.ToString().c_str()); return 1; }

    std::vector<std::uint32_t> cps = a.count("--checkpoints") ? ParseList(a["--checkpoints"]) : std::vector<std::uint32_t>{(std::uint32_t)n};
    const std::vector<std::uint32_t> probes = ParseList(get("--nprobe", "8,16,32,64"));
    std::printf("# %s: n=%zu d=%u nq=%zu k=%u payload=%s limit=%u flat=%u threads=%d isa=%s\n", g_label.c_str(), n, d, nq, k, pl.c_str(), o.partition_limit, o.flat_threshold, threads,
                IsaName(ix->GetStats().isa));

    // ---- streaming inserts with checkpoints
    std::vector<double> insLat;
    std::size_t done = 0;
    std::string value(32, 'v'); // a small experience record per vector
    for (std::uint32_t cp : cps)
    {
        cp = (std::uint32_t)std::min<std::size_t>(cp, n);
        insLat.clear();
        const auto t0 = Clock::now();
        for (; done < cp; done++)
        {
            const auto s = Clock::now();
            std::memcpy(&value[0], &done, sizeof(done));
            ix->Insert(done, base.data() + done * d, value);
            insLat.push_back(std::chrono::duration<double, std::micro>(Clock::now() - s).count());
        }
        const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
        const Pct p = Percentiles(insLat);
        std::printf("\n[checkpoint %zu] inserts: %zu in %.2fs (%.0f/s)  lat us p50=%.1f p95=%.1f p99=%.1f max=%.0f\n", done, insLat.size(), wall, insLat.size() / std::max(wall, 1e-9),
                    p.p50, p.p95, p.p99, insLat.empty() ? 0.0 : *std::max_element(insLat.begin(), insLat.end()));
        if (g_csv)
            std::fprintf(g_csv, "%s,stream,insert,%zu,-,0,0,0,%.1f,%.1f,%.1f,%.1f,%.0f\n", g_label.c_str(), done, p.p50, p.p95, p.p99, p.mean, insLat.size() / std::max(wall, 1e-9));
        std::vector<std::uint64_t> rows(done);
        for (std::size_t i = 0; i < done; i++) rows[i] = i;
        const auto truth = Truth(base, rows, qs, nq, d, k, gtThreads);
        PrintStats(*ix, done, "stream");
        MeasureSearch(*ix, qs, nq, d, k, truth, 0, true, threads, done, "stream");
        for (std::uint32_t np : probes) MeasureSearch(*ix, qs, nq, d, k, truth, np, false, threads, done, "stream");
    }
    ix->WaitIdle();

    // ---- mixed phase: concurrent search / insert / delete
    if (mixed)
    {
        std::printf("\n[mixed] %zu ops from %d threads: 50%% search, 25%% insert, 25%% delete\n", mixed, threads);
        std::mutex lk;
        std::vector<std::uint64_t> live(n), gone;
        for (std::size_t i = 0; i < n; i++) live[i] = i;
        std::atomic<std::uint64_t> nextRow{n};
        std::vector<std::vector<double>> lat(3 * threads);
        std::atomic<std::size_t> opsLeft{mixed};
        const auto t0 = Clock::now();
        std::vector<std::thread> th;
        for (int t = 0; t < threads; t++)
            th.emplace_back([&, t] {
                std::mt19937_64 g(1000 + t);
                std::vector<Hit> h;
                std::string val(32, 'm');
                while (opsLeft.fetch_sub(1) > 0 && opsLeft.load() < mixed + 1)
                {
                    const int r = (int)(g() % 4);
                    const auto s = Clock::now();
                    if (r <= 1) ix->Search(qs.data() + (g() % nq) * d, k, &h);
                    else if (r == 2)
                    {
                        // a fresh row if any is left, else a deleted one again (same id, same vector)
                        std::uint64_t row = nextRow.fetch_add(1);
                        if (row >= nb)
                        {
                            std::lock_guard<std::mutex> l(lk);
                            if (gone.empty()) continue;
                            const std::size_t i = g() % gone.size();
                            row = gone[i];
                            gone[i] = gone.back();
                            gone.pop_back();
                        }
                        ix->Insert(row, base.data() + row * d, val);
                        std::lock_guard<std::mutex> l(lk);
                        live.push_back(row);
                    }
                    else
                    {
                        std::uint64_t id;
                        {
                            std::lock_guard<std::mutex> l(lk);
                            const std::size_t i = g() % live.size();
                            id = live[i];
                            live[i] = live.back();
                            live.pop_back();
                        }
                        ix->Delete(id);
                        std::lock_guard<std::mutex> l(lk);
                        gone.push_back(id);
                    }
                    lat[t * 3 + (r <= 1 ? 0 : r - 1)].push_back(std::chrono::duration<double, std::micro>(Clock::now() - s).count());
                }
            });
        for (auto &x : th) x.join();
        const double wall = std::chrono::duration<double>(Clock::now() - t0).count();
        const char *names[3] = {"search", "insert", "delete"};
        std::size_t total = 0;
        for (int kind = 0; kind < 3; kind++)
        {
            std::vector<double> all;
            for (int t = 0; t < threads; t++) all.insert(all.end(), lat[t * 3 + kind].begin(), lat[t * 3 + kind].end());
            total += all.size();
            const Pct p = Percentiles(all);
            std::printf("  %-6s %8zu ops  lat us p50=%.1f p95=%.1f p99=%.1f\n", names[kind], all.size(), p.p50, p.p95, p.p99);
            if (g_csv) std::fprintf(g_csv, "%s,mixed,%s,%zu,-,0,0,0,%.1f,%.1f,%.1f,%.1f,%.0f\n", g_label.c_str(), names[kind], all.size(), p.p50, p.p95, p.p99, p.mean, all.size() / wall);
        }
        std::printf("  throughput %.0f ops/s over %.2fs\n", total / wall, wall);
        PrintStats(*ix, live.size(), "mixed");
        ix->WaitIdle();
        PrintStats(*ix, live.size(), "settled");
        const auto truth = Truth(base, live, qs, nq, d, k, gtThreads);
        MeasureSearch(*ix, qs, nq, d, k, truth, 0, true, threads, live.size(), "settled");
        for (std::uint32_t np : probes) MeasureSearch(*ix, qs, nq, d, k, truth, np, false, threads, live.size(), "settled");
    }
    if (g_csv) std::fclose(g_csv);
    return 0;
}
