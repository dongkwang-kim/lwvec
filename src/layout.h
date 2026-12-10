// What a search reads: an immutable Layout (the set of partitions and their routing table) published by one atomic
// pointer swap. Partitions are shared between consecutive layouts; the only in-place change is an append (entry
// written first, then `count` published with a release store), so a search that loaded `count` sees whole entries.
// (Benign race, intended: the SIMD scan of a coded partition reads whole 32-entry blocks, so it may read the bytes of
// entry >= count while an append writes them; those lanes are discarded. tests/tsan.supp silences it.)
// Everything else (split, merge, reassign, compaction, growth, the flat -> partitioned switch) builds new partition
// objects and publishes a new layout, so a search sees either the old or the new arrangement, never a mix.
//
// Reclamation: a layout holds a reference to the next one (`newer`). A dead record slot removed from the partitions
// is attached to the layout that no longer contains it (`retired`) and released when that layout is destroyed; since
// every older layout keeps it alive through `newer`, that happens only when no reader can still reach the slot.
#pragma once

#include "store.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace reflexdb
{

struct Centre
{
    std::vector<float> c;    // dim
    std::vector<float> crot; // R c (padded; coded payload only)
    float c2 = 0;            // |c|^2
};
using CentrePtr = std::shared_ptr<const Centre>;

struct Partition
{
    CentrePtr centre;
    std::uint32_t cap = 0;              // multiple of 32
    std::atomic<std::uint32_t> count{0};
    std::uint32_t *slots = nullptr;     // cap record slots
    float *vecs = nullptr;              // vector payload: cap x dim
    float *r2 = nullptr, *g = nullptr, *fc = nullptr; // coded payload: cap each
    std::uint8_t *signs = nullptr;      // coded payload: cap / 32 blocks of bytes x 32
    void *mem = nullptr;
    std::size_t bytes = 0;
    std::atomic<std::uint64_t> *acct = nullptr;

    Partition() = default;
    Partition(const Partition &) = delete;
    ~Partition()
    {
        std::free(mem);
        if (acct) acct->fetch_sub(bytes, std::memory_order_relaxed);
    }
};
using PartitionPtr = std::shared_ptr<Partition>;

struct Routing
{
    std::vector<std::uint32_t> part; // row -> partition id
    std::vector<float> cen;          // rows x dim
    std::vector<float> c2;           // rows
};

struct Layout
{
    bool partitioned = false;
    std::vector<PartitionPtr> parts;          // by partition id; null = unused id
    std::shared_ptr<const Routing> routing;   // null while flat
    std::vector<std::uint32_t> retired;
    RecordStore *store = nullptr;
    std::shared_ptr<Layout> newer;            // written once by the writer after the next layout is published

    ~Layout()
    {
        if (store) store->Release(retired);
        // unlink a chain of layouts nobody else holds without recursion
        std::shared_ptr<Layout> n = std::move(newer);
        while (n && n.use_count() == 1)
        {
            std::shared_ptr<Layout> next = std::move(n->newer);
            n.reset();
            n = std::move(next);
        }
    }
};
using LayoutPtr = std::shared_ptr<Layout>;

} // namespace reflexdb
