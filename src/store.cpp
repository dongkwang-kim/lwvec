#include "store.h"

#include <cstdlib>
#include <cstring>
#include <new>
#include <cstdio>
#include <execinfo.h>
#include <unistd.h>

namespace reflexdb
{

RecordStore::RecordStore(std::uint32_t p_dim) : m_dim(p_dim)
{
    auto d = std::make_unique<Directory>();
    d->cap = 16;
    d->chunks.reset(new std::atomic<ChunkData *>[d->cap]);
    for (std::uint32_t i = 0; i < d->cap; i++) d->chunks[i].store(nullptr);
    m_dir.store(d.get());
    m_dirs.push_back(std::move(d));
}

RecordStore::~RecordStore()
{
    Directory *d = m_dir.load();
    for (std::uint32_t i = 0; i < m_numChunks; i++)
    {
        ChunkData *c = d->chunks[i].load();
        std::free(c->vec);
        delete c;
    }
}

bool RecordStore::Allocate(std::uint32_t *p_slot)
{
    {
        std::lock_guard<std::mutex> lock(m_freeLock);
        if (!m_free.empty())
        {
            *p_slot = m_free.back();
            m_free.pop_back();
            return true;
        }
    }
    const std::uint32_t s = m_hwm.load(std::memory_order_relaxed);
    if (s == 0xFFFFFFFFu) return false;
    if ((s >> kChunkShift) >= m_numChunks)
    {
        Directory *d = m_dir.load();
        if (m_numChunks == d->cap)
        {
            // a larger directory with the same chunk pointers; the old one stays readable (kept until destruction)
            auto nd = std::make_unique<Directory>();
            nd->cap = d->cap * 2;
            nd->chunks.reset(new std::atomic<ChunkData *>[nd->cap]);
            for (std::uint32_t i = 0; i < nd->cap; i++) nd->chunks[i].store(i < d->cap ? d->chunks[i].load() : nullptr);
            d = nd.get();
            m_dir.store(d, std::memory_order_release);
            m_dirs.push_back(std::move(nd));
        }
        ChunkData *c = new (std::nothrow) ChunkData();
        if (!c) return false;
        const std::size_t vb = (std::size_t)kChunkSlots * m_dim * sizeof(float);
        c->vec = (float *)std::aligned_alloc(64, (vb + 63) / 64 * 64);
        if (!c->vec) { delete c; return false; }
        for (std::uint32_t i = 0; i < kChunkSlots; i++) { c->state[i].store(kFree); c->ts[i].store(0); }
        d->chunks[m_numChunks].store(c, std::memory_order_release);
        m_numChunks++;
        m_chunkBytes.fetch_add(sizeof(ChunkData) + vb, std::memory_order_relaxed);
    }
    *p_slot = s;
    m_hwm.store(s + 1, std::memory_order_release);
    return true;
}

void RecordStore::Write(std::uint32_t p_slot, std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts, std::shared_ptr<const std::string> p_value)
{
    ChunkData *c = Chunk(p_slot);
    const std::uint32_t i = p_slot & (kChunkSlots - 1);
    std::memcpy(c->vec + (std::size_t)i * m_dim, p_vec, sizeof(float) * m_dim);
    c->id[i] = p_id;
    c->ts[i].store(p_ts, std::memory_order_relaxed);
    m_valueBytes.fetch_add(ValueCost(p_value), std::memory_order_relaxed);
    auto old = std::atomic_exchange_explicit(&c->value[i], std::move(p_value), std::memory_order_acq_rel);
    m_valueBytes.fetch_sub(ValueCost(old), std::memory_order_relaxed);
}

void RecordStore::SetValue(std::uint32_t p_slot, std::shared_ptr<const std::string> p_value, std::uint64_t p_ts)
{
    ChunkData *c = Chunk(p_slot);
    const std::uint32_t i = p_slot & (kChunkSlots - 1);
    m_valueBytes.fetch_add(ValueCost(p_value), std::memory_order_relaxed);
    auto old = std::atomic_exchange_explicit(&c->value[i], std::move(p_value), std::memory_order_acq_rel);
    m_valueBytes.fetch_sub(ValueCost(old), std::memory_order_relaxed);
    c->ts[i].store(p_ts, std::memory_order_release);
}

void RecordStore::Release(const std::vector<std::uint32_t> &p_slots)
{
    if (p_slots.empty()) return;
    for (std::uint32_t s : p_slots)
    {
        ChunkData *c = Chunk(s);
        const std::uint32_t i = s & (kChunkSlots - 1);
        static const bool s_check = std::getenv("REFLEXDB_CHECK_RELEASE") != nullptr;
        if (s_check && c->state[i].load() != kDead)
        {
            std::fprintf(stderr, "[reflexdb] BUG: releasing slot %u in state %d (id %llu)\n", s, (int)c->state[i].load(), (unsigned long long)c->id[i]);
            void *bt[32];
            backtrace_symbols_fd(bt, backtrace(bt, 32), 2);
            std::abort();
        }
        auto old = std::atomic_exchange_explicit(&c->value[i], std::shared_ptr<const std::string>(), std::memory_order_acq_rel);
        m_valueBytes.fetch_sub(ValueCost(old), std::memory_order_relaxed);
        c->state[i].store(kFree, std::memory_order_release);
    }
    std::lock_guard<std::mutex> lock(m_freeLock);
    m_free.insert(m_free.end(), p_slots.begin(), p_slots.end());
}

std::uint32_t RecordStore::FreeSlots() const
{
    std::lock_guard<std::mutex> lock(m_freeLock);
    return (std::uint32_t)m_free.size();
}

} // namespace reflexdb
