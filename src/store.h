// Record store: one slot per record version, in chunks that are never moved or freed while the index lives, so a
// reader may hold a slot number without a lock. A slot holds the vector, the caller's id, the timestamp, the value and
// a state byte. Writers are serialized by the index; readers check the state before trusting a slot.
//
// Slot life: kFree -> kLive (Insert) -> kDead (Delete / vector replaced) -> kFree only when no reader can still reach
// it (see Retire in index.cpp: a dead slot is released when the last layout that could lead a reader to it is gone).
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace reflexdb
{

enum SlotState : std::uint8_t
{
    kFree = 0,
    kLive = 1,
    kDead = 2,
};

class RecordStore
{
  public:
    static constexpr std::uint32_t kChunkShift = 10, kChunkSlots = 1u << kChunkShift;

    explicit RecordStore(std::uint32_t p_dim);
    ~RecordStore();

    std::uint32_t Dim() const { return m_dim; }
    // slots ever handed out: every slot below this has an allocated chunk
    std::uint32_t HighWater() const { return m_hwm.load(std::memory_order_acquire); }

    // writer side ------------------------------------------------------------------------------------------------
    // a free slot (reused or new); its contents are written by the caller, then Publish makes it live
    bool Allocate(std::uint32_t *p_slot);
    void Write(std::uint32_t p_slot, std::uint64_t p_id, const float *p_vec, std::uint64_t p_ts, std::shared_ptr<const std::string> p_value);
    void Publish(std::uint32_t p_slot) { State(p_slot).store(kLive, std::memory_order_release); }
    void Kill(std::uint32_t p_slot) { State(p_slot).store(kDead, std::memory_order_release); }
    void SetValue(std::uint32_t p_slot, std::shared_ptr<const std::string> p_value, std::uint64_t p_ts);
    // dead slots that can no longer be reached by any reader; called from any thread (a reader dropping a layout)
    void Release(const std::vector<std::uint32_t> &p_slots);

    // reader side ------------------------------------------------------------------------------------------------
    const float *Vec(std::uint32_t p_slot) const { return Chunk(p_slot)->vec + (std::size_t)(p_slot & (kChunkSlots - 1)) * m_dim; }
    std::uint64_t Id(std::uint32_t p_slot) const { return Chunk(p_slot)->id[p_slot & (kChunkSlots - 1)]; }
    std::uint64_t Timestamp(std::uint32_t p_slot) const { return Chunk(p_slot)->ts[p_slot & (kChunkSlots - 1)].load(std::memory_order_acquire); }
    bool IsLive(std::uint32_t p_slot) const { return State(p_slot).load(std::memory_order_acquire) == kLive; }
    SlotState StateOf(std::uint32_t p_slot) const { return (SlotState)State(p_slot).load(std::memory_order_acquire); }
    std::shared_ptr<const std::string> Value(std::uint32_t p_slot) const
    {
        return std::atomic_load_explicit(&Chunk(p_slot)->value[p_slot & (kChunkSlots - 1)], std::memory_order_acquire);
    }

    // accounting
    std::uint64_t ChunkBytes() const { return m_chunkBytes.load(std::memory_order_relaxed); }
    std::uint64_t ValueBytes() const { return m_valueBytes.load(std::memory_order_relaxed); }
    std::uint32_t FreeSlots() const;
    // bytes the next Allocate adds (a new chunk), 0 when a free slot or room in the last chunk exists
    std::uint64_t NextAllocCost() const
    {
        if (FreeSlots() > 0 || (m_hwm.load() >> kChunkShift) < m_numChunks) return 0;
        return sizeof(ChunkData) + (std::uint64_t)kChunkSlots * m_dim * sizeof(float);
    }

  private:
    struct ChunkData
    {
        float *vec;                                   // kChunkSlots x dim
        std::uint64_t id[kChunkSlots];
        std::atomic<std::uint64_t> ts[kChunkSlots];
        std::atomic<std::uint8_t> state[kChunkSlots];
        std::shared_ptr<const std::string> value[kChunkSlots];
    };
    struct Directory
    {
        std::uint32_t cap = 0;
        std::unique_ptr<std::atomic<ChunkData *>[]> chunks;
    };

    ChunkData *Chunk(std::uint32_t p_slot) const
    {
        return m_dir.load(std::memory_order_acquire)->chunks[p_slot >> kChunkShift].load(std::memory_order_acquire);
    }
    std::atomic<std::uint8_t> &State(std::uint32_t p_slot) const { return Chunk(p_slot)->state[p_slot & (kChunkSlots - 1)]; }
    static std::uint64_t ValueCost(const std::shared_ptr<const std::string> &p_v) { return p_v ? p_v->capacity() + 64 : 0; }

    const std::uint32_t m_dim;
    std::atomic<std::uint32_t> m_hwm{0};
    std::atomic<Directory *> m_dir{nullptr};
    std::vector<std::unique_ptr<Directory>> m_dirs; // every directory ever published (small; freed at destruction)
    std::uint32_t m_numChunks = 0;
    mutable std::mutex m_freeLock;
    std::vector<std::uint32_t> m_free;
    std::atomic<std::uint64_t> m_chunkBytes{0}, m_valueBytes{0};
};

} // namespace reflexdb
