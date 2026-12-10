#include "reflexdb/reflexdb_c.h"

#include "reflexdb/reflexdb.h"

#include <cstring>

using namespace reflexdb;

struct rdb_index
{
    std::unique_ptr<Index> ix;
};

void rdb_default_options(rdb_options *o)
{
    const Options d;
    o->dim = 0;
    o->metric = 0;
    o->payload = 0;
    o->flat_threshold = d.flat_threshold;
    o->partition_limit = d.partition_limit;
    o->nprobe = d.nprobe;
    o->inline_maintenance = 0;
    o->max_records = 0;
    o->max_memory_bytes = 0;
}

int rdb_create(const rdb_options *o, rdb_index **out)
{
    if (!o || !out) return (int)StatusCode::kInvalidArgument;
    Options op;
    op.dim = o->dim;
    op.metric = o->metric == 1 ? Metric::kCosine : Metric::kL2;
    op.payload = o->payload == 1 ? Payload::kVectors : o->payload == 2 ? Payload::kCodes : Payload::kAuto;
    op.flat_threshold = o->flat_threshold;
    op.partition_limit = o->partition_limit;
    op.nprobe = o->nprobe;
    op.maintenance = o->inline_maintenance ? Maintenance::kInline : Maintenance::kBackground;
    op.max_records = o->max_records;
    op.max_memory_bytes = o->max_memory_bytes;
    auto h = new rdb_index;
    const Status st = Index::Create(op, &h->ix);
    if (!st.ok()) { delete h; return (int)st.code(); }
    *out = h;
    return 0;
}

void rdb_destroy(rdb_index *ix) { delete ix; }

static std::string_view View(const void *v, size_t n) { return v ? std::string_view((const char *)v, n) : std::string_view(); }

int rdb_insert(rdb_index *ix, uint64_t id, const float *vec, const void *value, size_t len, uint64_t ts)
{
    return (int)ix->ix->Insert(id, vec, View(value, len), ts).code();
}
int rdb_upsert(rdb_index *ix, uint64_t id, const float *vec, const void *value, size_t len, uint64_t ts)
{
    return (int)ix->ix->Upsert(id, vec, View(value, len), ts).code();
}
int rdb_update_value(rdb_index *ix, uint64_t id, const void *value, size_t len, uint64_t ts)
{
    return (int)ix->ix->UpdateValue(id, View(value, len), ts).code();
}
int rdb_delete(rdb_index *ix, uint64_t id) { return (int)ix->ix->Delete(id).code(); }

int rdb_search(const rdb_index *ix, const float *q, uint32_t k, uint32_t nprobe, int exact, uint64_t *ids, float *dists,
               uint64_t *ts, uint32_t *n_out)
{
    std::vector<Hit> hits;
    SearchParams sp;
    sp.nprobe = nprobe;
    sp.exact = exact != 0;
    const Status st = ix->ix->Search(q, k, &hits, sp);
    if (!st.ok()) return (int)st.code();
    for (size_t i = 0; i < hits.size(); i++)
    {
        if (ids) ids[i] = hits[i].id;
        if (dists) dists[i] = hits[i].distance;
        if (ts) ts[i] = hits[i].timestamp;
    }
    if (n_out) *n_out = (uint32_t)hits.size();
    return 0;
}

int rdb_get_value(const rdb_index *ix, uint64_t id, void *buf, size_t cap, size_t *len_out)
{
    Record r;
    const Status st = ix->ix->Get(id, &r);
    if (!st.ok()) return (int)st.code();
    if (buf) std::memcpy(buf, r.value.data(), std::min(cap, r.value.size()));
    if (len_out) *len_out = r.value.size();
    return 0;
}

uint64_t rdb_size(const rdb_index *ix) { return ix->ix->GetStats().live; }
uint64_t rdb_memory_bytes(const rdb_index *ix) { return ix->ix->GetStats().memory.total(); }
