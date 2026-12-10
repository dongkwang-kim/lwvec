/* C API of reflexdb (for ctypes / JNI / other languages). Thin wrapper over reflexdb::Index; see reflexdb.h for the
 * semantics. All functions return 0 on success or a reflexdb::StatusCode value (> 0). */
#ifndef REFLEXDB_C_H_
#define REFLEXDB_C_H_

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rdb_index rdb_index;

typedef struct rdb_options
{
    uint32_t dim;
    int metric;            /* 0 = L2, 1 = cosine */
    int payload;           /* 0 = auto, 1 = vectors, 2 = codes */
    uint32_t flat_threshold;
    uint32_t partition_limit;
    uint32_t nprobe;
    int inline_maintenance; /* 1 = maintenance runs inside the calls (deterministic) */
    uint64_t max_records;
    uint64_t max_memory_bytes;
} rdb_options;

void rdb_default_options(rdb_options *o);
int rdb_create(const rdb_options *o, rdb_index **out);
void rdb_destroy(rdb_index *ix);

int rdb_insert(rdb_index *ix, uint64_t id, const float *vec, const void *value, size_t value_len, uint64_t ts);
int rdb_upsert(rdb_index *ix, uint64_t id, const float *vec, const void *value, size_t value_len, uint64_t ts);
int rdb_update_value(rdb_index *ix, uint64_t id, const void *value, size_t value_len, uint64_t ts);
int rdb_delete(rdb_index *ix, uint64_t id);

/* k nearest: ids / distances / timestamps (any may be NULL) get up to k entries; *n_out = number found.
 * nprobe 0 = default; exact != 0 forces the exact scan. */
int rdb_search(const rdb_index *ix, const float *query, uint32_t k, uint32_t nprobe, int exact, uint64_t *ids,
               float *dists, uint64_t *timestamps, uint32_t *n_out);
/* value of a record: copies at most cap bytes into buf, *len_out = full length */
int rdb_get_value(const rdb_index *ix, uint64_t id, void *buf, size_t cap, size_t *len_out);
uint64_t rdb_size(const rdb_index *ix);
uint64_t rdb_memory_bytes(const rdb_index *ix);

#ifdef __cplusplus
}
#endif
#endif
