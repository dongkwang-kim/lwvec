"""ctypes binding of the reflexdb C API (include/reflexdb/reflexdb_c.h)."""
import ctypes as C
import os

import numpy as np


class _Opts(C.Structure):
    _fields_ = [("dim", C.c_uint32), ("metric", C.c_int), ("payload", C.c_int), ("flat_threshold", C.c_uint32),
                ("partition_limit", C.c_uint32), ("nprobe", C.c_uint32), ("inline_maintenance", C.c_int),
                ("max_records", C.c_uint64), ("max_memory_bytes", C.c_uint64)]


def _lib(path=None):
    path = path or os.environ.get("REFLEXDB_LIB") or os.path.join(os.path.dirname(__file__), "..", "build", "libreflexdb_c.so")
    lib = C.CDLL(path)
    lib.rdb_create.argtypes = [C.POINTER(_Opts), C.POINTER(C.c_void_p)]
    lib.rdb_destroy.argtypes = [C.c_void_p]
    lib.rdb_insert.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_char_p, C.c_size_t, C.c_uint64]
    lib.rdb_upsert.argtypes = lib.rdb_insert.argtypes
    lib.rdb_delete.argtypes = [C.c_void_p, C.c_uint64]
    lib.rdb_search.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32, C.c_uint32, C.c_int, C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_uint32)]
    lib.rdb_get_value.argtypes = [C.c_void_p, C.c_uint64, C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
    lib.rdb_size.argtypes = [C.c_void_p]
    lib.rdb_size.restype = C.c_uint64
    lib.rdb_memory_bytes.argtypes = [C.c_void_p]
    lib.rdb_memory_bytes.restype = C.c_uint64
    lib.rdb_default_options.argtypes = [C.POINTER(_Opts)]
    return lib


class Index:
    def __init__(self, dim, metric="l2", payload="auto", flat_threshold=4096, partition_limit=2048, nprobe=32,
                 inline=True, lib=None):
        self._l = _lib(lib)
        o = _Opts()
        self._l.rdb_default_options(C.byref(o))
        o.dim, o.metric = dim, {"l2": 0, "cosine": 1}[metric]
        o.payload = {"auto": 0, "vectors": 1, "codes": 2}[payload]
        o.flat_threshold, o.partition_limit, o.nprobe, o.inline_maintenance = flat_threshold, partition_limit, nprobe, int(inline)
        h = C.c_void_p()
        rc = self._l.rdb_create(C.byref(o), C.byref(h))
        if rc:
            raise RuntimeError(f"rdb_create failed: {rc}")
        self._h, self.dim = h, dim

    def __del__(self):
        if getattr(self, "_h", None):
            self._l.rdb_destroy(self._h)
            self._h = None

    def _vec(self, v):
        v = np.ascontiguousarray(v, dtype=np.float32)
        assert v.shape == (self.dim,)
        return v

    def insert(self, id, vec, value=b"", ts=0, upsert=False):
        v = self._vec(vec)
        f = self._l.rdb_upsert if upsert else self._l.rdb_insert
        rc = f(self._h, id, v.ctypes.data, value, len(value), ts)
        if rc:
            raise RuntimeError(f"insert {id}: {rc}")

    def delete(self, id):
        return self._l.rdb_delete(self._h, id) == 0

    def search(self, q, k, nprobe=0, exact=False):
        v = self._vec(q)
        ids = np.zeros(k, np.uint64)
        d = np.zeros(k, np.float32)
        n = C.c_uint32()
        rc = self._l.rdb_search(self._h, v.ctypes.data, k, nprobe, int(exact), ids.ctypes.data, d.ctypes.data, None, C.byref(n))
        if rc:
            raise RuntimeError(f"search: {rc}")
        return ids[: n.value].astype(np.int64), d[: n.value]

    def value(self, id, cap=4096):
        buf = C.create_string_buffer(cap)
        n = C.c_size_t()
        if self._l.rdb_get_value(self._h, id, buf, cap, C.byref(n)):
            return None
        return buf.raw[: n.value]

    def __len__(self):
        return self._l.rdb_size(self._h)

    def memory_bytes(self):
        return self._l.rdb_memory_bytes(self._h)
