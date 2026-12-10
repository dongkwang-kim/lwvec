# reflexdb

온디바이스 제어 경험을 저장·검색하는 경량 인메모리 벡터 인덱스. SN 모듈 Reflex DB의 1차년도 구현이다.
컨텍스트 벡터를 키로, 제어 경험(설정·변경량·보상 등)을 값으로 저장하고, 비슷한 상황의 과거 경험을 빠르게 찾는다.

- 빈 상태에서 시작한다. 레코드가 적을 때는 전수 검색(flat)을 하고, 늘어나면 백그라운드에서 분할(IVF) 인덱스로 바꾼다.
- 삽입이 끝난 레코드는 바로 다음 검색부터 보인다.
- 저차원은 벡터를 그대로, 고차원은 1-bit RaBitQ 코드 + 정확한 거리 재정렬로 검색한다.
- 분할·병합·재배치·정리는 내부에서 자동으로 한다.
- AVX-512 / AVX2 / NEON / scalar 중 실행 중인 CPU에 맞는 것을 고른다.
- 외부 의존성이 없는 C++17 라이브러리다. C API와 Python(ctypes) 바인딩을 함께 제공한다.

## 빌드

```sh
mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j
./reflexdb_test          # 정확성 테스트
```

| 산출물 | 내용 |
|---|---|
| `libreflexdb.a` | C++ 정적 라이브러리 (`include/reflexdb/reflexdb.h`) |
| `libreflexdb_c.so` | C API 공유 라이브러리 (`include/reflexdb/reflexdb_c.h`), Python·JNI용 |
| `reflexdb_test` | 정확성 테스트 |
| `bench_stream` | 데이터셋 스트리밍 벤치마크 |

`-march` 플래그는 필요 없다. SIMD 경로는 실행 시 CPU를 확인해서 고른다.
CMake 옵션: `REFLEXDB_SANITIZE=ON`(ASan/UBSan), `REFLEXDB_TSAN=ON`(함께 쓰면 ThreadSanitizer).

## C++ 사용법

```cpp
#include "reflexdb/reflexdb.h"
using namespace reflexdb;

Options opt;
opt.dim = 1280;                  // 인덱스마다 고정
opt.metric = Metric::kL2;        // 또는 Metric::kCosine
std::unique_ptr<Index> ix;
Status st = Index::Create(opt, &ix);

// 레코드 = (id, 벡터, 값, 시각). id는 호출자가 정하는 64-bit 키이고, 벡터와 별개다.
ix->Insert(42, ctx_vec, /*value=*/"iso=1600;exp=1/120;reward=0.91", /*timestamp=*/0);  // 0이면 현재 시각(ns)

std::vector<Hit> hits;
SearchParams sp;
sp.with_values = true;           // 결과에 값도 복사해 받기
ix->Search(query_vec, 10, &hits, sp);
for (const Hit &h : hits) { /* h.id, h.distance, h.timestamp, h.value */ }

ix->UpdateValue(42, "...");      // 값만 바꾸기 (벡터는 유지)
ix->UpdateVector(42, new_vec);   // 벡터만 바꾸기 (값은 유지)
ix->Upsert(43, vec, "...");      // 없으면 삽입, 있으면 교체
ix->Delete(42);
Record r; ix->Get(43, &r);       // 벡터, 값, 시각

Stats s = ix->GetStats();        // 모드, 파티션 수, 메모리 내역, 유지보수 통계
```

모든 함수는 `Status`를 돌려준다(`kOk`, `kInvalidArgument`, `kNotFound`, `kAlreadyExists`, `kCapacityExceeded`).
검색·조회는 여러 스레드에서 동시에 불러도 된다. 쓰기도 여러 스레드에서 불러도 되며, 내부에서 순서대로 처리한다.

## 주요 옵션 (`Options`)

| 옵션 | 기본값 | 의미 |
|---|---|---|
| `dim` | (필수) | 벡터 차원, 1–65536 |
| `metric` | `kL2` | `kL2`(제곱 유클리드) 또는 `kCosine`(삽입·검색 시 정규화, 거리 = 1 − cos) |
| `payload` | `kAuto` | `kVectors` / `kCodes` / `kAuto`(`dim > code_min_dim`이면 코드, 데이터 양과 무관) |
| `code_min_dim` | 32 | 이 차원 이하만 벡터를 그대로 쓴다. 코드는 64비트 단위로 패딩되므로 아주 낮은 차원에서는 이득이 없다 |
| `flat_threshold` | 4096 | 레코드가 이만큼 쌓이면 flat에서 IVF로 전환(0이면 전환하지 않음) |
| `partition_limit` | 2048 | 파티션이 이보다 커지면 분할 |
| `nprobe` | 32 | 검색할 파티션 수 (검색마다 `SearchParams::nprobe`로 바꿀 수 있음) |
| `scan_below`, `scan_share_percent` | 2000, 8 | 레코드가 이 수 이하이거나, k가 전체의 이 비율(%) 이상이면 전수 검색 |
| `code_eps`, `rerank_factor`, `rerank_per_probe` | 1.4, 3, 8 | 코드 검색에서 정확한 거리로 다시 보는 후보: 오차 범위로 거른 뒤 최대 `rerank_factor × k + rerank_per_probe × nprobe`개 |
| `maintenance` | `kBackground` | 유지보수 작업을 백그라운드 스레드에서 할지(`kBackground`), 호출 안에서 바로 할지(`kInline`, 테스트용) |
| `max_records`, `max_memory_bytes` | 0 (제한 없음) | 한도에 닿으면 새 레코드 삽입은 `kCapacityExceeded`로 거부한다. 삭제·검색은 계속 된다 |
| `isa` | `kAuto` | SIMD 경로 강제 지정. 지원하지 않는 값을 주면 지원하는 것 중 가장 좋은 것으로 바뀐다 |

환경 변수: `REFLEXDB_ISA=scalar|avx2|avx512|neon`은 자동 선택의 상한을 정한다(fallback 경로 시험용).
`REFLEXDB_DEBUG=1`이면 유지보수가 쓰기 락을 20 ms 넘게 잡을 때 stderr에 출력한다.

## C API / Python

```c
#include "reflexdb/reflexdb_c.h"
rdb_options o; rdb_default_options(&o); o.dim = 3;
rdb_index *ix; rdb_create(&o, &ix);
rdb_insert(ix, 1, vec, "value", 5, 0);
uint64_t ids[10]; float d[10]; uint32_t n;
rdb_search(ix, q, 10, /*nprobe*/0, /*exact*/0, ids, d, NULL, &n);
rdb_destroy(ix);
```

```python
import sys; sys.path.insert(0, "python")   # libreflexdb_c.so 위치: 기본 build/, 또는 REFLEXDB_LIB
import reflexdb, numpy as np
ix = reflexdb.Index(dim=3, metric="l2", inline=True)
ix.insert(1, np.array([0.1, 0.2, 0.3], np.float32), b"setting=...")
ids, dists = ix.search(np.array([0.1, 0.2, 0.3], np.float32), k=5)
ix.value(int(ids[0]))     # -> b"setting=..."
```

## 벤치마크

```sh
./bench_stream --base sift1M_base.u8bin --query sift1M_query.u8bin --n 1000000 \
  --checkpoints 1000,4000,5000,100000,1000000 --nprobe 8,16,32,64 --threads 8 --mixed 200000
```

빈 인덱스에서 시작해 순서대로 삽입한다. 각 checkpoint에서 brute force 대비 recall@k, 지연 p50/p95/p99, QPS, 메모리를 측정한다.
`--mixed N`을 주면 이어서 검색·삽입·삭제를 섞어 N번 실행한다. 입력 형식은 `.fbin`/`.u8bin`(uint32 n, uint32 d, 행 데이터)이다.

## 디렉터리

| 경로 | 내용 |
|---|---|
| `include/reflexdb/` | 공개 헤더 (C++, C) |
| `src/` | 구현: `index.cpp`(인덱스·유지보수), `store.*`(레코드 저장소), `layout.h`(파티션·레이아웃), `rabitq.*`(코드), `simd*.cpp`(커널) |
| `tests/` | 정확성 테스트, `tsan.supp` |
| `bench/` | 스트리밍 벤치마크 |
| `python/` | ctypes 바인딩 |

## Acknowledgements

이 라이브러리는 아래 연구의 알고리즘과 기법을 참고해 새로 구현했다. 외부 코드를 포함하지 않는다.

- **RaBitQ** — 1-bit 양자화, 거리 추정식과 오차 범위(`src/rabitq.*`, 코드 검색의 오차 범위 기반 재정렬).
  J. Gao, C. Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search.* SIGMOD 2024.
- **RaBitQ Library** — FWHT와 Kac 혼합 단계로 만드는 빠른 랜덤 회전의 설계(`Rotator`). 코드는 독립적으로 구현했다.
  https://github.com/VectorDB-NTU/RaBitQ-Library (Apache-2.0)
