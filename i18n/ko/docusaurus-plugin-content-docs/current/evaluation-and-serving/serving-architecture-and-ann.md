---
sidebar_position: 4
---

# 온라인 서빙 아키텍처 및 벡터 검색 (ANN)

아무리 뛰어난 오프라인 모델이라도 프로덕션에서 타임아웃이 발생하면 가치는 0입니다. 프로덕션 추천 시스템은 무거운 연산을 사전에 처리하고 사용자 대면 요청을 `100 ms` 이내로 유지하기 위해 작업을 **3단계 속도 계층(Three Speed Tiers)** — 오프라인(Offline), 준실시간(Nearline), 온라인(Online) — 으로 분리합니다.

## 3계층 서빙 아키텍처

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 오프라인 계층 (시간/일간 단위: Spark, Hive, PyTorch / TensorFlow)          │
│  - 과거 로그 기반 리트리벌 및 랭킹 모델 학습                               │
│  - 아이템 임베딩 추출 -> ANN 인덱스 구축                                  │
│  - ItemCF 테이블 및 7일/30일 통계 피처 계산                               │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ 모델 가중치 및 인덱스                      │ 배치 피처
                ▼                                         ▼
┌───────────────────────────────┐         ┌───────────────────────────────┐
│ 준실시간 계층 (초 단위:         │         │ 온라인 피처 및 인덱스 계층       │
│ Kafka + Flink / 스트림 작업)   │────────▶│  - 피처 스토어 (Redis/KV)      │
│  - 최근 N개 사용자 클릭 갱신    │         │  - ANN 인덱스 (FAISS/Milvus)   │
│  - 기노출 아이템 필터 갱신      │         │  - 아이템 메타데이터 및 재고     │
│  - 신규 게시 아이템 인덱싱      │         └───────────────┬───────────────┘
└───────────────▲───────────────┘                         │ 초저지연 조회
                │ 노출 및 행동 이벤트                        ▼
┌───────────────┴─────────────────────────────────────────────────────────┐
│ 온라인 서빙 계층 (< 100 ms: Go / C++ / Rust + ONNX / Triton)              │
│  요청 -> 피처 조회 -> 병렬 리콜 -> 랭킹 -> 리랭킹                           │
└─────────────────────────────────────────────────────────────────────────┘
```

### 왜 3계층으로 나눌까요?

- **오프라인(Offline)**은 막대한 데이터 규모(수십억 행, GPU 모델 학습, 전체 카탈로그 임베딩 생성)를 담당합니다.
- **준실시간(Nearline)**은 최신성(freshness)의 간극을 메웁니다(클릭 후 1–5초 이내에 사용자 의도를 반영하고, 수 분 내에 신규 아이템을 인덱싱).
- **온라인(Online)**은 초고속 조회, 배치 모델 추론, 결정론적 비즈니스 규칙 적용에만 집중합니다.

## 근사 최근접 이웃 (ANN) 벡터 검색

[투타워 리트리벌](../deep-learning/two-tower-retrieval)에서는 요청 시점에 사용자 타워가 `d`차원 벡터 `v_u`(예: `d = 64` 또는 `128`)를 생성하고, 미리 계산된 수백만 개의 아이템 벡터 `{v_i}`를 검색합니다.

전수 정확 검색(Brute-force exact search)은 `O(N · d)`로 증가하므로 아이템이 수백만 개에 달하면 너무 느립니다. **ANN 인덱스**는 정확한 리콜을 아주 미세하게 양보하는 대신(예: 전수 검색 Top-K의 95%–99% 수준) 지연 시간을 `10배–1000배` 단축합니다.

### ANN 인덱스 선택 가이드

| 인덱스 유형 | 동작 원리 | 강점 | 약점 | 적합한 경우 |
| --- | --- | --- | --- | --- |
| **Flat (Exact)** | 전수 내적 / L2 거리 계산 | 100% 리콜, 인덱스 구축 비용 없음 | 약 10만 개 초과 시 느려짐 | 소규모 카탈로그 (`< 100k` 아이템) 또는 정답 기준(ground-truth) 평가 |
| **IVF-Flat** | K-means 파티션(`nlist`) 분할 후 가까운 `nprobe`개 클러스터 검색 | 낮은 메모리 오버헤드, 속도–리콜 트레이드오프 조정이 쉬움 | 학습 단계 필요; 초고리콜 구간에서 HNSW보다 느림 | 중대규모 카탈로그 (`100k–10M`) |
| **IVF-PQ** | IVF + 곱 양자화(Product Quantization, 벡터를 짧은 코드로 압축) | RAM 사용량 `4배–16배` 절감 | 원본 벡터 재채점 없이는 리콜이 낮아짐 | RAM 예산이 빠듯한 초대규모 카탈로그 (`10M–1B`) |
| **HNSW** | 다층 탐색 가능 근접 그래프(Multi-layer navigable proximity graph) | 매우 빠른 쿼리(`1–5 ms`)와 높은 리콜(`> 98%`) | 높은 RAM 사용량; 삭제/갱신 비용이 큼 | 대부분의 프로덕션 리트리벌 워크로드 (`100k–50M`) |
| **ScaNN** | 내적 연산에 최적화된 비등방성(anisotropic) 양자화 | 최대 내적 검색(MIPS)에서 최고 수준의 속도/리콜 | 전문적인 튜닝 필요 | 대규모 내적 기반 리트리벌 |

### 최소 FAISS HNSW 예제 (Python)

```python
import faiss
import numpy as np

dim = 64
num_items = 100_000

# 아이템 타워에서 미리 계산하고 L2 정규화한 아이템 임베딩
rng = np.random.default_rng(42)
item_vecs = rng.standard_normal((num_items, dim)).astype("float32")
faiss.normalize_L2(item_vecs)

# 내적 기반 HNSW 인덱스 구축 (L2 정규화 후 내적 = 코사인 유사도)
index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
index.hnsw.efConstruction = 128
index.add(item_vecs)

# 온라인 쿼리: 단일 사용자 임베딩에 대해 상위 200개 아이템 검색
index.hnsw.efSearch = 64
user_vec = rng.standard_normal((1, dim)).astype("float32")
faiss.normalize_L2(user_vec)

scores, item_ids = index.search(user_vec, 200)
print("Top-5 retrieved item IDs:", item_ids[0][:5])
```

### 실무 ANN 운영 팁

- **메타데이터 필터링**: 사용자가 `country`, `language`, `in_stock = true` 같은 조건으로 필터링하는 경우, 결과가 비지 않도록 넉넉히 조회한 뒤 후처리 필터링(예: Top-500 선조회)하거나 필터링 벡터 검색(Milvus, Qdrant, Vespa)을 사용하세요.
- **무중단 인덱스 교체 (Hot-Swap)**: 새 ANN 인덱스는 오프라인이나 섀도 샤드에서 구축하고, 골든 쿼리 세트로 리콜을 검증한 뒤 라이브 트래픽을 차단하지 않고 포인터를 원자적(atomic)으로 교체하세요.

## 지연 시간 예산 설계 및 우아한 성능 저하 (Graceful Degradation)

프로덕션 장애가 발생한 뒤에 타임아웃을 고민해서는 안 됩니다. 명시적인 **단계별 지연 시간 예산**과 타임아웃 폴백을 미리 할당하세요.

| 단계 | 목표 P50 | 타임아웃 예산 | 타임아웃 시 폴백 전략 |
| --- | --- | --- | --- |
| 피처 스토어 조회 | `5 ms` | `15 ms` | 기본/캐시된 사용자 프로필 및 인기 사전값 사용 |
| 다중 채널 리트리벌 | `15 ms` | `30 ms` | 제한 시간 내 응답한 리콜 채널 결과만으로 진행 |
| 정밀 랭킹 추론 | `25 ms` | `45 ms` | 1차 랭커 점수 또는 경량 GBDT 모델로 폴백 |
| 리랭킹 및 필터링 | `8 ms` | `15 ms` | 최소 중복 제거만 적용 후 상위 점수 아이템 반환 |
| **전체 엔드투엔드** | **`~55 ms`** | **`100 ms`** | **캐시된 트렌딩/에디터 피드 반환 (절대 HTTP 500 반환 금지)** |

### 효과가 큰 지연 시간 최적화 기법

1. **후보 배치 채점 (Batch Candidate Scoring)**: 요청당 `100`개의 후보에 대해 개별 RPC를 100번 호출하지 말고, 단일 배치 행렬 호출로 ONNX Runtime / TensorRT / Triton에 전달하세요.
2. **사용자 측 연산 공유 (User-Side Computation Sharing)**: 사용자 타워 피처나 사용자 이력 임베딩은 **요청당 한 번만** 계산한 뒤, `M`번 중복 계산하는 대신 모든 `M`개 후보 아이템에 브로드캐스트하세요.
3. **인기 아이템 피처 로컬 캐싱**: 상위 5% 핫 아이템(전체 트래픽의 60%–80%를 차지하는 경우가 많음)을 프로세스 내 LRU 캐시에 유지하면 Redis QPS를 크게 줄일 수 있습니다.
4. **서킷 브레이커 및 부하 차단 (Circuit Breakers & Shedding)**: 트래픽이 급증할 때 정밀 랭킹 후보 수를 동적으로 축소(예: `200`개 → `60`개)하여 P99 지연 시간을 안정적으로 보호하세요.

## 참고 문헌

- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
- Guo, R., et al. (2020). [Accelerating Large-Scale Inference with Anisotropic Vector Quantization (ScaNN)](https://arxiv.org/abs/1908.10396). *ICML 2020*.
- Huyen, C. (2022). *Designing Machine Learning Systems*. O'Reilly Media.
