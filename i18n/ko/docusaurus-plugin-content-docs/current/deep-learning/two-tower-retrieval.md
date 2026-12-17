---
sidebar_position: 1
---

# 투타워 리트리벌

**투타워(Two-Tower / Dual Encoder)** 아키텍처는 대규모 **리트리벌(후보군 생성)** 단계에서 표준으로 사용되는 딥러닝 모델입니다. 두 개의 독립된 신경망을 통해 풍부한 사용자, 컨텍스트, 아이템 피처를 인코딩함으로써 행렬 분해를 일반화합니다.

## 아키텍처

```text
사용자 및 컨텍스트 피처                  아이템 피처
(사용자 ID, 이력, 기기, 시간)            (아이템 ID, 카테고리, 텍스트, 크리에이터)
            │                                       │
            ▼                                       ▼
   ┌─────────────────┐                     ┌─────────────────┐
   │   User Tower    │                     │   Item Tower    │
   │ (Embeddings+MLP)│                     │ (Embeddings+MLP)│
   └─────────────────┘                     └─────────────────┘
            │                                       │
            ▼                                       ▼
    사용자 벡터 u ∈ R^d                     아이템 벡터 v ∈ R^d
            └───────────────► dot(u, v) ◄───────────┘
                           (또는 cosine / τ)
```

두 타워는 오직 마지막 내적(dot product) 또는 코사인 유사도 계산에서만 상호작용하기 때문에, 오프라인 인덱싱과 온라인 서빙을 완전히 분리할 수 있습니다.

1. **오프라인**: 전체 카탈로그에 대한 아이템 임베딩 `v_i`를 계산하고 이를 **근사 최근접 이웃(ANN)** 벡터 저장소(예: FAISS, ScaNN, HNSW, Milvus)에 인덱싱합니다.
2. **온라인**: 요청이 들어오면 **User Tower만** 한 번 실행해 `u`를 생성한 뒤, ANN 인덱스에서 가장 가까운 Top-K 아이템 벡터를 밀리초 단위로 조회합니다.

## Sampled Softmax와 인배치 네거티브 학습

매 학습 스텝마다 수백만 개 아이템 전체에 대해 Softmax를 계산하는 것은 연산 비용이 지나치게 큽니다. 따라서 투타워 모델은 일반적으로 **인배치 네거티브 샘플링(In-Batch Negative Sampling)**을 사용합니다.

- `B`개의 긍정 쌍 `(u_1, v_1), ..., (u_B, v_B)`으로 구성된 미니배치에서, 같은 배치 내의 다른 아이템 `v_j` (`j ≠ i`)가 모두 사용자 `u_i`의 부정 샘플 역할을 합니다.
- `B × B` 유사도 행렬 `S[i, j] = cos(u_i, v_j) / τ`를 계산합니다. 여기서 `τ`는 온도(temperature) 하이퍼파라미터입니다(예: `0.05`–`0.2`).
- 대각 원소 `(i, i)`의 확률이 최대화되도록 교차 엔트로피 손실(cross-entropy loss)을 적용합니다.

### 샘플링 편향을 위한 LogQ 보정

인배치 네거티브는 자연스럽게 아이템 인기도에 비례하여 샘플링됩니다(인기 아이템일수록 더 많은 배치에 등장). 보정이 없으면 인기 아이템이 부정 샘플로 과도하게 패널티를 받게 됩니다. **LogQ 보정(LogQ Correction)**은 학습 중 로짓(logit)을 다음과 같이 조정합니다.

```text
logit_corrected(u, i) = sim(u, i) / τ - log(P(i))
```

여기서 `P(i)`는 학습 데이터 스트림에서 아이템 `i`가 샘플링될 추정 확률입니다. 서빙 시점에는 `- log(P(i))` 항을 제거합니다(또는 인기도 억제가 필요한 경우 가중치를 튜닝해 사용합니다).

## 주요 엔지니어링 트레이드오프

- **초기 피처 교차 불가**: 마지막 내적 이전에는 사용자 피처와 아이템 피처가 교차할 수 없으므로, 투타워 모델은 "사용자가 5분 전에 바로 이 브랜드를 클릭했다" 같은 세밀한 상호작용을 포착하기 어렵습니다. 이러한 역할은 **정밀 랭킹(Fine Ranking)** 단계에 맡깁니다.
- **하드 네거티브 (Hard Negatives)**: 단순 무작위/인배치 네거티브는 너무 쉽게 구분되는 경우가 많습니다. **하드 네거티브**(예: 사용자에게 노출되었지만 클릭되지 않은 아이템, 또는 어느 정도 유사한 아이템)를 혼합하면 결정 경계가 더 날카로워집니다. 다만 거짓 부정(false negative)을 과도하게 섞으면 리콜이 하락할 수 있습니다.
- **ANN 인덱스 선택**:
  - **IVF-PQ**: 수억 개 규모의 벡터에서 메모리 효율성이 뛰어납니다.
  - **HNSW**: 메모리 예산이 충분할 때 매우 높은 리콜과 낮은 지연 시간을 제공합니다.

## 참고 문헌

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Yi, X., Yang, J., Hong, L., et al. (2019). [Sampling-Bias-Corrected Neural Modeling for Large Corpus Item Recommendations](https://doi.org/10.1145/3298689.3346996). *ACM RecSys 2019*.
- Malkov, Y. A., & Yashunin, D. A. (2018). [Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs (HNSW)](https://arxiv.org/abs/1603.09320). *IEEE TPAMI*.
- Johnson, J., Douze, M., & Jégou, H. (2019). [Billion-Scale Similarity Search with GPUs (FAISS)](https://arxiv.org/abs/1702.08734). *IEEE Transactions on Big Data*.
