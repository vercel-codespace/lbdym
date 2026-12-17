---
sidebar_position: 1
---

# 평가 지표

추천 알고리즘을 제대로 평가하려면 단일 정확도 점수만 보아서는 안 됩니다. 오프라인 지표는 빠른 모델 반복 개발을 안내하고, 온라인 A/B 테스트는 실제 사용자에게 미치는 영향을 검증합니다.

## 오프라인 리트리벌 및 Top-K 랭킹 지표

시스템이 사용자 `u`에게 순서가 있는 Top-K 추천 리스트 `L_K`를 출력하고, `G_u`가 사용자 `u`의 검증용 실제 관련 아이템 집합이라고 가정합니다.

### Precision@K 및 Recall@K

- **Precision@K**: 추천된 Top-K 아이템 중 실제로 관련 있는 아이템의 비율.
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K**: 전체 관련 아이템 중 Top-K 리스트에 포함된 비율.
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K(보통 K = 50, 100 또는 500)는 **리트리벌(Retrieval)** 단계의 핵심 오프라인 지표입니다.*

### NDCG@K (Normalized Discounted Cumulative Gain)

Precision과 Recall은 관련 아이템이 Top-K 리스트의 **어느 위치**에 나타나는지 무시합니다. **NDCG@K**는 로그 기반 위치 할인(logarithmic position discounting)을 통해 관련성이 높은 아이템을 상단에 배치할수록 더 높은 점수를 부여합니다.

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

여기서 `IDCG@K`는 이상적인 정렬 상태에서 얻을 수 있는 최대 DCG@K 값입니다.

### MRR (Mean Reciprocal Rank)

정렬된 리스트에서 **첫 번째** 관련 아이템이 얼마나 일찍 나타나는지 측정합니다.

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

정확히 원하는 하나의 결과를 빠르게 찾는 것이 중요한 검색형 추천에 특히 유용합니다.

## 오프라인 CTR / 보정(Calibration) 지표

확률(예: CTR 또는 CVR)을 예측하는 정밀 랭킹 모델에는 다음 지표를 사용합니다.

- **AUC (ROC-AUC)**: 무작위로 뽑은 긍정 샘플이 무작위로 뽑은 부정 샘플보다 높은 점수를 받을 확률입니다. 전체 요청에 걸친 전역 랭킹 품질을 측정합니다.
- **GAUC (Group AUC)**: **사용자별**로 AUC를 계산한 뒤 노출 수나 클릭 수로 가중 평균합니다. 실제 랭킹은 한 사용자의 피드 *내부*에서 이루어지므로, **GAUC는 전역 AUC보다 온라인 CTR과 훨씬 높은 상관관계를 보입니다**.
- **LogLoss (Binary Cross-Entropy)**: 확률 보정(calibration) 수준을 측정합니다. 광고에서 예측 CTR에 입찰가를 곱하거나(`eCPM = pCTR · bid`) 여러 태스크의 예측값을 결합할 때 매우 중요합니다.

## 정확도 외 지표 (Beyond-Accuracy Metrics)

관련성만 단독으로 최적화하면 추천 결과가 반복적인 인기 아이템으로 쏠리기 쉽습니다. 정확도 지표와 함께 다음 가드레일 지표를 모니터링해야 합니다.

- **카탈로그 커버리지 (Catalog Coverage)**: 전체 카탈로그의 고유 아이템 중 최소 한 명 이상의 사용자에게 추천된 아이템의 비율.
- **리스트 내 다양성 (Intra-List Diversity, ILD)**: 동일한 추천 리스트 내 아이템 쌍들의 평균 비유사도(dissimilarity).
- **참신성 / 롱테일 노출 (Novelty / Long-Tail Exposure)**: 인기작이 아닌 롱테일 아이템이나 신규 아이템이 얼마나 자주 노출되는지 측정.

## 온라인 A/B 테스트

오프라인 지표는 **노출 편향(exposure bias)**의 한계를 갖습니다(이전 프로덕션 모델이 보여주기로 선택한 아이템에 대한 피드백만 관측할 수 있기 때문). 따라서 모든 주요 변경 사항은 무작위 온라인 A/B 테스트로 검증해야 합니다.

- **단기 참여 지표**: CTR, 전환율(CVR), 평균 체류 시간(Average Dwell Time), 완주율(Completion Rate).
- **장기 건강 지표**: 일간/주간 활성 사용자(DAU/WAU), 사용자 리텐션(Retention), 사용자당 매출(ARPU), 구독 취소/숨기기 비율.
- **시스템 가드레일**: P99 지연 시간, 오류율, 1,000요청당 컴퓨팅 비용(QPS 예산).

## 참고 문헌

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
