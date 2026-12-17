---
sidebar_position: 3
---

# 시퀀셜 추천

사용자의 관심사는 **동적이고 다면적**입니다. 아침에 헤드폰을 둘러보던 사용자가 저녁에는 러닝화를 찾을 수 있습니다. **시퀀셜 추천(Sequential Recommendation)** 모델은 사용자의 최근 상호작용 이력을 순서 없는 아이템 집합이 아닌 시간 순서가 있는 시퀀스 `[i_1, i_2, ..., i_T]`로 다룹니다.

## 타깃 어텐션: DIN (Deep Interest Network)

표준 풀링(pooling) 레이어는 과거 상호작용 아이템 임베딩을 모두 평균 내어 고정 길이의 단일 사용자 벡터로 압축합니다. 이 방식은 다양한 관심사를 희석시킵니다. 예를 들어 사용자가 최근 노트북, 기타, 커피 원두를 둘러보았다면, 후보 아이템인 커피 그라인더를 평가할 때 세 가지를 모두 평균 내면 핵심 신호가 흐려집니다.

**DIN**은 후보 아이템 `v_target`을 조건으로 한 **국소 활성화(local activation, 타깃 어텐션)**를 적용하여 이 문제를 해결합니다.

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- 사용자 이력 중 `v_target`과 관련이 높은 아이템은 높은 어텐션 가중치 `a(e_j, v_target)`를 받습니다.
- 관련 없는 과거 아이템의 가중치는 0에 가까워집니다.
- 주목할 점은 DIN이 어텐션 가중치의 합이 1이 되도록 강제하지 않는다(Softmax 정규화 미사용)는 것입니다. 이를 통해 관심의 강도(커피 관련 아이템을 10번 클릭한 사용자가 1번 클릭한 사용자보다 더 강한 활성화 값을 가짐)를 그대로 보존합니다.

**DIEN (Deep Interest Evolution Network)**은 DIN에 어텐션 업데이트 게이트가 적용된 GRU 시퀀스 레이어(AUGRU)를 추가하여, 시간에 따라 관심사가 단계적으로 어떻게 진화하는지까지 모델링합니다.

## 셀프 어텐션: SASRec & BERT4Rec

NLP의 Transformer에서 영감을 받은 셀프 어텐션 아키텍처는 사용자 상호작용 시퀀스 전반의 장기 의존성(long-range dependency)을 포착합니다.

- **SASRec (Self-Attentive Sequential Recommendation)**: 인과적(causal, 왼쪽에서 오른쪽) Transformer 블록을 사용하여 `[i_1, ..., i_t]`로부터 다음 아이템 `i_{t+1}`을 예측합니다. 학습이 빠르며 리트리벌과 시퀀셜 피처 추출 모두에 효과적입니다.
- **BERT4Rec**: 마스크된 아이템 예측(Cloze 목적 함수)과 양방향 셀프 어텐션을 사용하여, 학습 중 마스크된 위치의 이전과 이후 컨텍스트를 모두 활용합니다.

## 초장기 시퀀스 모델링 (SIM / TWIN)

상호작용 빈도가 매우 높은 피드(숏폼 동영상, 이커머스)에서는 사용자가 수천 건 이상의 이력을 쌓게 되며, 온라인 지연 시간 제약 안에서 전체 이력에 풀 어텐션을 수행하는 것은 불가능합니다. **SIM (Search-based Interest Model)**은 이를 2단계로 해결합니다.

1. **GSU (General Search Unit)**: 사용자의 장기 이력(예: 최근 10,000건 이벤트)에서 후보 아이템과 관련된 상위 ~50–100개 아이템을 카테고리 매칭이나 임베딩 유사도로 빠르게 필터링합니다.
2. **ESU (Exact Search Unit)**: 필터링된 과거 아이템들에 대해서만 DIN과 같은 정밀 타깃 어텐션을 수행합니다.

## 시퀀스 모델 실전 팁

- **위치 및 경과 시간 인코딩**: 상대적 위치뿐만 아니라 경과 시간(`log(t_now - t_j)`)도 함께 입력하여 모델이 2분 전 행동과 2주 전 행동을 구분할 수 있게 합니다.
- **행동 유형 임베딩**: 동일한 시퀀스 안에서 클릭, 구매, 건너뛰기, 부정 피드백을 명확히 구분해 인코딩합니다.
- **피처 누수 방지**: 학습 시퀀스는 반드시 타깃 이벤트 타임스탬프 **이전**에 발생한 상호작용만으로 구성해야 합니다.

## 참고 문헌

- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
- Zhou, G., Mou, N., Fan, Y., et al. (2019). [Deep Interest Evolution Network for Click-Through Rate Prediction (DIEN)](https://arxiv.org/abs/1809.03672). *AAAI 2019*.
- Kang, W.-C., & McAuley, J. (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781). *IEEE ICDM 2018*.
- Sun, F., Liu, J., Wu, J., et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690). *CIKM 2019*.
- Pi, Q., Zhou, G., Zhang, Y., et al. (2020). [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM)](https://arxiv.org/abs/2006.05639). *CIKM 2020*.
