---
sidebar_position: 3
---

# 행렬 분해

[클릭 기록 표](./collaborative-filtering)에서 Alice의 GPS 시계 칸이 비어 있습니다. 이 시계에 어떻게 점수를 매길 수 있을까요? **행렬 분해**(MF)는 클릭 패턴을 학습해 작은 표 두 개를 만듭니다. 한 표에는 사용자마다 짧은 숫자 목록인 **벡터**를 하나씩 저장합니다. 다른 표에는 상품마다 같은 길이의 벡터를 저장합니다. 이렇게 학습한 벡터를 **임베딩**이라고 합니다.

## 두 벡터로 점수 하나 구하기

Alice의 벡터가 `[2, 1]`이라고 해 봅시다. 상품 벡터와 같은 자리에 있는 숫자끼리 곱한 뒤 결과를 더합니다. 이 계산을 **내적**이라고 합니다.

| 상품 | 예시 벡터 | Alice의 추천 점수 |
| --- | --- | --- |
| 에너지 젤 | `[3, 0]` | `2 × 3 + 1 × 0 = 6` |
| GPS 시계 | `[0, 3]` | `2 × 0 + 1 × 3 = 3` |

Alice에게는 젤이 1위입니다. 벡터가 `[1, 2]`인 사용자에게는 점수가 뒤바뀌어 시계가 1위가 됩니다. 순위가 정해지는 원리를 보여 주기 위해 만든 예시입니다. 6점이라는 숫자 자체에 정해진 의미는 없습니다.

## 숫자는 어떻게 정할까요?

**학습** 과정에서 모델은 과거 행동을 더 잘 반영하도록 벡터를 반복해서 조정합니다. 한 가지 방법은 사용자가 클릭한 상품이 클릭하지 않은 상품보다 높은 순위에 오르도록 학습하는 것입니다. Carol이 시계를 클릭하면 학습을 통해 시계 벡터가 바뀔 수 있습니다. 모든 사용자에게 같은 시계 벡터를 쓰므로 Alice의 추천 점수도 달라질 수 있습니다.

벡터의 각 자리는 **잠재 요인**을 나타냅니다. 데이터에서 학습한 패턴이라서 ‘달리기’처럼 간단한 이름을 붙이기 어려울 때도 있습니다. 아래 수식에서 `k`는 벡터 하나에 들어 있는 요인 수입니다. 위 예시에서는 `k = 2`입니다.

## 수식과 학습 방법 (선택)

`|U| × |I|` 크기의 희소 상호작용 행렬 `R`이 주어졌을 때, 행렬 분해는 각 원소를 사용자 잠재 벡터 `p_u`와 아이템 잠재 벡터 `q_i`의 내적으로 근사하며, 보통 전역 및 개체별 편향(bias) 항을 함께 추가합니다.

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ`: 전체 평균 평점 또는 상호작용 기준선.
- `b_u`: 사용자 편향 (항상 점수를 높게 주거나 클릭을 많이 하는 사용자 성향 포착).
- `b_i`: 아이템 편향 (보편적으로 인기가 높거나 품질이 뛰어난 아이템 특성 포착).
- `p_u, q_i ∈ R^k`: 학습된 사용자 잠재 선호 벡터와 아이템 잠재 속성 벡터.

## 학습 목적 함수

### 1. 명시적 피드백 (FunkSVD / Biased MF)

명시적 평점 데이터에서는 관측된 항목 `(u, i) ∈ Ω`에 대해 정규화된 제곱 오차를 최소화합니다.

```text
L = Σ_{(u, i) ∈ Ω} [(r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)]
```

이 목적 함수는 **확률적 경사 하강법**(SGD) 또는 **교대 최소제곱법**(ALS)으로 최적화합니다.

### 2. 암시적 피드백 (Weighted ALS)

클릭, 재생, 조회 같은 암시적 신호에 대해 Hu, Koren & Volinsky는 모든 사용자–아이템 쌍에 걸친 신뢰도 가중(confidence-weighted) 목적 함수를 제안했습니다.

- 이진 선호도: 사용자 `u`가 아이템 `i`와 상호작용했으면 `pref(u, i) = 1`, 아니면 `0`.
- 신뢰도 가중치: `c(u, i) = 1 + α · count(u, i)` (반복적이고 강한 상호작용일수록 더 높은 신뢰도 부여).

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

`Q`를 고정하면 각 `p_u`를 구하는 문제가 닫힌 해(closed-form)를 갖는 릿지 회귀(ridge regression) 문제가 되며(반대도 동일), 따라서 **ALS**는 대규모 데이터셋에서 깔끔하게 병렬화할 수 있습니다.

### 3. 쌍별 랭킹 (BPR-MF)

점별(pointwise) 손실은 Top-K 순서 자체가 아니라 평점 예측 정확도를 최적화합니다. **BPR**(Bayesian Personalized Ranking)은 관측된 긍정 아이템 `i+`와 미관측 부정 아이템 `i-`로 이루어진 삼중항 `(u, i+, i-)`을 샘플링하여 상대적 순서를 직접 최적화합니다.

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

여기서 `σ(x) = 1 / (1 + exp(-x))`는 시그모이드 함수입니다.

## 최소 SGD 업데이트 예시 (Python)

```python
import numpy as np


def sgd_step(
    u: int,
    i: int,
    rating: float,
    mu: float,
    bu: np.ndarray,
    bi: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float = 0.01,
    reg: float = 0.02,
) -> float:
    pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
    err = rating - pred

    bu[u] += lr * (err - reg * bu[u])
    bi[i] += lr * (err - reg * bi[i])

    p_old = P[u].copy()
    P[u] += lr * (err * Q[i] - reg * P[u])
    Q[i] += lr * (err * p_old - reg * Q[i])
    return err * err
```

## 실무 고려 사항

- **장점**: 이웃 기반 CF보다 데이터 희소성을 훨씬 잘 처리하며, 빠른 최근접 이웃 리트리벌에 바로 활용할 수 있는 컴팩트한 임베딩을 생성합니다.
- **단점**: 순수 MF는 풍부한 부가 피처(컨텍스트, 시간대, 사용자 인구통계, 아이템 텍스트)를 자연스럽게 결합하기 어렵습니다. **Factorization Machines**(FM)와 **투타워(Two-Tower) 신경망 모델**은 임의의 부가 피처를 지원하도록 MF를 확장한 모델입니다.

## 참고 문헌

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
