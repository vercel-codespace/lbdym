---
sidebar_position: 2
---

# CTR 및 피처 교차 랭킹

리트리벌 단계에서 수백만 개의 아이템을 수백 개 후보로 좁히고 나면, **정밀 랭킹(Fine Ranking)** 단계에서는 풍부한 사용자, 아이템, 컨텍스트 피처를 활용하여 클릭률(**CTR**), 전환율(**CVR**), 예상 시청 시간 등 정밀한 참여 확률을 예측합니다.

## 피처 교차가 중요한 이유

테이블 형태의 추천 데이터에서는 대부분의 피처가 카디널리티가 높은 희소 범주형 변수(`user_id`, `item_id`, `category`, `city`, `hour_of_day`)입니다. 개별 피처만으로는 예측력이 약하며, `device=mobile AND hour=22 AND category=short_video`처럼 여러 피처의 **조합(교차, Cross)**이 핵심 신호를 담고 있습니다.

## 랭킹 모델의 진화

### 1. 로지스틱 회귀(LR)와 수동 피처 교차

희소 원-핫(one-hot) 피처 위의 선형 모델은 빠르고 해석 가능성이 높지만, 쌍별 교차 피처를 만들기 위해 번거로운 수동 피처 엔지니어링이 필요하며 학습 데이터에 없던 피처 조합으로는 일반화하지 못합니다.

### 2. Factorization Machines (FM)

FM은 각 피처 `i`에 밀집 임베딩 벡터 `v_i ∈ R^k`를 할당하여 모든 2차 피처 상호작용을 자동으로 모델링합니다.

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

학습 데이터에서 두 피처가 한 번도 동시에 등장하지 않았더라도 학습된 임베딩을 통해 상호작용을 추정할 수 있습니다. 또한 쌍별 합 연산을 수식 변형하여 `O(k · n^2)` 대신 **O(k · n)** 시간 복잡도로 계산할 수 있습니다.

### 3. Wide & Deep

Google Play에서 소개된 **Wide & Deep**은 두 가지 컴포넌트를 함께 학습합니다.

- **Wide (암기, Memorization)**: 원본 피처와 수동 교차 피처 위의 선형 모델로, 특정 동시 발생 규칙을 정밀하게 기억합니다.
- **Deep (일반화, Generalization)**: 임베딩 레이어 + MLP로, 본 적 없는 피처 조합으로 일반화합니다.

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM**은 수동으로 설계해야 했던 Wide 컴포넌트를 **FM 레이어**로 대체하고, Deep MLP와 **완전히 동일한 피처 임베딩을 공유**합니다. 이를 통해 수동 피처 교차 작업을 제거하면서도 저차(2차) 상호작용과 고차 비선형 상호작용을 엔드투엔드로 함께 포착합니다.

### 5. Deep & Cross Network (DCN / DCN-v2)

일반적인 MLP는 곱셈 형태의 피처 교차(`x_1 · x_2 · x_3`)를 학습하는 데 의외로 비효율적입니다. **DCN**은 Deep MLP와 나란히 명시적인 **Cross Layer**를 도입합니다.

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

각 레이어를 지날 때마다 피처 상호작용의 다항식 차수가 1씩 증가하므로, 적은 파라미터 오버헤드로 유한 차수의 명시적 교차 피처를 효율적으로 학습합니다.

## 모델 비교

| 모델 | 암기 / 저차 상호작용 | 고차 상호작용 | 수동 피처 교차 필요 여부 |
| --- | --- | --- | --- |
| **LR** | 선형 + 수동 교차 | 없음 | 필요 |
| **FM** | 자동 2차 상호작용 | 없음 | 불필요 |
| **Wide & Deep** | Wide 선형 + 수동 교차 | 암묵적 (MLP) | 필요 (Wide 측) |
| **DeepFM** | 자동 2차 상호작용 (FM) | 암묵적 (MLP) | 불필요 |
| **DCN-v2** | 명시적 유한 차수 교차 | 암묵적 (MLP) + 명시적 | 불필요 |

## 멀티태스크 학습 (MMoE & PLE)

실제 플랫폼이 CTR 하나만 단독으로 최적화하는 경우는 드뭅니다(낚시성 콘텐츠는 클릭은 높지만 사용자 만족도가 낮습니다). 현대 랭킹 시스템은 **MMoE (Multi-gate Mixture-of-Experts)**나 **PLE (Progressive Layered Extraction)** 같은 아키텍처를 사용하여 `pCTR`, `pCVR`, `pLike`, `E[WatchTime]` 등 여러 목표를 동시에 예측합니다. 이를 통해 표현을 공유하면서도 상충하는 태스크 간의 부정적 전이(negative transfer)를 방지합니다. 최종 랭킹은 각 예측값을 비즈니스 점수로 결합하여 순위를 매깁니다.

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## 참고 문헌

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
