---
sidebar_position: 1
---

# 협업 필터링

러닝화를 클릭한 사람에게 왜 에너지 젤을 추천할까요? **협업 필터링**(CF)은 여러 사람의 행동에서 공통점을 찾습니다. [Alice의 쇼핑 예시](../first-recommendations)에서 상품 네 개를 골라 봅시다. `1`은 클릭 기록이 있다는 뜻이고, 줄표는 기록이 없다는 뜻입니다. Alice는 아직 젤을 본 적이 없을 수도 있습니다.

| 사용자 | Pro 러닝화 | 트레일 양말 | 에너지 젤 | GPS 시계 |
| --- | --- | --- | --- | --- |
| Alice | 1 | 1 | – | – |
| Bob | 1 | – | 1 | – |
| Carol | 1 | 1 | 1 | 1 |

- **행을 비교해 행동이 비슷한 사람을 찾습니다(UserCF).** Carol은 Alice가 클릭한 상품 두 개를 모두 클릭했습니다. Carol이 또 무엇을 클릭했을까요? 젤과 시계가 Alice에게 추천할 후보가 됩니다.
- **열을 비교해 서로 관련된 상품을 찾습니다(ItemCF).** Pro 러닝화를 클릭한 세 명 중 두 명이 젤을, 한 명이 시계를 클릭했습니다. 이렇게 세면 젤이 시계보다 러닝화와 더 밀접하게 연결됩니다.

이 방법으로 서로 다른 카테고리의 상품을 연결할 수 있습니다. 아직 아무도 클릭하지 않은 신상 러닝화는 어떨까요? [콘텐츠 기반 필터링](./content-based)은 상품 설명을 활용할 수 있습니다.

## 점수 계산 방법 (선택)

이 표를 **상호작용 행렬** `R`이라고 합니다. 아래 수식에서 `R[u, i]`는 클릭 기록이 있으면 1, 없으면 0입니다. `sim`은 얼마나 비슷한지 나타내고, `Σ`는 모두 더하라는 뜻입니다.

### 사용자 기반 협업 필터링 (UserCF)

사용자 `u`와 행동이 비슷한 사람들의 집합 `N(u)`에서 상품 `i`를 클릭한 사람을 골라 각 사람과 `u`의 유사도를 더합니다.

각 이웃이 Alice와 공통으로 클릭한 상품 수를 셉니다. 젤은 Bob에게서 1점, Carol에게서 2점을 받아 `1 + 2 = 3`점입니다. 시계는 Carol만 클릭했으므로 `2`점입니다.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]
```

- **장점**: 우연한 발견(serendipity)과 사회적 맥락에 부합하는 아이템을 잘 발굴합니다(뉴스나 소셜 피드에 적합).
- **한계**: 사용자 수가 아이템 수보다 훨씬 많은 경우(`|U| >> |I|`) 사용자 유사도 행렬의 확장성이 크게 떨어지며, 개별 사용자의 취향은 빠르게 변합니다.

### 아이템 기반 협업 필터링 (ItemCF)

후보 상품 `i`와 클릭 이력 `H(u)`에 있는 각 상품 `j`의 유사도를 더합니다.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j)
```

러닝화와 양말 각각에 대해 겹치는 사용자 수를 세면 젤은 `2 + 1 = 3`점, 시계는 `1 + 1 = 2`점입니다. 아래 지표를 사용하면 각 일치 사례에 부여하는 점수를 조정할 수 있습니다.

- **장점**: 아이템 간 관계는 사용자 취향보다 시간에 따라 훨씬 안정적이므로 오프라인 사전 계산과 온라인 조회가 빠르고, 설명 가능성("X를 시청하셨기 때문에 추천")도 높습니다.
- **한계**: 인기 아이템에 편향되기 쉽고, 사용자의 기존 관심 영역 주변으로 추천이 좁아질 수 있습니다.

## 주요 유사도 지표

| 지표 | 수식 | 적합한 상황 |
| --- | --- | --- |
| **코사인 유사도 (Cosine Similarity)** | `dot(a, b) / (‖a‖ · ‖b‖)` | 암시적 피드백 벡터 또는 TF-IDF 형태의 가중치 |
| **피어슨 상관계수 (Pearson Correlation)** | 평균 중심화된 평점의 코사인 유사도 | 명시적 별점 (점수를 짜게/후하게 주는 사용자 성향 보정) |
| **자카드 유사도 (Jaccard Similarity)** | `\|A ∩ B\| / \|A ∪ B\|` | 이진 상호작용 집합 (클릭 / 미클릭) |
| **IUF 가중 코사인 (IUF-Weighted Cosine)** | 활성 사용자 가중치를 `1 / log(1 + \|H(u)\|)`로 감소 | 초활성 사용자나 봇으로 인한 노이즈 완화 |

### 인기도 편향 완화 (ItemCF-IUF)

단순 ItemCF는 거의 모든 사용자가 상호작용하는 블록버스터(인기) 아이템을 과도하게 다른 아이템들과 연결합니다. 이를 해결하는 대표적인 두 가지 방법은 다음과 같습니다.

1. **활성 사용자 패널티 적용 (Inverse User Frequency, IUF)**: 5,000개 아이템을 클릭한 사용자가 만든 공동 클릭은 10개만 클릭한 사용자의 공동 클릭보다 신호 가치가 낮습니다.
2. **아이템 인기도 정규화**: 동시 발생 횟수를 `sqrt(|U(i)| · |U(j)|)`로 나누어 인기 아이템이 모든 이웃 목록을 독점하지 않도록 방지합니다.

## 최소 Python 구현 예시 (ItemCF)

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        if not items:
            continue
        # 활동량이 매우 많은 사용자에 대한 IUF 패널티
        weight = 1.0 / math.log(1.0 + len(items))
        for i in items:
            item_users[i] += 1
            for j in items:
                if i == j:
                    continue
                co_counts[i][j] += weight

    sim = defaultdict(dict)
    for i, neighbors in co_counts.items():
        for j, score in neighbors.items():
            sim[i][j] = score / math.sqrt(item_users[i] * item_users[j])
    return sim
```

## 주요 한계점

- **데이터 희소성 (Data Sparsity)**: 실제 상호작용 행렬은 99.9% 이상이 비어 있는 경우가 많아 롱테일 아이템에서는 직접적인 중복(overlap)이 매우 드뭅니다.
- **콜드 스타트 (Cold Start)**: 상호작용 이력이 전혀 없는 신규 사용자나 신규 아이템은 순수 CF로 매칭할 수 없습니다.
- **확장성 (Scalability)**: 모든 쌍의 정확한 유사도를 계산하는 비용이 크므로, 프로덕션 시스템에서는 역인덱스(inverted index), 샘플링 또는 임베딩 기반 리트리벌을 사용합니다.

## 참고 문헌

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
