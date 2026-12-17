---
sidebar_position: 1
---

# 협업 필터링

**협업 필터링(Collaborative Filtering, CF)**은 명시적인 아이템 메타데이터 없이 오직 과거의 사용자–아이템 상호작용 이력만으로 선호를 예측합니다. 과거에 비슷한 취향을 보였던 사용자는 앞으로도 비슷한 선택을 할 것이며, 비슷한 사용자들이 상호작용한 아이템끼리는 서로 관련이 있다는 핵심 가정에 기반합니다.

## 이웃 기반 방법 (Neighborhood-Based Methods)

이웃 기반 방법은 사용자–아이템 상호작용 행렬 `R`에서 직접 유사도를 계산합니다. 여기서 `R[u, i]`는 사용자 `u`가 아이템 `i`에 남긴 피드백을 의미합니다.

### 사용자 기반 협업 필터링 (UserCF)

UserCF는 타깃 사용자 `u`와 상호작용 이력이 유사한 이웃 사용자들을 찾은 뒤, 그 이웃들이 선호했지만 `u`는 아직 보지 않은 아이템을 추천합니다.

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **장점**: 우연한 발견(serendipity)과 사회적 맥락에 부합하는 아이템을 잘 발굴합니다(뉴스나 소셜 피드에 적합).
- **한계**: 사용자 수가 아이템 수보다 훨씬 많은 경우(`|U| >> |I|`) 사용자 유사도 행렬의 확장성이 크게 떨어지며, 개별 사용자의 취향은 빠르게 변합니다.

### 아이템 기반 협업 필터링 (ItemCF)

ItemCF는 겹치는 사용자 집합을 바탕으로 아이템 쌍 간의 유사도를 계산한 뒤, 타깃 사용자가 이미 상호작용한 아이템과 유사한 아이템을 추천합니다.

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

여기서 `H(u)`는 사용자 `u`의 과거 상호작용 이력에 포함된 아이템 집합입니다.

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
