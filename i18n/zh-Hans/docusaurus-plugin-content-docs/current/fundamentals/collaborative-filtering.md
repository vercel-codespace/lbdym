---
sidebar_position: 1
---

# 协同过滤

为什么点过跑鞋的人会收到能量胶推荐？**协同过滤（CF）** 从不同用户的行为中寻找规律。看看 [Alice 逛店的例子](../first-recommendations)中的四件商品。`1` 表示记录到一次点击，横线表示没有点击记录。Alice 可能根本没见过这款能量胶。

| 用户 | Pro 跑鞋 | 越野跑袜 | 能量胶 | GPS 手表 |
| --- | --- | --- | --- | --- |
| Alice | 1 | 1 | – | – |
| Bob | 1 | – | 1 | – |
| Carol | 1 | 1 | 1 | 1 |

- **横着比较各行，找行为相似的人（UserCF）。** Alice 点过的两件商品，Carol 都点过。Carol 还点过什么？能量胶和手表都可以推荐给 Alice。
- **竖着比较各列，找有关联的商品（ItemCF）。** 点过 Pro 跑鞋的三个人里，有两人还点过能量胶，只有一人还点过手表。按这个标准，能量胶和跑鞋的关联更强。

这样就能发现不同品类之间的联系。如果一双新跑鞋还没人点过呢？[基于内容的推荐](./content-based)可以利用商品描述。

## 怎么算分（选读）

这张表叫作**交互矩阵** `R`。在下面的公式中，用户 `u` 点击过商品 `i`，`R[u, i]` 就取 1，否则取 0。`sim` 表示相似程度，`Σ` 表示求和。

### 基于用户的协同过滤（UserCF）

在与用户 `u` 行为相似的一组人 `N(u)` 中，找出点过商品 `i` 的人，把他们各自与 `u` 的相似度加起来。

数一数每个人与 Alice 共同点了几件商品。能量胶从 Bob 那里得 1 分，从 Carol 那里得 2 分，共 `1 + 2 = 3` 分。手表只有 Carol 点过，得 `2` 分。

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]
```

- **优势**：擅长发现具有社交属性或突发热点的惊喜内容（适合新闻、社交信息流）。
- **局限**：当用户数远大于物品数（`|U| >> |I|`）时，用户相似度矩阵维护成本极高，且个体兴趣变化较快。

### 基于物品的协同过滤（ItemCF）

把候选商品 `i` 与点击历史 `H(u)` 中每件商品 `j` 的相似度加起来。

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j)
```

例如，分别数一数与跑鞋、跑袜有多少共同点击用户，能量胶得 `2 + 1 = 3` 分，手表得 `1 + 1 = 2` 分。下面的指标能调整每次匹配所占的分量。

- **优势**：物品之间的关联关系比用户兴趣更稳定，便于离线预计算相似度表、线上毫秒级查表，且可解释性强（“因为你看过 X”）。
- **局限**：容易偏向热门物品，并可能导致推荐范围局限于用户已有的小众圈层。

## 常用相似度指标

| 指标 | 计算公式 | 适用场景 |
| --- | --- | --- |
| **余弦相似度（Cosine）** | `dot(a, b) / (‖a‖ · ‖b‖)` | 隐式反馈向量或 TF-IDF 类加权向量 |
| **皮尔逊相关系数（Pearson）** | 去中心化评分后的余弦相似度 | 显式星级评分（消除用户打分宽严差异） |
| **杰卡德相似度（Jaccard）** | `\|A ∩ B\| / \|A ∪ B\|` | 二值交互集合（点击 / 未点击） |
| **IUF 加权余弦** | 对活跃用户按 `1 / log(1 + \|H(u)\|)` 降权 | 抑制超活跃用户或爬虫带来的噪声 |

### 抑制热门偏差（ItemCF-IUF）

朴素 ItemCF 往往会把爆款热门物品与几乎所有物品强关联在一起。工程中常用两种修正手段：

1. **惩罚活跃用户（Inverse User Frequency）**：一个点击过 5,000 件商品的用户产生的共现信号，含金量远低于只点击过 10 件商品的普通用户。
2. **按物品流行度归一化**：除以 `sqrt(|U(i)| · |U(j)|)`，防止热门物品霸占每个物品的近邻列表。

## 极简 Python 实现（ItemCF）

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        if not items:
            continue
        # IUF 惩罚超活跃用户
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

## 主要局限

- **数据稀疏性**：真实场景的交互矩阵稀疏度常超过 99.9%，长尾物品很难产生直接共现。
- **冷启动问题**：零交互的新用户或新物品无法通过纯协同过滤建立匹配。
- **可扩展性**：精确全量两两计算开销巨大，生产环境通常结合倒排索引、采样或向量检索技术。

## 参考文献

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
