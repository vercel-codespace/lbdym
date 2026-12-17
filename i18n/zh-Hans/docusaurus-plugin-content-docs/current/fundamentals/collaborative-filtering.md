---
sidebar_position: 1
---

# 协同过滤

**协同过滤（Collaborative Filtering, CF）** 仅依赖历史“用户—物品”交互行为进行预测，无需物品的内容属性信息。其核心假设是：过去兴趣相似的用户在未来也会保持相似偏好，而被同一批用户交互过的物品之间存在关联。

## 基于邻域的方法

基于邻域的协同过滤直接利用用户—物品交互矩阵 `R`（其中 `R[u, i]` 表示用户 `u` 对物品 `i` 的反馈）计算实体间相似度。

### 基于用户的协同过滤（UserCF）

UserCF 先找出与目标用户 `u` 历史交互最相似的邻居用户集合，再将邻居喜欢但 `u` 尚未接触过的物品推荐给 `u`：

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **优势**：擅长发现具有社交属性或突发热点的惊喜内容（适合新闻、社交信息流）。
- **局限**：当用户数远大于物品数（`|U| >> |I|`）时，用户相似度矩阵维护成本极高，且个体兴趣变化较快。

### 基于物品的协同过滤（ItemCF）

ItemCF 根据共同交互的用户重合度计算物品两两相似度，然后推荐与用户历史交互物品最相似的候选物品：

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

其中 `H(u)` 为用户 `u` 的历史交互物品集合。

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
