---
sidebar_position: 1
---

# 评估指标体系

评估推荐算法不能只看单一准确率。通常需要先通过**离线指标**快速筛选模型与特征迭代，再通过**在线 A/B 实验**验证真实用户体验与业务收益。

## 离线召回与 Top-K 排序指标

假设系统为用户 `u` 输出有序的 Top-K 推荐列表 `L_K`，测试集中该用户的真实相关物品集合为 `G_u`。

### Precision@K 与 Recall@K

- **Precision@K（精确率）**：推荐出的前 K 个物品中，相关物品所占的比例。
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K（召回率）**：用户全部相关物品中，被成功覆盖进前 K 个推荐的比例。
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K（常见取 K = 50、100、500）是**召回阶段**最核心的离线指标。*

### NDCG@K（归一化折损累计增益）

Precision 和 Recall 忽略了相关物品在 Top-K 列表中的**具体排位**。**NDCG@K** 通过对数位置折损，对排在更靠前位置的高相关物品给予更高奖励：

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

其中 `IDCG@K` 表示理想最优排序下的最大可能 DCG@K。

### MRR（平均倒数排名）

衡量**第一个**相关物品在推荐列表中出现的早晚：

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

适合偏搜索类、用户只关注能否尽快找到目标结果的场景。

## 离线 CTR 与校准指标

对于输出概率值的精排模型（如 CTR、CVR 预估）：

- **AUC（ROC-AUC）**：随机抽取一个正样本与一个负样本，正样本预测分高于负样本的概率。反映全局排序区分度。
- **GAUC（Group AUC）**：先**按每个用户分别计算 AUC**，再按曝光量或点击量加权平均。由于线上排序只发生在*同一用户*的候选之间，**GAUC 与线上 CTR 的相关性通常远高于全局 AUC**。
- **LogLoss（二元交叉熵）**：衡量预估概率的**校准精度**——当预估 CTR 需要乘以出价（如广告 `eCPM = pCTR · bid`）或参与多目标融合时至关重要。

## 超越准确率的生态指标

单纯追求准确率往往会让结果迅速坍缩为少数爆款与重复内容，需同步监控生态护栏指标：

- **目录覆盖率（Catalog Coverage）**：至少被推荐给一名用户的唯一物品占全库的比例。
- **列表内多样性（ILD）**：单个推荐列表内物品两两之间的平均相异度。
- **新颖性与长尾曝光**：非爆款物品或新发布内容获得的曝光占比。

## 在线 A/B 实验

离线日志存在**曝光偏差（Exposure Bias）**——我们只能观察到旧版线上模型选择展示过的物品的反馈。任何重要改动都应通过随机分桶的在线 A/B 实验验证：

- **短期互动指标**：CTR、转化率（CVR）、人均停留时长、完播率。
- **长期健康指标**：DAU/WAU、次日/七日留存、人均收益（ARPU）、点踩/屏蔽率。
- **系统工程护栏**：P99 响应延迟、报错率以及单千次请求算力成本（QPS 预算）。

## 参考文献

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
