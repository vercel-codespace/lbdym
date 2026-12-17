---
sidebar_position: 1
---

# 端到端落地实战指南

搭建工业级推荐系统极少一上来就堆砌最复杂的深度学习模型。成功团队通常按**可量化阶段逐步演进**：先快速上线稳定基线、跑通数据闭环与 A/B 实验，再在数据规模和实验收益明确支撑的前提下逐层升级各环节。

## 阶段 0：明确业务目标与数据埋点

在写第一行模型代码前，先建立清晰的北极星指标与完整日志采集体系。

### 1. 定义指标体系

- **北极星指标（North-Star Metric）**：核心业务结果（如电商人均 GMV、短视频日均观看时长、资讯流 7 日留存）。
- **在线代理指标**：A/B 实验灵敏指标（CTR、CVR、完播率、平均停留时长）。
- **护栏指标（Guardrails）**：接口延迟（P99 < 150 ms）、空刷率、点踩/举报率、物品覆盖率。

### 2. 同时记录曝光日志与行为日志

新手最常见的坑是只记录点击而不记录曝光。没有**曝光日志**（展示了哪些物品、排在第几位、来自哪路召回和哪个模型版本），就无法构造真实负样本，也无法准确计算 CTR。

```json
{
  "request_id": "req_9f8a7c",
  "user_id": "u_10492",
  "scene": "home_feed",
  "timestamp": 1734400215,
  "context": {
    "device": "ios",
    "network": "5g",
    "city": "shanghai"
  },
  "impressions": [
    {"item_id": "i_8821", "position": 1, "recall_source": "item_cf", "score": 0.84},
    {"item_id": "i_3304", "position": 2, "recall_source": "two_tower", "score": 0.79}
  ]
}
```

离线通过 `(request_id, user_id, item_id)` 将曝光日志与行为日志（`click`、`dwell_ms`、`add_to_cart`、`purchase`、`skip`）关联，即可构建无偏训练样本。

## 阶段 1：快速上线 MVP 基线（第 1–3 周）

目标：跑通端到端在线服务链路与 A/B 分桶平台，相对随机排序或按时间倒序拿到可验证的正向提升。

```text
用户请求 ──► API 网关 ──► 推荐服务
                            ├── 召回：分群热门 + ItemCF（Redis）
                            ├── 过滤：已读 / 缺货 / 下架（Redis）
                            └── 排序：加权规则 / LightGBM
```

1. **离线任务（天级 / 小时级）**：
   - 计算按类目、地区细分的热门榜单（用于冷启动兜底）。
   - 计算 **ItemCF** 物品相似度表（`item_id -> Top 100 相似物品`）并写入 Redis。
2. **在线服务**：
   - 从 Redis 读取用户最近 20 条交互记录。
   - 查询相似物品并累加得分，过滤已读物品，并做简单的类目打散。
3. **A/B 实验框架**：
   - 基于 `hash(user_id + experiment_salt)` 稳定分桶至对照组和实验组。
   - 先做一次 **A/A 实验**（两组策略完全相同，指标差异应趋近于 0%）验证分桶与埋点准确性。

## 阶段 2：多路召回与机器学习精排（第 1–3 个月）

当日志积累到百万级以上交互后，将召回与排序拆分独立演进：

### 1. 多路并行召回

并行运行互补的召回通道（每路返回 100–300 个候选）：

- **协同召回**：ItemCF / Swing / ALS 向量检索。
- **深度向量召回**：双塔模型 + FAISS / Milvus 近似最近邻（ANN）检索。
- **内容与新鲜度召回**：标签/类目匹配与高增速新物品池，解决冷启动。

### 2. 特征平台与精排服务

保证离线训练与线上推理特征严格一致（**训练—服务穿越/不一致**是推荐模型掉点的头号隐形杀手）：

| 特征组 | 示例 | 常见存储 | 更新频率 |
| --- | --- | --- | --- |
| **用户画像** | 年龄段、活跃度、长期偏好类目 | Redis / DynamoDB | 天级 / 小时级 |
| **实时行为序列** | 最近 50 次点击物品 ID、近期划走记录 | Redis / Flink 状态 | 秒级 |
| **物品特征** | 价格、类目、近 7 天 CTR、内容向量 | Redis / Feature Store | 分钟级 / 小时级 |
| **上下文特征** | 设备、系统、当前小时、网络环境 | 请求报文实时传入 | 每次请求 |

精排起步优先采用 **LightGBM / XGBoost**（训练快、表格数据基线极强）；当高基数稀疏 ID 与用户行为序列变丰富后，再升级至 **DeepFM / DCN-v2 / DIN**。

### 极简在线服务骨架（Python）

```python
async def recommend(user_id: str, scene: str, top_k: int = 20) -> list[str]:
    # 1. 拉取用户实时画像与已读过滤集
    user_ctx = await feature_store.get_user_features(user_id)
    seen_items = await feature_store.get_seen_items(user_id)

    # 2. 多路召回并行执行
    candidates = await merge_recall_channels(
        item_cf_recall(user_ctx["recent_clicks"], limit=150),
        two_tower_ann_recall(user_ctx["embedding"], limit=150),
        fresh_content_recall(user_ctx["preferred_tags"], limit=50),
    )

    # 3. 过滤已读、缺货或不可用物品
    valid_candidates = [
        item for item in candidates
        if item.id not in seen_items and item.is_available
    ]

    # 4. 精排批量打分
    features = await feature_store.build_ranking_features(user_ctx, valid_candidates)
    preds = await ranking_model.predict_batch(features)  # 返回 pCTR, pCVR 等

    # 5. 业务融合公式 + 多样性重排
    scored = [
        (item, fuse_score(pred))
        for item, pred in zip(valid_candidates, preds)
    ]
    return rerank_with_mmr_and_rules(scored, top_k=top_k)
```

## 阶段 3：实时流式特征与持续迭代

进入成熟期后，逐步从离线天级批处理迈向近实时闭环：

- **流式特征链路**（Kafka → Flink → Redis）：用户行为序列与物品实时统计在数秒内生效。
- **在线 / 增量训练**：按小时级甚至分钟级滚动更新精排权重，快速响应热点事件与大促活动。
- **多目标与列表级优化**：从单一 CTR 升级至 MMoE/PLE 多任务排序及上下文感知重排。

## 常见线上踩坑清单

- **训练与线上特征不一致**：尽量在在线打分时落盘特征快照（Feature Logging），训练直接读取线上落盘特征。
- **未来信息穿越（Data Leakage）**：严禁将包含测试期信息的全局统计量（如全月平均 CTR）拼入训练样本，必须使用严格按时间戳对齐的 Point-in-Time Join。
- **马太效应与流量固化**：长期保留 2%–5% 的探索流量配额给新物品与长尾内容。

## 参考文献

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
