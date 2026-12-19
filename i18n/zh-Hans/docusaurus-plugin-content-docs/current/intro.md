---
sidebar_position: 1
slug: /intro
sidebar_label: 从这里开始
---

# 什么是推荐系统？

Alice 打开一家运动用品店的应用，还没在搜索框里输一个字，首页第一排就出现了一块 GPS 手表。店家怎么会想到给她看这块表？

**推荐系统**（英文简称 **RecSys**）负责挑选要推荐的东西，决定把哪一个排在前面。音乐软件帮你选下一首歌，购物应用在“猜你喜欢”里摆出两件商品，背后都可以用到推荐系统。

你也可以[亲手为 Alice 挑两件商品](./first-recommendations)。会做加法就够了。

## 店家掌握了哪些线索？

接受推荐的人叫**用户**，每件可以推荐的东西叫**物品**。在这家店里，所有物品放在一起就是**商品库**。

Alice 点过 Pro 跑鞋和越野跑袜。每次点击都是用户和物品之间的一次**交互**。这些记录能告诉我们什么？

| 发生了什么 | 可以得出什么结论 |
| --- | --- |
| Alice 给跑袜打了五星。 | 她直接表达了喜好，这叫**显式反馈**。 |
| Alice 点开了跑鞋。 | 她可能喜欢，也可能只是想看看价格。这类行为提供了**隐式反馈**。 |
| Alice 从没点过那块手表。 | 她见过这块表吗？单凭没有点击，很难判断她是否喜欢。 |

具体情境也很重要。Alice 今天也许在选礼物。推荐系统要猜的是**此时此刻**什么对她有用。

## 为什么会推荐手表？

试试用三种不同的规则填满首页的两个位置。

| 规则 | 可能推荐的商品 | 理由 |
| --- | --- | --- |
| 看什么最热门 | 瑜伽垫 | 这周有很多人点过它。 |
| 看商品有什么共同点 | Lite 跑鞋 | 它和 Alice 点过的 Pro 跑鞋属于同一品类。 |
| 看兴趣相近的人还点过什么 | GPS 手表 | 其他人点过同款跑鞋和跑袜，也点过这块表。 |

第一种规则给所有人看同样的商品。它可以当作**基准**，用来判断新方法有没有进步。新顾客第一次来，店家还不了解他们的喜好，这就是[冷启动](./evaluation-and-serving/cold-start-and-reranking)问题。此时也能用这条规则。

后两种规则会根据 Alice 的经历做**个性化推荐**。比较商品特征叫[基于内容的推荐](./fundamentals/content-based)，从不同用户的行为中找规律叫[协同过滤](./fundamentals/collaborative-filtering)。两种方法可以一起用。

## 从商品库到首页要经过哪几步？

1. **召回**先挑一批值得考虑的商品，叫作**候选物品**。因为有其他顾客点过相同的商品，手表也入选了。
2. **排序**给每件候选商品打分，分数高的排在前面。怎么打分取决于目标。一件商品可能引来很多好奇的点击，如果目标是让人下单，它的排名就未必高了。
3. **重排**再看看整份清单。假如前两名是几乎一样的跑鞋，店家可以把其中一双换成手表，让 Alice 多一种选择。

商品展示后，Alice 的行为又能为下一次推荐提供线索。这里有个容易忽略的问题。如果店家总是展示跑鞋，她点击跑鞋的机会自然就比点击手表多。这样一来，店家可能越来越确信她更爱跑鞋，却一直没给她多少机会尝试别的商品。

## 接下来读什么？

1. [亲手做一次推荐](./first-recommendations)，数一数点击记录，改一条规则，看看第二名会变成什么。
2. [跟着一次推荐请求逛大店](./request-walkthrough)，看系统怎样从 200 万件商品中挑出 5 件。
3. [检查推荐效果](./evaluation-and-serving/evaluation-metrics)，用 Alice 接下来一周的点击记录核对结果。

会一点 Python 的话，可以试试[能直接运行的实验](./practical-tutorials/hands-on-mini-recsys)。遇到陌生名词时可以查[术语表](./glossary)。

<details>
<summary>继续了解技术细节</summary>

- **从历史行为中学习** · [矩阵分解](./fundamentals/matrix-factorization)、[双塔召回](./deep-learning/two-tower-retrieval)、[点击率预估](./deep-learning/ctr-ranking)、[序列推荐](./deep-learning/sequential-recommendation)
- **线上服务** · [训练数据](./evaluation-and-serving/feature-engineering-and-data)、[快速检索](./evaluation-and-serving/serving-architecture-and-ann)、[偏差与问题排查](./evaluation-and-serving/debugging-and-biases)
- **搭建系统** · [实战指南](./practical-tutorials/end-to-end-implementation)、[电商](./practical-tutorials/ecommerce-recommendation)、[短视频](./practical-tutorials/short-video-feed)、[资讯与社交信息流](./practical-tutorials/news-and-social-feed)
- **延伸阅读** · [论文、书籍和数据集](./references)

</details>
