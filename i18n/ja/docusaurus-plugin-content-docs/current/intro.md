---
sidebar_position: 1
slug: /intro
---

# 推薦アルゴリズム概要

推薦システムは、特定のコンテキストにおいてどのアイテム（商品、記事、動画、音楽、ユーザー間のつながりなど）が対象ユーザーにとって最も関連性が高いかを予測します。現代の本番環境における推薦システムでは、単一の巨大なモデルに依存するのではなく、**多段階ファネルアーキテクチャ（Multi-Stage Pipeline）**を採用することで、数百万〜数億件の候補アイテムに対して関連性・レイテンシ・多様性のバランスを取っています。

## 多段階パイプライン

オンラインサービングでは厳しいエンドツーエンドのレイテンシ制約（通常 50〜200 ms）が課されるため、数百万件のカタログ内にある全アイテムを重いニューラルネットワークでスコアリングすることは現実的ではありません。そのため、システムは複数の段階を経て候補プールを段階的に絞り込みます。

```text
全アイテムカタログ (10^6 - 10^8 アイテム)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. 候補生成 / Retrieval (10^2 - 10^3)   │  高速な候補生成（CF、ツータワー + ANN、ルールベース）
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. 粗ランキング / Coarse Ranking (~10^2)│  軽量モデルによる候補の高速フィルタリング（任意）
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. 精密ランキング / Fine Ranking (~10-50)│  高度な特徴量交差・系列モデル（DeepFM、DCN、DIN）
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. リランキング / Re-ranking (最終Top-K)│  多様性（MMR/DPP）、ビジネスルール、重複排除、配信制御
└─────────────────────────────────────────┘
```

### 各段階の役割

| 段階 | 目的 | 典型的な候補数 | 主なアルゴリズム |
| --- | --- | --- | --- |
| **候補生成（Retrieval / Recall）** | 極低レイテンシで関連アイテムのカバレッジを最大化する | 数百万 → 数百〜数千 | ItemCF、Swing、行列分解、ツータワーモデル + ANN |
| **粗ランキング（Coarse Ranking）** | 複数チャネルからの候補生成結果を低コストで絞り込む | 数千 → 数百 | ロジスティック回帰、軽量MLP、蒸留モデル |
| **精密ランキング（Fine Ranking）** | 具体的なエンゲージメント指標（CTR、CVR、視聴時間）を精密に予測する | 数百 → 数十 | FM、Wide & Deep、DeepFM、DCN、DIN、マルチタスク（MMoE） |
| **リランキング（Re-ranking）** | 単体スコアではなくリスト全体のユーザー体験を最適化する | 数十 → 最終 Top-K | MMR、DPP、Listwise Transformer、ビジネス制約 |

## 明示的フィードバックと暗黙的フィードバック

推薦モデルは、主に以下の2種類のユーザーシグナルから嗜好を学習します。

- **明示的フィードバック（Explicit Feedback）**：1〜5つ星の評価、高評価／低評価、レビューなど、ユーザーが直接表明する嗜好です。シグナルの明確さは高いものの、自ら評価を残すユーザーはごく一部のため、データは非常に疎（スパース）になります。
- **暗黙的フィードバック（Implicit Feedback）**：クリック、閲覧、滞在時間、カート追加、購入、スキップなどの行動ログです。データ量が豊富で実際の行動を反映していますが、ノイズを多く含みます（クリックしていないことが必ずしも嫌いを意味せず、誤タップによるクリックも起こり得ます）。

現代の大規模推薦システムは主に**暗黙的フィードバック**を基盤としており、マルチタスク学習を用いてクリック・完視聴・いいね・購入といった複数の目的を同時にモデリングすることが一般的です。

## ドキュメント構成

- **エンドツーエンドの直感**：[推薦リクエストの仕組み](./request-walkthrough) — 1件の実ユーザーリクエストが全ステージを通過する流れを具体的な数値とともに追跡します。
- **基礎アルゴリズム**：[協調フィルタリング](./fundamentals/collaborative-filtering)、[コンテンツベースフィルタリング](./fundamentals/content-based)、[行列分解](./fundamentals/matrix-factorization)
- **深層学習モデル**：[ツータワー候補生成](./deep-learning/two-tower-retrieval)、[CTR予測と特徴量交差ランキング](./deep-learning/ctr-ranking)、[系列推薦](./deep-learning/sequential-recommendation)
- **評価と本番運用**：[評価指標](./evaluation-and-serving/evaluation-metrics)、[コールドスタートとリランキング](./evaluation-and-serving/cold-start-and-reranking)、[特徴量エンジニアリングとサンプリング](./evaluation-and-serving/feature-engineering-and-data)、[オンラインサービングとANN検索](./evaluation-and-serving/serving-architecture-and-ann)、[バイアスとトラブルシューティング実践ガイド](./evaluation-and-serving/debugging-and-biases)
- **実践チュートリアル**：[エンドツーエンド実装](./practical-tutorials/end-to-end-implementation)、[EC推薦システム](./practical-tutorials/ecommerce-recommendation)、[ショート動画・コンテンツフィード](./practical-tutorials/short-video-feed)、[ニュース・SNSフィード](./practical-tutorials/news-and-social-feed)、[ハンズオンラボ：ミニ多段階推薦システム](./practical-tutorials/hands-on-mini-recsys)
- **用語集**：[推薦システム用語集](./glossary)
- **参考文献**：[参考文献・論文インデックス](./references)

## 参考文献

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
