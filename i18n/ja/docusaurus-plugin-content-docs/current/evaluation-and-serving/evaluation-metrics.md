---
sidebar_position: 1
---

# 評価指標

推薦アルゴリズムの評価では、単一の精度スコアだけでなく多角的な視点が求められます。オフライン指標はモデルの迅速な反復改善を導き、オンラインA/Bテストは実際のユーザーへの影響を検証します。

## オフライン候補生成・Top-Kランキング指標

システムがユーザー `u` に対して順序付きTop-K推薦リスト `L_K` を出力し、`G_u` をユーザー `u` にとってのホールドアウト正解（関連）アイテム集合とします。

### Precision@K と Recall@K

- **Precision@K**：推薦されたTop-Kアイテムのうち、関連アイテムが占める割合。
  ```text
  Precision@K = |L_K ∩ G_u| / K
  ```
- **Recall@K**：すべての関連アイテムのうち、Top-Kリスト内に捉えられた割合。
  ```text
  Recall@K = |L_K ∩ G_u| / |G_u|
  ```
  *Recall@K（通常 K = 50、100、500）は、**候補生成（Retrieval）**ステージにおける主要なオフライン評価指標です。*

### NDCG@K（Normalized Discounted Cumulative Gain）

PrecisionとRecallは、Top-Kリスト内の**どの順位**に関連アイテムが出現したかを考慮しません。**NDCG@K** は対数的な順位割引を用いて、関連性の高いアイテムを上位に配置するほど高く評価します。

```text
DCG@K  = Σ_{r=1..K} (2^rel_r - 1) / log2(r + 1)
NDCG@K = DCG@K / IDCG@K
```

ここで `IDCG@K` は理想的な順序付けによって達成される最大のDCG@Kです。

### MRR（Mean Reciprocal Rank）

ランク付けされたリストの中で、**最初の**関連アイテムがどれだけ上位に出現するかを測定します。

```text
MRR = (1 / |U|) · Σ_u (1 / rank_first_relevant(u))
```

1件の的確な一致を素早く見つけることが最も重要な検索型推薦に適しています。

## オフラインCTR・キャリブレーション指標

CTRやCVRなどの確率を予測する精密ランキングモデルでは、次の指標を使用します。

- **AUC（ROC-AUC）**：ランダムに選んだ正例ペアがランダムに選んだ負例ペアより高くスコア付けされる確率。全リクエスト横断のグローバルなランキング品質を測ります。
- **GAUC（Group AUC）**：**ユーザーごと**にAUCを計算し、（インプレッション数またはクリック数で重み付けた）加重平均を取ります。実際のランキングは単一ユーザーのフィード*内*で行われるため、**GAUCはグローバルAUCよりもオンラインCTRとはるかに強く相関します**。
- **LogLoss（バイナリ交差エントロピー）**：確率のキャリブレーション精度を測ります。広告配信のように予測CTRに入札単価を掛ける場合（`eCPM = pCTR · bid`）や、マルチタスク予測値を組み合わせる場合に極めて重要です。

## 精度を超えた指標（Beyond-Accuracy Metrics）

関連性のみを最適化すると、推薦結果が画一的な人気アイテムばかりに収束してしまいがちです。精度と併せて以下のガードレール指標を追跡します。

- **カタログカバレッジ（Catalog Coverage）**：カタログ内のユニークアイテムのうち、少なくとも1人のユーザーに推薦されたアイテムの割合。
- **リスト内多様性（Intra-List Diversity, ILD）**：同一推薦リスト内のアイテムペア間の平均非類似度。
- **新規性 / ロングテール露出（Novelty / Long-Tail Exposure）**：メガヒット以外のアイテムや新着アイテムがどの程度インプレッションを獲得しているか。

## オンラインA/Bテスト

オフライン指標には**露出バイアス（Exposure Bias）**（過去の本番モデルが表示することを選んだアイテムに対するフィードバックしか観測できない問題）が伴います。そのため、大きな変更は必ずランダム化オンラインA/Bテストで検証すべきです。

- **短期エンゲージメント**：CTR、コンバージョン率（CVR）、平均滞在時間、完視聴率。
- **長期健全性**：DAU/WAU（日間・週間アクティブユーザー数）、ユーザーリテンション、ユーザーあたり売上（ARPU）、配信停止・非表示率。
- **システムガードレール**：P99レイテンシ、エラー率、1,000リクエストあたりの計算コスト（QPS予算）。

## 参考文献

- Järvelin, K., & Kekäläinen, J. (2002). [Cumulated Gain-Based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). *ACM TOIS*, 20(4), 422–446.
- Herlocker, J. L., Konstan, J. A., Terveen, L. G., & Riedl, J. T. (2004). [Evaluating Collaborative Filtering Recommender Systems](https://doi.org/10.1145/963770.963772). *ACM TOIS*, 22(1), 5–53.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
