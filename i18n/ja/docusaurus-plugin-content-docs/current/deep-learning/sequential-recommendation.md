---
sidebar_position: 3
---

# 系列推薦

ユーザーの興味は**動的かつ多面的**です。朝にヘッドホンを探していた人が、夜にはランニングシューズを探していることも珍しくありません。**系列推薦（シーケンシャル推薦）モデル**は、ユーザーの直近のインタラクション履歴を順序のない集合（Bag of Items）ではなく、順序付き系列 `[i_1, i_2, ..., i_T]` として扱います。

## ターゲットアテンション：DIN（Deep Interest Network）

標準的なプーリング層では、過去の全アイテム埋め込みを平均して単一の固定長ユーザーベクトルに圧縮します。しかし、この方法では多様な興味がぼやけてしまいます。たとえば、最近ノートPC・ギター・コーヒー豆を閲覧したユーザーに対し、これら3つを単純平均すると、候補のコーヒーグラインダーをスコアリングする際に肝心のシグナルが希釈されてしまいます。

**DIN** は、候補アイテム `v_target` を条件とした**局所活性化（ターゲットアテンション / Target Attention）**を適用することでこの問題を解決します。

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- ユーザー履歴の中で `v_target` と関連性の高いアイテムには、大きなアテンション重み `a(e_j, v_target)` が与えられます。
- 無関係な過去アイテムには、ほぼゼロの重みが割り当てられます。
- 重要な点として、DINはアテンション重みの合計を1に強制しません（Softmax正規化を行わない）。これにより興味の強さ（コーヒー関連アイテムを10件クリックしたユーザーは、1件だけのユーザーより強い活性化を示す）を保持できます。

**DIEN（Deep Interest Evolution Network）**は、DINにアテンション付き更新ゲートを備えたGRU系列層（AUGRU）を追加することで、興味が時間とともにステップごとにどう遷移するかをモデリングします。

## セルフアテンション：SASRec と BERT4Rec

自然言語処理のTransformerに着想を得たセルフアテンション構造は、ユーザーのインタラクション系列における長距離依存関係を捉えます。

- **SASRec（Self-Attentive Sequential Recommendation）**：因果的（左から右への）Transformerブロックを用い、`[i_1, ..., i_t]` から次のアイテム `i_{t+1}` を予測します。学習が高速で、候補生成と系列特徴量抽出の双方に有効です。
- **BERT4Rec**：マスク付きアイテム予測（クローズ課題）を用いた双方向セルフアテンションを採用しており、学習時にマスク位置の前後双方のコンテキストを利用できます。

## 長系列モデリング（SIM / TWIN）

高頻度のフィード（ショート動画やECなど）では、ユーザーが数千件もの行動履歴を蓄積するため、オンラインのレイテンシ制約内でフルアテンションを実行することは困難です。**Search-based Interest Models（SIM）**は、以下の2段階アプローチを採用します。

1. **General Search Unit（GSU）**：ユーザーの長期履歴（例：直近10,000イベント）から、カテゴリ一致や埋め込み類似度を用いて候補アイテムに関連する上位50〜100件を高速に抽出します。
2. **Exact Search Unit（ESU）**：絞り込まれた過去アイテム群に対してのみ、DINのようなフルのターゲットアテンションを実行します。

## 系列モデルの実践的なヒント

- **位置および経過時間のエンコーディング**：相対位置と経過時間（`log(t_now - t_j)`）の両方を入力することで、2分前の行動と2週間前の行動をモデルが区別できるようにします。
- **行動タイプ埋め込み（Behavior Type Embeddings）**：同一系列内でクリック、購入、スキップ、ネガティブフィードバックを区別します。
- **特徴量リークの防止**：学習用の系列データは、必ず対象イベントのタイムスタンプより**厳密に前**に発生したインタラクションのみから構築してください。

## 参考文献

- Zhou, G., Zhu, X., Song, C., et al. (2018). [Deep Interest Network for Click-Through Rate Prediction (DIN)](https://arxiv.org/abs/1706.06978). *KDD 2018*.
- Zhou, G., Mou, N., Fan, Y., et al. (2019). [Deep Interest Evolution Network for Click-Through Rate Prediction (DIEN)](https://arxiv.org/abs/1809.03672). *AAAI 2019*.
- Kang, W.-C., & McAuley, J. (2018). [Self-Attentive Sequential Recommendation (SASRec)](https://arxiv.org/abs/1808.09781). *IEEE ICDM 2018*.
- Sun, F., Liu, J., Wu, J., et al. (2019). [BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer](https://arxiv.org/abs/1904.06690). *CIKM 2019*.
- Pi, Q., Zhou, G., Zhang, Y., et al. (2020). [Search-based User Interest Modeling with Lifelong Sequential Behavior Data for Click-Through Rate Prediction (SIM)](https://arxiv.org/abs/2006.05639). *CIKM 2020*.
