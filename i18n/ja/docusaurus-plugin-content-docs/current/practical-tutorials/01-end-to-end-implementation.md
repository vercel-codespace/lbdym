---
sidebar_position: 1
---

# エンドツーエンド実装ガイド

本番向けの推薦システム構築は、最初から深層学習で始めることは稀です。成功しているチームは**計測可能なフェーズ**に分けてアーキテクチャを進化させ、信頼できるベースラインを早期にリリースしたうえで、データ量とA/Bテストの改善幅が複雑さに見合う段階になって初めて各ステージを高度化していきます。

## フェーズ0：目的の定義とデータ計測基盤の整備

モデルのコードを1行も書く前に、クリーンなイベントトラッキングとノーススター（北極星）となるビジネス指標を確立します。

### 1. 明確な指標を定義する

- **ノーススター指標（North-Star Metric）**：最優先のビジネス成果（例：ECにおけるユーザーあたりGMV、動画サービスの日間アクティブ視聴時間、コンテンツフィードの7日間リテンション）。
- **代理オンライン指標（Proxy Online Metrics）**：A/Bテストで素早く変化を捉える指標（CTR、CVR、完視聴率、滞在時間）。
- **ガードレール指標（Guardrail Metrics）**：レイテンシ（P99 150 ms未満）、空レスポンス率、非表示・通報率、カタログカバレッジ。

### 2. インプレッションとアクションの双方をログ出力する

初歩的な落とし穴として、クリックのみをログに記録してしまうケースがあります。**インプレッションログ**（何が表示され、どの順序で、どのモデルバージョンによるものか）がなければ、正確な負例サンプルを生成することも、CTRを正確に計測することもできません。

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

インプレッションログとアクションログ（`click`、`dwell_ms`、`add_to_cart`、`purchase`、`skip`）を `(request_id, user_id, item_id)` で結合し、バイアスのない学習データセットを構築します。

## フェーズ1：高速で信頼性の高いMVPをリリースする（1〜3週目）

目標：エンドツーエンドのサービングパイプライン、A/Bテスト基盤を構築し、ランダム順・新着順に対する計測可能なリフトを達成する。

```text
ユーザーリクエスト ──► API Gateway ──► 推薦サービス
                                         ├── 候補生成: 人気度 + ItemCF (Redis)
                                         ├── フィルタ: 既閲覧 / 在庫切れ除外 (Redis)
                                         └── ランキング: 重み付きヒューリスティック / LightGBM
```

1. **オフラインジョブ（日次 / 時間次）**：
   - カテゴリ・地域ごとのトレンド／人気アイテムを集計する（コールドユーザー向けフォールバック）。
   - **ItemCF** の類似リスト（`item_id -> 上位100件の類似アイテム`）を計算し、Redisに書き込む。
2. **オンラインサービス**：
   - Redisからユーザーの直近20件のインタラクションアイテムを取得する。
   - 類似アイテムを引いてスコアを集約し、既閲覧アイテムを除外したうえで、シンプルなカテゴリ多様化を適用する。
3. **A/Bテスト**：
   - `user_id + experiment_salt` を決定論的にハッシュ化し、対照群（Control）と施策群（Treatment）に振り分ける。
   - **A/Aテスト**（同一ロジックの2群を比較し、指標差が約0%であることを確認）によりログ計測の正確性を検証する。

## フェーズ2：マルチチャネル候補生成とMLランキング（1〜3ヶ月目）

インタラクションログが十分に蓄積（数百万イベント規模）されたら、候補生成とランキングをそれぞれ個別に高度化します。

### 1. マルチチャネル候補生成（Multi-Channel Retrieval）

互いに補完し合う複数の候補生成チャネルを並列実行します（各チャネル100〜300件を返却）：

- **協調候補生成**：ItemCF / Swing / ALS埋め込み。
- **ニューラル候補生成**：FAISSまたはMilvusにインデックス化したツータワーモデル（ANN検索）。
- **コンテンツ・鮮度候補生成**：タグ／カテゴリ一致や、コールドスタート向けの急上昇新着アイテム。

### 2. Feature Store とランキングサービス

オフライン学習とオンラインサービングの間で特徴量の一貫性を保ちます（**学習・サービング間のスキュー**は推薦システム精度を静かに破壊する最大の要因です）。

| 特徴量グループ | 具体例 | 典型的なストレージ | 更新頻度 |
| --- | --- | --- | --- |
| **ユーザープロファイル** | 年代、アクティブ度、頻出カテゴリ | Redis / DynamoDB | 日次 / 時間次 |
| **リアルタイム行動** | 直近50件のクリックアイテムID、直近のスキップ | Redis / Flink state | 秒単位 |
| **アイテム特徴量** | 価格、カテゴリ、過去7日間のCTR、埋め込み | Redis / Feature Store | 分単位 / 時間次 |
| **コンテキスト特徴量** | デバイス、OS、時間帯、ネットワーク種別 | リクエストペイロード | リクエスト毎 |

精密ランキングはまず **LightGBM / XGBoost**（学習が高速で表形式データに対する強力なベースライン）から始め、疎なIDのカーディナリティや系列シグナルが大きくなった段階で **DeepFM / DCN-v2 / DIN** へ移行します。

### 最小限のオンラインサービング骨格（Python）

```python
async def recommend(user_id: str, scene: str, top_k: int = 20) -> list[str]:
    # 1. リアルタイムのユーザー状態と履歴を取得
    user_ctx = await feature_store.get_user_features(user_id)
    seen_items = await feature_store.get_seen_items(user_id)

    # 2. マルチチャネル候補生成を並列実行
    candidates = await merge_recall_channels(
        item_cf_recall(user_ctx["recent_clicks"], limit=150),
        two_tower_ann_recall(user_ctx["embedding"], limit=150),
        fresh_content_recall(user_ctx["preferred_tags"], limit=50),
    )

    # 3. 無効・既閲覧・提供不可アイテムを除外
    valid_candidates = [
        item for item in candidates
        if item.id not in seen_items and item.is_available
    ]

    # 4. 精密ランキング（バッチ推論）
    features = await feature_store.build_ranking_features(user_ctx, valid_candidates)
    preds = await ranking_model.predict_batch(features)  # pCTR, pCVR などを返す

    # 5. ビジネススコア統合 + 多様性リランキング
    scored = [
        (item, fuse_score(pred))
        for item, pred in zip(valid_candidates, preds)
    ]
    return rerank_with_mmr_and_rules(scored, top_k=top_k)
```

## フェーズ3：リアルタイムストリーミングと継続的反復改善

スケールが拡大したら、日次バッチパイプラインから準リアルタイムのフィードバックループへ移行します。

- **ストリーミング特徴量パイプライン**（Kafka → Flink → Redis）：ユーザーの行動系列やアイテムのクリックカウンタを数秒以内に更新します。
- **オンライン / インクリメンタル学習**：急上昇トレンドやタイムセールを捉えるため、ランキングモデルの重みを時間単位（または継続的）に更新します。
- **マルチタスク・リスト単位の最適化**：単一タスクCTRからMMoE/PLEによるマルチタスクランキング、さらにはコンテキストを考慮したリランキングへと高度化します。

## 本番環境でよくある落とし穴

- **学習・サービング間のスキュー**：可能な限りサービング時のオンライン特徴量スナップショットをログに保存し、そのログ特徴量を使って直接学習します。
- **データリーク**：未来の統計量（例：テスト期間を含めて集計した30日間アイテムCTR）を学習特徴量に絶対に含めないでください。厳密な時間窓によるポイントインタイム結合を徹底します。
- **フィードバックループと人気集中**：新着アイテムやロングテールアイテムのために、専用の探索トラフィック枠（2%〜5%）を確保します。

## 参考文献

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
