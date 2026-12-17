---
sidebar_position: 1
---

# 協調フィルタリング

**協調フィルタリング（Collaborative Filtering, CF）**は、アイテムの明示的なメタデータを必要とせず、過去のユーザーとアイテムのインタラクション履歴のみに基づいて予測を行います。その中核となる仮定は「過去に嗜好が一致したユーザーは将来も一致する」および「類似したユーザーがインタラクションしたアイテム同士は関連している」という点にあります。

## 近傍ベース手法

近傍ベース手法では、ユーザー・アイテムインタラクション行列 `R`（`R[u, i]` はユーザー `u` のアイテム `i` に対するフィードバックを表す）から直接類似度を計算します。

### ユーザーベース協調フィルタリング（UserCF）

UserCFは、対象ユーザー `u` と行動履歴が類似するユーザー群を見つけ、それらの近傍ユーザーが好んだアイテムのうち `u` がまだ見ていないものを推薦します。

```text
score(u, i) = Σ_{v ∈ N(u)} sim(u, v) · R[v, i]  /  Σ_{v ∈ N(u)} |sim(u, v)|
```

- **強み**：セレンディピティがあり、ソーシャル的なつながりに沿ったアイテムを発見しやすい（ニュースやSNSフィードに適しています）。
- **限界**：ユーザー数がアイテム数よりはるかに多い場合（`|U| >> |I|`）にユーザー類似度行列のスケーリングが困難であり、個々のユーザーの嗜好は急速に変化します。

### アイテムベース協調フィルタリング（ItemCF）

ItemCFは、共通のユーザー群に基づいてアイテムペア間の類似度を計算し、対象ユーザーが既にインタラクションしたアイテムと類似するアイテムを推薦します。

```text
score(u, i) = Σ_{j ∈ H(u)} sim(i, j) · R[u, j]  /  Σ_{j ∈ H(u)} |sim(i, j)|
```

ここで `H(u)` はユーザー `u` の履歴に含まれるアイテム集合を表します。

- **強み**：アイテム間の関係性はユーザーの嗜好よりも時間的に安定しているため、オフラインでの事前計算とオンライン検索が高速であり、説明性も高くなります（「Xを視聴したあなたへ」）。
- **限界**：人気アイテムを優遇する傾向があり、ユーザーの既存の関心領域の周辺に推薦が偏りやすくなります。

## 主な類似度指標

| 指標 | 数式 | 主な適用場面 |
| --- | --- | --- |
| **コサイン類似度（Cosine Similarity）** | `dot(a, b) / (‖a‖ · ‖b‖)` | 暗黙的フィードバックベクトルやTF-IDF形式の重み |
| **ピアソン相関係数（Pearson Correlation）** | 平均中心化した評価値に対するコサイン類似度 | 明示的な星評価（採点が厳しいユーザーと甘いユーザーの差を補正） |
| **ジャカード類似度（Jaccard Similarity）** | `\|A ∩ B\| / \|A ∪ B\|` | 2値インタラクション集合（クリックあり／なし） |
| **IUF重み付きコサイン類似度** | アクティブユーザーを `1 / log(1 + \|H(u)\|)` で減衰 | 超高頻度ユーザーやボットによるノイズの低減 |

### 人気バイアスへの対処（ItemCF-IUF）

単純なItemCFでは、ほぼすべてのユーザーが接触するメガヒット商品があらゆるアイテムと過剰に結び付いてしまいます。これに対する2つの標準的な対策は以下の通りです。

1. **アクティブユーザーへのペナルティ（Inverse User Frequency）**：5,000件クリックしたユーザーによる共起は、10件しかクリックしていないユーザーによる共起よりも情報量が小さいとみなして重みを下げます。
2. **アイテム人気度による正規化**：共起回数を `sqrt(|U(i)| · |U(j)|)` で割ることで、人気アイテムがすべての近傍リストを独占するのを防ぎます。

## 最小限のPython実装例（ItemCF）

```python
from collections import defaultdict
import math


def build_item_similarity(user_histories: dict[str, set[str]]) -> dict[str, dict[str, float]]:
    item_users = defaultdict(int)
    co_counts = defaultdict(lambda: defaultdict(float))

    for items in user_histories.values():
        # 超高頻度ユーザーに対するIUFペナルティ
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

## 主な限界

- **データスパース性**：実世界のインタラクション行列は99.9%以上が空であることが多く、ロングテールアイテムでは直接的な重複がほとんど発生しません。
- **コールドスタート**：インタラクション履歴がゼロの新規ユーザーや新規アイテムは、純粋な協調フィルタリングではマッチングできません。
- **スケーラビリティ**：全ペアの厳密な類似度計算は計算コストが高いため、本番システムでは転置インデックス、サンプリング、あるいは埋め込みベースの候補生成が用いられます。

## 参考文献

- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). *WWW 2001*.
- Linden, G., Smith, B., & York, J. (2003). [Amazon.com Recommendations: Item-to-Item Collaborative Filtering](https://doi.org/10.1109/MIC.2003.1167344). *IEEE Internet Computing*, 7(1), 76–80.
