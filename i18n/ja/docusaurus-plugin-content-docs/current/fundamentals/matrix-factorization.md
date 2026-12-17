---
sidebar_position: 3
---

# 行列分解

**行列分解（Matrix Factorization, MF）**は、ユーザーとアイテムの双方を共通の低次元**潜在因子空間（Latent Factor Space）**（次元数 `k`、通常 32〜256）へ写像する手法です。疎なペアワイズの重複をそのまま記憶するのではなく、未観測のユーザー・アイテムペアに対しても汎化する密な埋め込みベクトルを学習します。

## 基本定式化

形状 `|U| × |I|` の疎なインタラクション行列 `R` が与えられたとき、行列分解は各要素をユーザー潜在ベクトル `p_u` とアイテム潜在ベクトル `q_i` の内積で近似します。通常は全体バイアスおよびエンティティごとのバイアス項を加えます。

```text
r_hat(u, i) = μ + b_u + b_i + dot(p_u, q_i)
```

- `μ`：全体の平均評価値またはインタラクションのベースライン。
- `b_u`：ユーザーバイアス（常に高く評価するユーザーやクリックしやすいユーザーを捉える）。
- `b_i`：アイテムバイアス（普遍的に人気が高い、または高品質なアイテムを捉える）。
- `p_u, q_i ∈ R^k`：学習されたユーザーの潜在嗜好ベクトルおよびアイテムの潜在属性ベクトル。

## 学習目的関数

### 1. 明示的フィードバック（FunkSVD / Biased MF）

明示的な評価値に対しては、観測済みペア `(u, i) ∈ Ω` における正則化付き二乗誤差を最小化します。

```text
L = Σ_{(u, i) ∈ Ω} (r(u, i) - r_hat(u, i))^2 + λ · (‖p_u‖^2 + ‖q_i‖^2 + b_u^2 + b_i^2)
```

最適化には**確率的勾配降下法（SGD）**または**交互最小二乗法（ALS）**が用いられます。

### 2. 暗黙的フィードバック（Weighted ALS）

クリック、再生、閲覧といった暗黙的シグナルに対し、Hu・Koren・Volinskyらは全ユーザー・アイテムペアに対する信頼度重み付き目的関数を定式化しました。

- 2値嗜好：`pref(u, i) = 1`（ユーザー `u` がアイテム `i` とインタラクションした場合）、それ以外は `0`。
- 信頼度重み：`c(u, i) = 1 + α · count(u, i)`（繰り返しの強いインタラクションほど高い信頼度を与える）。

```text
L = Σ_{u, i} c(u, i) · (pref(u, i) - dot(p_u, q_i))^2 + λ · (Σ_u ‖p_u‖^2 + Σ_i ‖q_i‖^2)
```

`Q` を固定すると各 `p_u` の求解は閉形式のリッジ回帰問題になり（逆も同様）、**ALS**は大規模データセット上でもきれいに並列化できます。

### 3. ペアワイズランキング（BPR-MF）

ポイントワイズ損失はTop-Kの順序ではなく評価値の予測精度を最適化します。**Bayesian Personalized Ranking（BPR）**は、観測済みアイテム `i+` と未観測の負例アイテム `i-` から成る3つ組 `(u, i+, i-)` をサンプリングすることで、相対的な順位を直接最適化します。

```text
L_BPR = - Σ_{(u, i+, i-)} log( σ( score(u, i+) - score(u, i-) ) ) + λ · ‖Θ‖^2
```

ここで `σ(x) = 1 / (1 + exp(-x))` はシグモイド関数です。

## 最小限のSGD更新ステップ（Python）

```python
import numpy as np


def sgd_step(
    u: int,
    i: int,
    rating: float,
    mu: float,
    bu: np.ndarray,
    bi: np.ndarray,
    P: np.ndarray,
    Q: np.ndarray,
    lr: float = 0.01,
    reg: float = 0.02,
) -> float:
    pred = mu + bu[u] + bi[i] + float(np.dot(P[u], Q[i]))
    err = rating - pred

    bu[u] += lr * (err - reg * bu[u])
    bi[i] += lr * (err - reg * bi[i])

    p_old = P[u].copy()
    P[u] += lr * (err * Q[i] - reg * P[u])
    Q[i] += lr * (err * p_old - reg * Q[i])
    return err * err
```

## 実践上の考慮事項

- **長所**：近傍ベースCFよりもデータスパース性への耐性がはるかに高く、高速な最近傍探索による候補生成にそのまま使えるコンパクトな埋め込みベクトルが得られます。
- **短所**：純粋な行列分解は豊富なサイド情報（コンテキスト、時間帯、ユーザー属性、アイテムテキストなど）を自然に組み込めません。**Factorization Machines（FM）**や**ツータワーニューラルモデル**は、任意のサイド特徴量を扱えるようにMFを拡張したものです。

## 参考文献

- Koren, Y., Bell, R., & Volinsky, C. (2009). [Matrix Factorization Techniques for Recommender Systems](https://doi.org/10.1109/MC.2009.263). *IEEE Computer*, 42(8), 30–37.
- Hu, Y., Koren, Y., & Volinsky, C. (2008). [Collaborative Filtering for Implicit Feedback Datasets](https://doi.org/10.1109/ICDM.2008.22). *IEEE ICDM 2008*.
- Rendle, S., Freudenthaler, C., Gantner, Z., & Schmidt-Thieme, L. (2009). [BPR: Bayesian Personalized Ranking from Implicit Feedback](https://arxiv.org/abs/1205.2618). *UAI 2009*.
