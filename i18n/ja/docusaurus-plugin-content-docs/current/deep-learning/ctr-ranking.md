---
sidebar_position: 2
---

# CTR予測と特徴量交差ランキング

候補生成によって数百万件のアイテムが数百件の候補に絞り込まれると、**精密ランキング（Fine Ranking）**ステージでは豊富なユーザー特徴量・アイテム特徴量・コンテキスト特徴量を用いて、クリック率（**CTR**）、コンバージョン率（**CVR**）、期待視聴時間といった正確なエンゲージメント確率を予測します。

## なぜ特徴量交差が重要なのか

表形式の推薦データでは、ほとんどの特徴量が高カーディナリティな疎カテゴリ変数（`user_id`、`item_id`、`category`、`city`、`hour_of_day` など）です。単一の特徴量だけでは予測力が弱く、真に強いシグナルを持つのは**特徴量の組み合わせ（交差 / Crosses）**です（例：`device=mobile AND hour=22 AND category=short_video`）。

## ランキングモデルの進化

### 1. ロジスティック回帰（LR）と手動特徴量交差

疎なOne-Hot特徴量上の線形モデルは高速で解釈性に優れますが、ペアワイズ交差を作るために煩雑な手動特徴量エンジニアリングが必要であり、学習時に出現しなかった特徴量の組み合わせに汎化できません。

### 2. Factorization Machines（FM）

FMは各特徴量 `i` に密な埋め込みベクトル `v_i ∈ R^k` を割り当てることで、すべての2次特徴量相互作用を自動的にモデリングします。

```text
y_hat = w_0 + Σ_i w_i · x_i + Σ_i Σ_{j > i} dot(v_i, v_j) · x_i · x_j
```

2つの特徴量が学習データ内で一度も共起していなくても、学習済みの埋め込みベクトルを通じてその相互作用を推定できます。さらに、ペアワイズの総和は式変形により `O(k · n^2)` ではなく **`O(k · n)`** の計算量で評価できます。

### 3. Wide & Deep

Google Playによって提案された **Wide & Deep** は、次の2つのコンポーネントを同時に学習します。

- **Wide（記憶 / Memorization）**：生の特徴量と手動で設計した交差特徴量上の線形モデル。具体的な共起ルールを記憶します。
- **Deep（汎化 / Generalization）**：埋め込み層とMLPにより、未観測の特徴量の組み合わせへ汎化します。

```text
p(click | x) = σ( W_wide^T [x, cross(x)] + W_deep^T a^(L) + b )
```

### 4. DeepFM

**DeepFM** は、手動設計が必要だったWide部分を **FM層** に置き換え、Deep側のMLPと**完全に同じ特徴量埋め込みを共有**します。これにより、手動での交差設計を不要にしながら、低次（2次）および高次の非線形相互作用をエンドツーエンドで捉えられます。

### 5. Deep & Cross Network（DCN / DCN-v2）

標準的なMLPは乗法的な特徴量交差（`x_1 · x_2 · x_3`）の学習が驚くほど非効率です。**DCN** は、Deep MLPと並列に明示的な **Cross層（Cross Layers）** を導入します。

```text
x_{l+1} = x_0 ⊙ (W_l · x_l + b_l) + x_l
```

層を1つ重ねるごとに特徴量相互作用の多項式次数が1ずつ増加し、少ないパラメータのオーバーヘッドで有界次数の明示的な特徴量交差を実現します。

## モデル比較

| モデル | 記憶 / 低次相互作用 | 高次相互作用 | 手動交差の要否 |
| --- | --- | --- | --- |
| **LR** | 線形 + 手動交差 | なし | 必要 |
| **FM** | 自動2次交差 | なし | 不要 |
| **Wide & Deep** | Wide線形 + 交差 | 暗黙的（MLP） | 必要（Wide側） |
| **DeepFM** | 自動2次交差（FM） | 暗黙的（MLP） | 不要 |
| **DCN-v2** | 明示的な有界次数交差 | 暗黙的（MLP）+ 明示的 | 不要 |

## マルチタスク学習（MMoE と PLE）

実際のプラットフォームではCTRのみを最適化することは稀です（釣りタイトルはクリックを稼いでも満足度につながりません）。現代のランキングシステムでは、**MMoE（Multi-gate Mixture-of-Experts）**や **PLE（Progressive Layered Extraction）** のようなアーキテクチャを用い、相反するタスク間の負の転移（Negative Transfer）を防ぎつつ表現を共有することで、`pCTR`、`pCVR`、`pLike`、`E[WatchTime]` など複数の目的を同時に予測します。最終的なランキングでは、これらの予測値を次のようなビジネススコアに統合します。

```text
final_score = pCTR^α · (1 + β · E[WatchTime]) · (1 + γ · pLike)
```

## 参考文献

- Rendle, S. (2010). [Factorization Machines](https://doi.org/10.1109/ICDM.2010.127). *IEEE ICDM 2010*.
- Cheng, H.-T., Koc, L., Harmsen, J., et al. (2016). [Wide & Deep Learning for Recommender Systems](https://arxiv.org/abs/1606.07792). *DLRS @ RecSys 2016*.
- Guo, H., Tang, R., Ye, Y., Li, Z., & He, X. (2017). [DeepFM: A Factorization-Machine based Neural Network for CTR Prediction](https://arxiv.org/abs/1703.04247). *IJCAI 2017*.
- Wang, R., Fu, B., Fu, G., & Wang, M. (2017). [Deep & Cross Network for Ad Click Predictions (DCN)](https://arxiv.org/abs/1708.05123). *ADKDD 2017*.
- Wang, R., Shivanna, R., Cheng, D. Z., et al. (2021). [DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems](https://arxiv.org/abs/2008.13535). *WWW 2021*.
- Ma, J., Zhao, Z., Yi, X., et al. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts (MMoE)](https://doi.org/10.1145/3219819.3220007). *KDD 2018*.
- Tang, H., Liu, J., Zhao, M., & Gong, X. (2020). [Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations](https://doi.org/10.1145/3383313.3412236). *ACM RecSys 2020*.
