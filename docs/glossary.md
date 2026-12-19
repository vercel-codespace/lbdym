---
sidebar_position: 6
---

# Glossary of Terms

## First terms to know

Use [Alice’s shopping exercise](./first-recommendations) to try these ideas.

| Term | Meaning in the shop |
| --- | --- |
| User | The person receiving suggestions, here Alice. |
| Item and catalog | One product, such as a GPS watch, is an item. All the products together form the catalog. |
| Interaction | An action involving an item, like Alice clicking on trail socks. |
| Feature | A fact used to make a prediction, such as a shoe’s category or price. |
| Candidate | An item under consideration. The watch is one of four candidates. |
| Score | A number used to order candidates. The gel earns 3 points from shared clicks. |
| Top-K | The first K items in order. With no bonus, the Top-2 are the gel and the watch. |
| Model and training | A model predicts outcomes such as clicks. Training uses past examples to learn how much each clue matters. |

## Pipeline & Serving Architecture

- **Retrieval (Recall / Candidate Generation)**: The first stage of a recommendation funnel that rapidly narrows millions of catalog items down to a few hundred relevant candidates under strict latency budgets. See [Two-Tower Retrieval](./deep-learning/two-tower-retrieval).
- **Coarse Ranking (Pre-Ranking)**: An optional lightweight stage between retrieval and fine ranking that prunes multi-channel recall results (e.g., 2,000 → 200) using fast models before invoking heavy neural networks.
- **Fine ranking** uses detailed information about each candidate and the user to estimate outcomes such as [the chance of a click](./deep-learning/ctr-ranking) or expected watch time.
- **Re-ranking**: The final stage that optimizes the **entire output list** jointly rather than scoring items independently—applying diversity (MMR/DPP), deduplication, author/category scattering, and business rules. See [Cold Start & Re-ranking](./evaluation-and-serving/cold-start-and-reranking).
- **ANN (Approximate Nearest Neighbor)**: Vector search algorithms (such as **HNSW** and **IVF-PQ**, implemented in FAISS or Milvus) that find nearly closest item embeddings in milliseconds without scanning every item in the catalog.
- **Feature Store**: A centralized storage and serving layer (often combining offline warehouses with low-latency online stores like Redis) that serves consistent user, item, and real-time features to both training jobs and online inference.
- **Training–Serving Skew**: A discrepancy between how features are computed during offline model training versus online serving, often causing severe offline-to-online metric drops.
- **Point-in-Time Join**: Joining historical features onto a training event using only feature values that existed *strictly before* the event's timestamp, preventing data leakage.

## Data, Feedback & Biases

- **Explicit Feedback**: Direct user ratings or preferences (e.g., 1–5 stars, thumbs up/down). High clarity, but very sparse.
- **Implicit Feedback**: Passive behavioral signals (clicks, views, dwell time, add-to-cart, purchases, skips). Abundant, but noisy—absence of a click does not always imply dislike.
- **Impression** means an item appeared on screen at a particular position. Alice might scroll past it without noticing, so a missing click is weak evidence of dislike.
- **Hard Negative**: A negative training example that looks superficially similar to positive items (e.g., an item the user saw but ignored, or an item from the same category) and forces the model to learn sharper decision boundaries.
- **In-Batch Negatives**: A training technique for Two-Tower models where positive items from other users in the same mini-batch are reused as negative samples, avoiding expensive softmax computation over the full catalog.
- **LogQ Correction**: Subtracting `log(P(item))` from training logits during in-batch negative sampling to prevent popular items from being over-penalized as negatives.
- **Data Sparsity**: The condition in which users interact with only a tiny fraction of all available items (often >99.9% empty interaction matrices), making direct overlap rare.
- **Cold Start**: The challenge of making good recommendations for brand-new users (no history) or brand-new items (no interactions yet). See [Cold Start & Re-ranking](./evaluation-and-serving/cold-start-and-reranking).
- **Exposure Bias**: A feedback bias caused by only observing user reactions to items that the previous production recommender decided to show.
- **Sample Selection Bias (SSB)**: Distribution mismatch between training and serving—for example, training a CVR model only on clicked items while serving it across all impressed items.
- **Duration Bias**: In video feeds, the tendency of raw watch-time models to systematically favor longer videos over shorter, higher-engagement ones.
- **Data / Feature Leakage**: Accidentally including future information (signals recorded after the target event) in training features, producing inflated offline metrics that collapse in production.

## Algorithms & Modeling Concepts

- **Collaborative Filtering (CF)**: Predicting preferences from user–item interaction patterns alone, without item metadata. Includes **UserCF** (similar users) and **ItemCF** (similar items). See [Collaborative Filtering](./fundamentals/collaborative-filtering).
- **IUF (Inverse User Frequency)**: A weighting penalty (`1 / log(1 + |H(u)|)`) that down-weights hyper-active users so their noisy clicks do not distort item similarity scores.
- **Embedding (Latent Factor)**: A dense, low-dimensional numerical vector representing a user, item, or categorical feature so semantically or behaviorally similar entities lie close together in vector space.
- **Matrix Factorization (MF)**: Factorizing a sparse user–item interaction matrix into low-rank user and item embedding matrices via **SGD**, **ALS** (Alternating Least Squares), or **BPR** (Bayesian Personalized Ranking). See [Matrix Factorization](./fundamentals/matrix-factorization).
- **Two-Tower (Dual Encoder)**: A neural retrieval model with separate User and Item sub-networks that interact only via a final dot product or cosine similarity, enabling offline ANN indexing.
- **Feature Crossing**: Combining two or more features (e.g., `device × hour × category`) to capture nonlinear interaction signals. Automated by models like **FM**, **DeepFM**, and **DCN**.
- **Target Attention (DIN)**: Computing dynamic attention weights over a user's historical behavior sequence conditioned on the current candidate item so only relevant past actions activate. See [Sequential Recommendation](./deep-learning/sequential-recommendation).
- **Multi-Task Learning (MTL)**: Training one network to predict multiple objectives simultaneously (e.g., `pCTR`, `pCVR`, `pLike`, watch time) using architectures like **MMoE**, **PLE**, or **ESMM**.
- **Contextual Bandit**: Online learning algorithms (such as **LinUCB** and **Thompson Sampling**) that balance *exploitation* (showing known winners) with *exploration* (testing uncertain/new items) conditioned on user context.
- **MMR (Maximal Marginal Relevance)**: A greedy re-ranking algorithm that selects the next item by balancing relevance to the user against similarity (redundancy) with already selected items.
- **DPP (Determinantal Point Process)**: A probabilistic model that uses kernel matrix determinants to select a subset of items that are simultaneously high-quality and globally diverse.
- **D2Q (Duration-Deconfounded Quantile)**: Debiasing video watch-time prediction by bucketing videos by length and predicting within-bucket watch-time quantiles instead of raw seconds.

## Metrics & Business KPIs

- **CTR (Click-Through Rate)**: `Clicks / Impressions`. Measures how often shown items attract clicks.
- **CVR (Conversion Rate)**: `Conversions / Clicks`. Measures how often clicked items lead to a purchase or target action.
- **CTCVR (Click-Through & Conversion Rate)**: `Conversions / Impressions = CTR × CVR`. End-to-end conversion rate from impression to purchase.
- **GMV (Gross Merchandise Value)**: Total sales dollar value transacted through an e-commerce platform over a period.
- **eCPM (Effective Cost Per Mille)**: Expected revenue per 1,000 ad impressions (`eCPM = pCTR × bid × 1000` for CPC ads).
- **Dwell Time**: How long a user spends reading an article, viewing a page, or watching a video after clicking or swiping to it.
- **Completion Rate**: Percentage of video plays watched to completion (or above a threshold such as 90%).
- **Precision@K / Recall@K**: Top-K offline accuracy metrics—Precision@K measures the share of recommended items that are relevant; Recall@K measures the share of all relevant items captured in the Top-K list. See [Evaluation Metrics](./evaluation-and-serving/evaluation-metrics).
- **NDCG@K (Normalized Discounted Cumulative Gain)**: Position-aware ranking metric that rewards placing highly relevant items near the top of a Top-K list.
- **MRR (Mean Reciprocal Rank)**: Average of `1 / rank` of the *first* relevant item across users.
- **AUC** measures how often a clicked item outranks an unclicked one among displayed items, giving half credit for ties. **GAUC** computes AUC for each group, often one per user, then averages the results.
- **Log loss (binary cross-entropy)** measures the cost of prediction errors. Confident mistakes cost more. Lower is better.
- **Catalog Coverage & ILD**: Beyond-accuracy ecosystem metrics measuring what fraction of catalog items receive impressions (**Coverage**) and how varied items are within a single recommendation list (**Intra-List Diversity**).
- **A/B Test & A/A Test**: Randomized online experiments comparing a treatment algorithm against a control baseline on live traffic (**A/B**), or comparing two identical variants to validate traffic splitting and logging accuracy (**A/A**).
