---
sidebar_position: 4
---

# News & Social Feeds

News aggregators (such as Google News or Toutiao) and social feeds (such as X, LinkedIn, or Reddit) combine **extreme time sensitivity**, **rich textual/social context**, and **strict editorial/diversity requirements**.

## Unique Characteristics of News & Social Feeds

1. **Short Item Half-Life**: A breaking news story or trending post peaks within hours and becomes stale within 24–48 hours. Collaborative ID embeddings alone cannot converge fast enough before the article expires.
2. **Social Graph Signals**: In social networks, *who* posted, liked, or reposted an item is often just as predictive as the content itself.
3. **Clickbait & Filter Bubble Risks**: Pure CTR optimization rewards sensational headlines and polarizes feeds, hurting long-term user trust and retention.

## Practical System Design

### 1. Hybrid Recall Combining Freshness, Content & Social Graph

| Recall Channel | Mechanism | Role in the Feed |
| --- | --- | --- |
| **Content / Semantic Recall** | Pretrained text encoder (title + body + entity tags) → ANN search | Immediately serves brand-new articles with zero clicks |
| **Social / Follow Graph Recall** | Posts from followed authors + 2-hop friend engagements | High-trust social relevance |
| **Breaking / Local Trending** | Time-decayed velocity score per region & topic | Ensures users never miss major breaking news |
| **Collaborative Recall** | Recent-window ItemCF / Two-Tower (last 24–72h interactions) | Captures cross-topic interest patterns |

### 2. Time-Decay Scoring & Freshness Features

Always include explicit item age features (`age_hours`, `log(1 + age_minutes)`) inside the ranking model **and** apply controlled recency decay at scoring time:

```text
freshness_factor(age) = 1 / (1 + age_hours / half_life)^p
```

- Breaking news uses a short `half_life` (e.g., 4–12 hours).
- Evergreen essays or technical posts use a longer `half_life` (e.g., 3–7 days).

### 3. Fighting Clickbait with Dwell-Time & Quality Signals

Instead of optimizing raw click probability (`pCTR`), combine clicks with **meaningful consumption** signals:

- **Effective Click (Long Dwell)**: Define a positive label only when `click = 1 AND dwell_time > threshold` (adjusted by article word count).
- **Engagement Quality**: Predict `pBookmark`, `pShare`, `pComment`, and penalize `pBounce` (clicked and backed out within 3 seconds).
- **Source Authority Score**: Incorporate publisher reliability and content quality classifiers to demote low-quality farms.

### 4. Contextual Bandits for Fresh News Exploration

For breaking articles with few impressions, **Contextual Bandits** (such as LinUCB or Thompson Sampling) dynamically balance exploiting known high-CTR stories with exploring newly published articles for specific user segments—rapidly promoting winners within minutes of publication.

### 5. Story Clustering & Feed Diversity

When a major event occurs, 30 publishers release nearly identical articles. Before final rendering:

- **Near-Duplicate Story Clustering**: Group articles with high semantic embedding similarity into a single event cluster and show only the highest-quality representative (or a collapsed "Full Coverage" card).
- **Topic & Perspective Diversity**: Apply **MMR** or sliding-window topic caps so a user's top 10 feed slots span multiple interests (e.g., Tech, Finance, Sports, Local News) instead of repeating one topic.

## References

- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). *WWW 2010*.
- Wu, C., Wu, F., An, M., et al. (2019). [NPA: Neural News Recommendation with Personalized Attention](https://arxiv.org/abs/1907.05559). *KDD 2019*.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://doi.org/10.1145/290941.291025). *ACM SIGIR 1998*.
