---
sidebar_position: 3
---

# Sequential Recommendation

User interests are **dynamic and multi-faceted**: someone browsing headphones in the morning may shop for running shoes in the evening. **Sequential recommendation models** treat a user's recent interaction history as an ordered sequence `[i_1, i_2, ..., i_T]` rather than an unordered bag of items.

## Target Attention: DIN (Deep Interest Network)

A standard pooling layer averages all historical item embeddings into a single fixed-length user vector. This blurs diverse interests: if a user recently viewed laptops, guitars, and coffee beans, averaging all three dilutes the signal when scoring a candidate coffee grinder.

**DIN** solves this by applying **local activation (target attention)** conditioned on the candidate item `v_target`:

```text
u(v_target) = Σ_{j=1..T} a(e_j, v_target) · e_j
```

- Items in the user's history relevant to `v_target` receive high attention weights `a(e_j, v_target)`.
- Irrelevant historical items receive near-zero weight.
- Notably, DIN does **not** force attention weights to sum to 1 (no softmax normalization), preserving the intensity of interest (a user who clicked 10 coffee items has a stronger activation than one who clicked 1).

**DIEN (Deep Interest Evolution Network)** extends DIN by adding a GRU sequence layer with an attentional update gate (AUGRU) to model how interests evolve step by step over time.

## Self-Attention: SASRec & BERT4Rec

Inspired by Transformers in NLP, self-attention architectures capture long-range dependencies across a user's interaction sequence:

- **SASRec (Self-Attentive Sequential Recommendation)**: Uses causal (left-to-right) Transformer blocks to predict the next item `i_{t+1}` from `[i_1, ..., i_t]`. Fast to train and effective for both retrieval and sequential feature extraction.
- **BERT4Rec**: Uses bidirectional self-attention with masked item prediction (cloze objective), allowing context from both before and after a masked position during training.

## Long-Sequence Modeling (SIM / TWIN)

In high-frequency feeds (short video, e-commerce), users accumulate thousands of historical interactions, far beyond what full attention can process within online latency limits. **Search-based Interest Models (SIM)** use a two-step approach:

1. **General Search Unit (GSU)**: Quickly filters a user's long history (e.g., last 10,000 events) down to the top ~50–100 items related to the candidate item (by category match or embedding similarity).
2. **Exact Search Unit (ESU)**: Runs full target attention (like DIN) only over those filtered historical items.

## Practical Tips for Sequence Models

- **Position & Time-Delta Encodings**: Include both relative position and time elapsed (`log(t_now - t_j)`) so the model distinguishes an action 2 minutes ago from one 2 weeks ago.
- **Behavior Type Embeddings**: Distinguish clicks, purchases, skips, and negative feedback within the same sequence.
- **Feature Leakage Prevention**: Always construct training sequences strictly from interactions that occurred **before** the target event timestamp.
