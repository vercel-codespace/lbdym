---
sidebar_position: 1
slug: /intro
sidebar_label: Start here
---

# What is a recommendation system?

Alice opens a sports shop's app. She hasn't typed anything into the search box, yet the first row already suggests a GPS watch. How did it get there?

A **recommendation system** (or **RecSys**) chooses what to suggest and in what order. A music app uses one to queue the next song. A shop uses one to fill the two spaces under “You might like.”

You can [pick two products for Alice yourself](./first-recommendations). All you need is addition.

## What does the shop know?

In a recommender, the person getting suggestions is the **user**. Each thing the shop could suggest is an **item**. All the items together form the **catalog**.

Alice clicked on Pro running shoes and trail socks. Each click is an **interaction** between a user and an item. What can we learn from it?

| What happened | What the shop can infer |
| --- | --- |
| Alice gave the socks five stars. | She directly expressed a preference. This is **explicit feedback**. |
| Alice clicked on the shoes. | She might like them, or she might just be checking the price. This is **implicit feedback**. |
| Alice never clicked on the watch. | Did she even see it? A missing click alone tells us very little. |

The situation also matters. Alice might be shopping for a gift today. A recommendation is a guess about what would be useful **right now**.

## Why a watch?

Imagine three ways to fill the same two spaces.

| Rule | What it might suggest | Why |
| --- | --- | --- |
| Show what's popular | A yoga mat | Lots of shoppers clicked it this week. |
| Match product details | Lite running shoes | They share a category with the Pro shoes Alice clicked. |
| Look for shared interests | A GPS watch | Other shoppers who clicked the same shoes and socks also clicked the watch. |

The first rule gives everyone the same suggestions. It's a useful **baseline**, a simple approach to compare against. It also works when we know nothing about a new visitor, a problem called [cold start](./evaluation-and-serving/cold-start-and-reranking).

The next two rules **personalize** the list for Alice. Matching item details is called [content-based filtering](./fundamentals/content-based). Using patterns in people's actions is called [collaborative filtering](./fundamentals/collaborative-filtering). A shop can combine both.

## How does the shop decide what to show?

1. **Retrieval** finds a short list of possibilities, called **candidates**. The watch makes the list because of those shared clicks.
2. **Ranking** gives each candidate a score and puts higher scores first. The shop's goal matters. A product people click out of curiosity may rank lower if the goal is purchases.
3. **Re-ranking** considers the whole list. If both top spots went to nearly identical shoes, the shop might swap one for the watch to offer more variety.

After the shop displays the list, Alice's actions can inform future suggestions. There's a catch. If the shop always shows shoes, Alice has many more chances to click shoes than watches. That can make the shop more and more confident in a guess it never really tested.

## Where to go next

1. [Make your first recommendations](./first-recommendations) by counting clicks. Change one rule and see which product gets the second spot.
2. [Follow a request through a bigger shop](./request-walkthrough) to see how two million products become five.
3. [Check the results](./evaluation-and-serving/evaluation-metrics) using what Alice clicked the following week.

If you know a little Python, try the [runnable lab](./practical-tutorials/hands-on-mini-recsys). You can look up unfamiliar terms in the [glossary](./glossary).

<details>
<summary>Explore the technical guides</summary>

- **Learning from past interactions** · [Matrix factorization](./fundamentals/matrix-factorization), [two-tower retrieval](./deep-learning/two-tower-retrieval), [click prediction](./deep-learning/ctr-ranking) and [sequential recommendation](./deep-learning/sequential-recommendation)
- **Running a service** · [Training data](./evaluation-and-serving/feature-engineering-and-data), [fast retrieval](./evaluation-and-serving/serving-architecture-and-ann), [biases and troubleshooting](./evaluation-and-serving/debugging-and-biases)
- **Building a system** · [Implementation guide](./practical-tutorials/end-to-end-implementation), [e-commerce](./practical-tutorials/ecommerce-recommendation), [short videos](./practical-tutorials/short-video-feed), [news and social feeds](./practical-tutorials/news-and-social-feed)
- **Further reading** · [Papers, books and datasets](./references)

</details>
