---
sidebar_position: 1.5
---

# How a recommendation request works

Alice opens a shopping app. A pack of socks comes **fourth** when the app scores products, yet Alice sees it **second**. Why?

Imagine a larger store than the one in the [first exercise](./first-recommendations). In this store, Alice has only looked at a pair of track shoes, some trail socks and an article about marathon nutrition. The app asks the store to pick five products she hasn't seen yet from a catalog of two million. That's one **recommendation request**.

## How do two million products become five?

The store aims to respond in a tenth of a second (100 milliseconds). In this example, it saves the most expensive calculations for a short list of products called **candidates**. The times below show how long it's been since the app sent the request.

| Elapsed | Step | What happens |
| --- | --- | --- |
| 8 ms | Gather clues | Look up Alice's recent clicks and purchases. |
| 28 ms | Retrieval | Gather 600 suggestions. Removing duplicates, items already seen and out-of-stock products leaves 420 candidates. |
| 40 ms | Coarse ranking | A quick estimate narrows the list to 100. A smaller store could skip this step. |
| 72 ms | Fine ranking | Estimate how likely Alice is to click and buy each of the 100 products. Sort by score. |
| 86 ms | Re-ranking | Choose five items that work well together. |
| 95 ms | Response | Send the ordered list to the app. |

<details>
<summary>Where did the 600 suggestions come from?</summary>

Three searches run at the same time.

- [Item-based collaborative filtering](./fundamentals/collaborative-filtering) finds 200 products people often click alongside the ones Alice clicked.
- A [two-tower model](./deep-learning/two-tower-retrieval) represents Alice's interests and each product as lists of numbers. A fast search finds 250 close matches.
- The store adds 150 popular or new products, including a new energy gel with very few clicks.

If the socks never make it into the 420 candidates, even a perfect ranking model can't put them second. It only gets to score what reaches it.

</details>

## Why do the socks score fourth?

Suppose the store awards one point for a click and four extra points for a purchase after that click. The store chose those weights to give purchases more influence. A **model** uses patterns from past visits to estimate the chances of each outcome.

Here are the six highest scores. Both percentages describe what might happen each time the product appears on screen.

| Product | Brand | Click | Click then buy | Score |
| --- | --- | --- | --- | --- |
| Pro shoes | A | 14% | 3% | 0.260 |
| Lite shoes | A | 13% | 2.8% | 0.242 |
| Road shoes | A | 12% | 2.5% | 0.220 |
| Merino socks | B | 11% | 2.4% | **0.206** |
| GPS watch | C | 9% | 2.2% | 0.178 |
| New energy gel | D | 5% | 1% | 0.090 |

For the socks, **0.11 + 4 × 0.024 = 0.206** points per display on average. The score tells us how to order products. The estimated chance of a purchase is still 2.4%.

<details>
<summary>How do these percentages relate to CTR and CVR?</summary>

Imagine 1,000 similar displays of the socks. The model predicts about 110 clicks and 24 purchases after a click.

- The predicted click-through rate (`pCTR`) is 110 out of 1,000, or 11%.
- The predicted conversion rate **among clicks** (`pCVR`) is 24 out of 110, or about 21.8%.
- The predicted chance of a click followed by a purchase **per display** (`pCTCVR`) is 24 out of 1,000, or 2.4%.

So `pCTCVR = pCTR × pCVR`. The store uses `score = pCTR + 4 × pCTCVR`.

</details>

## Why do the socks appear second?

Taking the five highest scores would put three pairs of shoes from brand A first. **Re-ranking** lets the store consider the products it has already picked.

1. Fill the first three places in score order, skipping brands already picked. That gives **Pro shoes → merino socks → GPS watch**.
2. Reserve fourth place for the highest-scoring new item related to Alice's interests. The **energy gel** fits her recent reading. Giving an unfamiliar product a chance like this is called **exploration**.
3. Fill the last place with the highest remaining score, the **Lite shoes**. The brand limit only applied to the first three places.

The socks moved up because the Lite and Road shoes shared the Pro shoes' brand. The socks still scored 0.206.

## What can the app learn from Alice?

Only the first three products appear on Alice's screen. Each display counts as an **impression**. Alice clicks the socks and buys them two minutes later.

| Product | What the app observed |
| --- | --- |
| Pro shoes and GPS watch | Shown without a click. Alice's reasons are unknown. |
| Merino socks | Shown, clicked and bought. |
| Energy gel and Lite shoes | Sent to the app but never displayed. They don’t count as impressions. |

On the next refresh, the store can use Alice's updated purchase history to hide the socks. Later, it can match displays to clicks and purchases by request and product ID. These examples help train the model to make better estimates on future visits.

To see how products get onto the short list, start with [collaborative filtering](./fundamentals/collaborative-filtering). For more technical detail, explore [training data](./evaluation-and-serving/feature-engineering-and-data), [fast retrieval](./evaluation-and-serving/serving-architecture-and-ann) or the [Python lab](./practical-tutorials/hands-on-mini-recsys).
