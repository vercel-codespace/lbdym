---
sidebar_position: 1
slug: /intro
---

# 추천 알고리즘 개요

추천 시스템은 특정 컨텍스트에서 어떤 아이템(상품, 기사, 동영상, 음악 또는 사용자 연결)이 특정 사용자에게 가장 관련성이 높은지 예측합니다. 현대 프로덕션 추천 시스템은 단일 거대 모델에 의존하기보다, 수백만 개 이상의 후보 아이템 사이에서 관련성, 지연 시간(latency), 다양성의 균형을 맞추기 위해 **다단계 퍼널 아키텍처(Multi-Stage Funnel Architecture)**를 사용합니다.

## 다단계 파이프라인

엄격한 지연 시간 예산(일반적으로 엔드투엔드 50–200 ms) 내에서 사용자 요청을 처리할 때, 수백만 개 카탈로그의 모든 아이템을 무거운 신경망으로 점수를 매기는 것은 현실적으로 불가능합니다. 대신 시스템은 단계적으로 후보군을 좁혀 나갑니다.

```text
전체 아이템 카탈로그 (10^6 - 10^8 아이템)
        │
        ▼
┌─────────────────────────────────────────┐
│ 1. 리트리벌 / 리콜 (10^2 - 10^3)         │  고속 후보군 생성 (CF, 투타워 + ANN, 규칙)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 2. 1차 랭킹 (선택 사항, ~10^2)           │  경량 모델로 다중 채널 후보 빠르게 필터링
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 3. 정밀 랭킹 (~10 - 50)                 │  풍부한 피처 교차 / 시퀀스 모델 (DeepFM, DCN, DIN)
└─────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────┐
│ 4. 리랭킹 (최종 노출 Top-K)              │  다양성 (MMR/DPP), 비즈니스 규칙, 중복 제거, 노출 제어
└─────────────────────────────────────────┘
```

### 단계별 핵심 역할

| 단계 | 목표 | 일반적 후보 규모 | 주요 알고리즘 |
| --- | --- | --- | --- |
| **리트리벌 (Retrieval / Recall)** | 매우 낮은 지연 시간으로 관련 아이템의 커버리지 극대화 | 수백만 → 수백 | ItemCF, Swing, 행렬 분해, 투타워 + ANN |
| **1차 랭킹 (Coarse Ranking)** | 다중 채널 리콜 결과를 저비용으로 필터링 | 수천 → 수백 | 로지스틱 회귀, 경량 MLP, 지식 증류 모델 |
| **정밀 랭킹 (Fine Ranking)** | 구체적인 참여 목표(CTR, CVR, 시청 시간)를 정확히 예측 | 수백 → 수십 | FM, Wide & Deep, DeepFM, DCN, DIN, 멀티태스크(MMoE) |
| **리랭킹 (Re-ranking)** | 개별 점수가 아닌 전체 리스트 단위의 사용자 경험 최적화 | 수십 → 최종 Top-K | MMR, DPP, Listwise Transformer, 비즈니스 제약 조건 |

## 명시적 피드백 vs. 암시적 피드백

추천 모델은 크게 두 가지 유형의 사용자 신호로부터 선호도를 학습합니다.

- **명시적 피드백(Explicit Feedback)**: 1–5점 별점, 좋아요/싫어요, 리뷰 등 사용자가 선호를 직접 표현한 데이터입니다. 신호의 명확성은 높지만, 대부분의 사용자가 적극적으로 평점을 남기지 않기 때문에 데이터가 매우 희소합니다.
- **암시적 피드백(Implicit Feedback)**: 클릭, 조회, 체류 시간, 장바구니 담기, 구매, 건너뛰기 같은 행동 로그입니다. 데이터양이 풍부하고 실제 행동을 잘 반영하지만 노이즈가 많습니다(클릭하지 않았다고 반드시 싫어하는 것은 아니며, 클릭도 실수일 수 있습니다).

현대 대규모 추천 시스템은 주로 **암시적 피드백**을 기반으로 하며, 멀티태스크 학습(Multi-Task Learning)을 통해 클릭, 완주, 좋아요, 구매 등 여러 목표를 함께 최적화하는 경우가 많습니다.

## 문서 로드맵

- **엔드투엔드 직관**: [추천 요청의 처리 과정](./request-walkthrough) — 구체적인 수치와 함께 실제 사용자 요청 1건이 모든 단계를 거치는 과정을 추적합니다.
- **기초 알고리즘**: [협업 필터링](./fundamentals/collaborative-filtering), [콘텐츠 기반 필터링](./fundamentals/content-based), [행렬 분해](./fundamentals/matrix-factorization).
- **딥러닝 모델**: [투타워 리트리벌](./deep-learning/two-tower-retrieval), [CTR 및 피처 교차 랭킹](./deep-learning/ctr-ranking), [시퀀셜 추천](./deep-learning/sequential-recommendation).
- **평가 및 프로덕션**: [평가 지표](./evaluation-and-serving/evaluation-metrics), [콜드 스타트 및 리랭킹](./evaluation-and-serving/cold-start-and-reranking), [피처 엔지니어링 및 샘플링](./evaluation-and-serving/feature-engineering-and-data), [온라인 서빙 및 ANN 검색](./evaluation-and-serving/serving-architecture-and-ann), [편향 및 트러블슈팅 플레이북](./evaluation-and-serving/debugging-and-biases).
- **실전 튜토리얼**: [엔드투엔드 구현 가이드](./practical-tutorials/end-to-end-implementation), [이커머스 추천](./practical-tutorials/ecommerce-recommendation), [숏폼 동영상 피드](./practical-tutorials/short-video-feed), [뉴스 및 소셜 피드](./practical-tutorials/news-and-social-feed), [핸즈온 실습: 미니 다단계 추천 시스템](./practical-tutorials/hands-on-mini-recsys).
- **용어집**: [추천 시스템 용어집](./glossary).
- **참고 문헌**: [심화 학습 및 논문 색인](./references).

## 참고 문헌

- Ricci, F., Rokach, L., & Shapira, B. (Eds.). *Recommender Systems Handbook*. Springer.
- Aggarwal, C. C. (2016). *Recommender Systems: The Textbook*. Springer.
- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
