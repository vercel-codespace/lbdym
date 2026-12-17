---
sidebar_position: 1
---

# 엔드투엔드 구현 가이드

프로덕션 추천 시스템 구축은 처음부터 딥러닝으로 시작하는 경우가 드뭅니다. 성공적인 팀들은 **측정 가능한 단계별 접근**으로 아키텍처를 진화시킵니다. 초기에 안정적인 베이스라인을 빠르게 배포하고, 데이터 규모와 A/B 테스트 개선 폭이 추가 복잡도를 정당화할 때만 각 단계를 고도화합니다.

## 0단계: 목표 정의 및 데이터 계측

모델 코드를 단 한 줄도 작성하기 전에 깔끔한 이벤트 트래킹과 북극성(North-Star) 비즈니스 지표를 확립해야 합니다.

### 1. 명확한 지표 정의

- **북극성 지표 (North-Star Metric)**: 핵심 비즈니스 성과(예: 이커머스의 사용자당 GMV, 동영상의 일간 활성 시청 시간, 콘텐츠 피드의 7일 리텐션).
- **온라인 프록시 지표 (Proxy Online Metrics)**: A/B 테스트에서 빠르게 반응하는 선행 지표(CTR, CVR, 완주율, 체류 시간).
- **가드레일 지표 (Guardrail Metrics)**: 지연 시간(`P99 < 150 ms`), 빈 응답률, 숨기기/신고 비율, 카탈로그 커버리지.

### 2. 노출(Impression)과 행동(Action) 모두 로깅하기

초보자가 가장 흔히 저지르는 실수는 클릭만 로깅하는 것입니다. **노출 로그**(무엇을, 어떤 순서로, 어떤 모델 버전이 보여주었는지)가 없으면 정확한 부정 샘플을 생성할 수 없고 CTR도 올바르게 측정할 수 없습니다.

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

노출 로그와 행동 로그(`click`, `dwell_ms`, `add_to_cart`, `purchase`, `skip`)를 `(request_id, user_id, item_id)` 기준으로 조인하여 편향 없는 학습 데이터셋을 구축합니다.

## 1단계: 빠르고 안정적인 MVP 출시 (1–3주차)

목표: 엔드투엔드 서빙 파이프라인, A/B 테스트 프레임워크 구축, 그리고 무작위/최신순 정렬 대비 측정 가능한 성과 향상.

```text
사용자 요청 ──► API 게이트웨이 ──► 추천 서비스 (Rec Service)
                                    ├── 리콜: 인기 아이템 + ItemCF (Redis)
                                    ├── 필터: 기노출 / 품절 제거 (Redis)
                                    └── 랭킹: 가중 휴리스틱 / LightGBM
```

1. **오프라인 배치 작업 (일간/시간별)**:
   - 카테고리/지역별 트렌딩·인기 아이템 계산(콜드 스타트 사용자용 폴백).
   - **ItemCF** 유사도 리스트(`item_id -> 상위 100개 유사 아이템`)를 계산해 Redis에 적재.
2. **온라인 서비스**:
   - Redis에서 사용자의 최근 상호작용 아이템 20개를 조회.
   - 유사 아이템을 조회해 점수를 집계하고, 이미 본 아이템을 필터링한 뒤 간단한 카테고리 다양성 규칙을 적용.
3. **A/B 테스트**:
   - `user_id + experiment_salt`를 결정론적으로 해싱하여 대조군(Control)과 실험군(Treatment) 버킷으로 분할.
   - **A/A 테스트**(동일한 두 변형 간의 지표 차이가 ~0%에 수렴하는지 확인)로 로깅 정확도를 검증.

## 2단계: 다중 채널 리콜 및 ML 랭킹 (1–3개월차)

상호작용 로그가 충분히 누적되면(수백만 건 이상) 리콜과 랭킹을 각각 고도화합니다.

### 1. 다중 채널 리트리벌

상호 보완적인 리콜 채널을 병렬로 실행합니다(각 채널당 100–300개 반환).

- **협업 리콜**: ItemCF / Swing / ALS 임베딩.
- **신경망 리콜**: FAISS 또는 Milvus에 인덱싱된 투타워 모델(ANN 검색).
- **콘텐츠 및 최신성 리콜**: 콜드 스타트를 위한 태그/카테고리 매칭 및 최근 급상승 아이템.

### 2. 피처 스토어 및 랭킹 서비스

오프라인 학습과 온라인 서빙 간 피처 일관성을 유지해야 합니다(**학습–서빙 편향(training–serving skew)**은 추천 정확도를 조용히 망치는 1순위 원인입니다).

| 피처 그룹 | 예시 | 일반적 저장소 | 갱신 주기 |
| --- | --- | --- | --- |
| **사용자 프로필** | 연령대, 활성도 등급, 선호 카테고리 | Redis / DynamoDB | 일간 / 시간별 |
| **실시간 행동** | 최근 클릭 아이템 ID 50개, 최근 건너뛰기 | Redis / Flink 상태 | 초 단위 |
| **아이템 피처** | 가격, 카테고리, 최근 7일 CTR, 임베딩 | Redis / Feature Store | 분 / 시간별 |
| **컨텍스트 피처** | 기기, OS, 시간대, 네트워크 | 요청 페이로드 | 요청별 |

정밀 랭킹은 먼저 **LightGBM / XGBoost**(빠른 학습, 강력한 테이블 데이터 베이스라인)로 시작한 뒤, 희소 ID 카디널리티와 시퀀스 신호가 커지면 **DeepFM / DCN-v2 / DIN**으로 전환합니다.

### 최소 온라인 서빙 골격 (Python)

```python
async def recommend(user_id: str, scene: str, top_k: int = 20) -> list[str]:
    # 1. 실시간 사용자 상태 및 이력 조회
    user_ctx = await feature_store.get_user_features(user_id)
    seen_items = await feature_store.get_seen_items(user_id)

    # 2. 다중 채널 병렬 리콜
    candidates = await merge_recall_channels(
        item_cf_recall(user_ctx["recent_clicks"], limit=150),
        two_tower_ann_recall(user_ctx["embedding"], limit=150),
        fresh_content_recall(user_ctx["preferred_tags"], limit=50),
    )

    # 3. 유효하지 않거나 이미 본/노출 불가 아이템 필터링
    valid_candidates = [
        item for item in candidates
        if item.id not in seen_items and item.is_available
    ]

    # 4. 정밀 랭킹 (배치 모델 추론)
    features = await feature_store.build_ranking_features(user_ctx, valid_candidates)
    preds = await ranking_model.predict_batch(features)  # pCTR, pCVR 등 반환

    # 5. 비즈니스 점수 융합 + 다양성 리랭킹
    scored = [
        (item, fuse_score(pred))
        for item, pred in zip(valid_candidates, preds)
    ]
    return rerank_with_mmr_and_rules(scored, top_k=top_k)
```

## 3단계: 실시간 스트리밍 및 지속적 반복 개선

대규모 트래픽 단계에서는 일간 배치 파이프라인에서 준실시간(near-real-time) 피드백 루프로 전환합니다.

- **스트리밍 피처 파이프라인** (Kafka → Flink → Redis): 수 초 이내에 사용자 행동 시퀀스와 아이템 클릭 카운터를 갱신합니다.
- **온라인 / 증분 학습**: 시간별(또는 실시간)로 랭킹 모델 가중치를 갱신하여 속보성 트렌드와 타임세일을 포착합니다.
- **멀티태스크 및 리스트 단위 최적화**: 단일 태스크 CTR에서 MMoE/PLE 멀티태스크 랭킹과 컨텍스트 인식 리랭킹으로 업그레이드합니다.

## 프로덕션에서 흔히 겪는 함정

- **학습–서빙 편향 (Training–Serving Skew)**: 가능하면 항상 서빙 시점의 온라인 피처 스냅샷을 로깅하고, 그 로깅된 피처로 직접 모델을 학습하세요.
- **데이터 누수 (Data Leakage)**: 미래 통계(예: 테스트 기간까지 포함해 계산한 최근 30일 아이템 CTR)를 학습 피처로 절대 사용하지 말고, 항상 엄격한 시간 윈도우 기반 시점 일치 조인(point-in-time join)을 사용하세요.
- **피드백 루프 및 인기도 쏠림**: 신규 아이템과 롱테일 아이템을 위해 전체 트래픽의 2%–5%를 전용 탐색(exploration) 슬라이스로 확보해 두세요.

## 참고 문헌

- Covington, P., Adams, J., & Sargin, E. (2016). [Deep Neural Networks for YouTube Recommendations](https://doi.org/10.1145/2959100.2959190). *ACM RecSys 2016*.
- Kohavi, R., Tang, D., & Xu, Y. (2020). *Trustworthy Online Controlled Experiments: A Practical Guide to A/B Testing*. Cambridge University Press.
