# CH4 RAG Enterprise API

FastAPI + LangChain + PGVector로 만든 RAG 실습 API입니다.

| 실습 | 내용 | 코드 |
|---|---|---|
| 실습 1 | 사내 규정 챗봇 (부서 필터 검색 + 출처 표기 답변) | `src/chatbot/` |
| 실습 2 | 고객 활동 로그 기반 하이브리드 상품 추천 (BM25 + 벡터 + RRF + LLM 리랭킹) | `src/recommend/` |
| 실습 3 | RAGAS 정량 평가 + 회귀 검증 (`vector_only` vs `hybrid_rerank`) | `src/evaluation/` |

---

## 1. 실행 방법

### 사전 준비
- Python 3.13, [uv](https://docs.astral.sh/uv/)
- Docker (PostgreSQL + pgvector)

```powershell
# 1) DB 실행 (pgvector 포함 PostgreSQL)
docker run -d --name rag-pgvector -e POSTGRES_USER=postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=rag_db -p 5432:5432 pgvector/pgvector:pg17

# 2) pgvector 확장 활성화 (최초 1회)
docker exec rag-pgvector psql -U postgres -d rag_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# 3) 패키지 설치
uv sync
```

### `.env` (프로젝트 루트)
```env
OPENAI_API_KEY=sk-...
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/rag_db
LLM_MODEL=gpt-6-luna
REASONING_EFFORT=low
```

### 서버 실행
`shared/`(루트)와 `src/` 아래 모듈을 모두 import하므로 두 경로를 `PYTHONPATH`에 넣습니다.
```powershell
$env:PYTHONPATH = "src;."
uv run uvicorn main:app --reload --port 8000
```
Swagger UI: http://localhost:8000/docs

> `.env`를 바꾼 뒤에는 서버를 **직접 재시작**해야 합니다. `--reload`는 `.py` 변경만 감지합니다.

---

## 2. API

| 실습 | 메서드 | 엔드포인트 | 설명 |
|---|---|---|---|
| 1 | POST | `/v1/chatbot/chunks/preview` | 청킹 크기별 분할 비교 |
| 1 | POST | `/v1/chatbot/documents/index` | 규정 문서 증분 적재 (SHA-256 해시) |
| 1 | POST | `/v1/chatbot/ask` | 부서 필터 검색 + `[1]` 인용 답변 |
| 2 | POST | `/v1/recommend/catalog/sync` | 상품 1,000건 배치 증분 적재 |
| 2 | POST | `/v1/recommend/search/hybrid` | BM25 / 벡터 / RRF 가중치 실험 |
| 2 | POST | `/v1/recommend/personalized` | 활동 로그 → 질의 변환 → 하이브리드 → 리랭킹 추천 |
| 3 | GET | `/v1/evaluations/dataset` | Golden QA 평가셋 조회 |
| 3 | POST | `/v1/evaluations/run` | 파이프라인 1개 RAGAS 평가 + 실패 원인 진단 |
| 3 | POST | `/v1/evaluations/regression` | Baseline vs Improved 회귀 검증 |

**테스트 순서:** 적재 API(`documents/index`, `catalog/sync`)를 먼저 호출해야 검색이 동작합니다.

---

## 3. 추천 파이프라인 (실습 2)

```
고객 요청 + 활동 로그
  → query_rewriter : BM25용 키워드 쿼리 / 벡터용 서술형 쿼리로 이원화
  → hybrid_rrf     : BM25 순위 + PGVector 순위를 RRF로 결합 (점수가 아닌 "등수"로 합산)
  → reranker       : LLM이 후보 스펙을 고객 의도와 대조해 재정렬 + 스펙 압축 + 추천 사유
```

- **BM25**: 모델코드(`16ZD90SP-KR0193`), `RTX4070`, `64GB` 같은 희소 토큰을 정확히 매칭. 토크나이저가 하이픈 모델코드를 전체(`16zd90sp-kr0193`)와 분리 토큰(`16zd90sp`, `kr0193`)으로 함께 색인합니다.
- **벡터**: "출장용 가벼운 노트북" 같은 용도·의미 매칭.
- **RRF**: `score = Σ w / (k + rank)`. 단위가 다른 두 점수를 정규화 없이 합칠 수 있습니다.

---

## 4. 트러블슈팅: 겪은 버그와 수정

### 버그 1. `/chatbot/ask`가 500 에러: LLM 모델 권한 없음

| | 내용 |
|---|---|
| 증상 | Swagger에는 "서버 내부 오류"만 표시 |
| 원인 | `403 - Project does not have access to model gpt-5-mini`. API 키의 OpenAI 프로젝트에 해당 모델 권한이 없음. 키로 사용 가능한 채팅 모델은 `gpt-6-luna`뿐이었음 |
| 수정 | `.env`의 `LLM_MODEL=gpt-6-luna` + **서버 재시작** |

```
수정 전: 검색 성공 → LLM 호출 403 → 전역 예외 핸들러가 500으로 감춤
수정 후: 검색 성공 → LLM 답변 생성 → "코어타임은 10:00~16:00입니다.[1]" + 출처
```
> 교훈: 전역 예외 핸들러가 원인을 숨기므로 500 에러는 **uvicorn 터미널 로그**에서 확인합니다. 수정 후에도 에러가 계속 났는데, `.env` 변경 전에 켠 서버가 그대로 떠 있었기 때문이었습니다.

### 버그 2. `catalog/sync`를 다시 호출해도 1,000건 전부 재임베딩

| | 내용 |
|---|---|
| 증상 | 2차 호출에서도 `newly_inserted_count: 1000` (기대값 0) |
| 원인 | `catalog_loader.py`에서 함수 이름 오타 `get_raw_pg_connection()` (실제 이름은 `get_raw_db_connection`). `NameError`가 `try/except`에 잡히고 `logger.debug`로만 기록되어 아무 표시 없이 넘어감 |
| 수정 | 함수 이름을 `get_raw_db_connection()`으로 정정 |

```
수정 전: 기존 ID 조회 실패(숨겨짐) → 기존 상품 0개로 판단 → 1,000건 임베딩 API 재호출 (비용 낭비)
수정 후: 기존 ID 1,000개 조회 → 신규 0건 → 임베딩 호출 없음 (1000 → 0 증분 동작)
```
> DB 중복은 없었습니다. `ids=product_id`로 저장해서 같은 ID는 덮어쓰기(upsert)됐기 때문입니다.

### 버그 3. RAGAS 4개 지표가 전부 `null`

| | 내용 |
|---|---|
| 원인 | RAGAS가 채점 시 `temperature=0.01`을 보내는데, 추론 모델(`gpt-6-luna`)은 기본값 1만 허용 → `400 Unsupported value: 'temperature'`. `raise_exceptions=False` 때문에 에러 대신 NaN이 채워지고, JSON 직렬화 시 `null`로 출력됨 |
| 수정 | `LangchainLLMWrapper(get_llm(), bypass_temperature=True)` |

```
수정 전: 채점 LLM 호출 400 → 점수 NaN → 응답 null
수정 후: temperature를 보내지 않음 → 4개 지표 정상 측정
```

### 버그 4. NaN 점수가 `PASS`로 잘못 진단됨

| | 내용 |
|---|---|
| 원인 | `float(x or 0.0)`은 NaN을 거르지 못함 (NaN은 truthy). 또 `NaN < threshold`가 항상 False라서 `failure_analyzer`가 채점 실패 문항을 **PASS**로 판정 |
| 수정 | `_safe_score()`: `math.isnan()`으로 확인해 NaN이면 0.0 반환 |

```
수정 전: 채점 실패 → NaN → 모든 비교 False → PASS (잘못된 판정), 평균도 NaN
수정 후: 채점 실패 → 0.0 → RETRIEVAL_FAILURE로 드러남, 평균 정상 계산
```

### 버그 5. hybrid의 faithfulness가 0.57로 낮음 (환각 아님)

| | 내용 |
|---|---|
| 증상 | hybrid faithfulness 0.575 (vector_only 0.919) |
| 원인 | **평가용 contexts와 답변이 서로 다른 상품을 가리킴.** 리랭커는 후보 6개 중 3개를 골라 답변을 쓰는데, contexts에는 RRF 상위 3개(`candidates[:top_k]`)만 넘김. 리랭커가 RRF 4~6위 상품을 올리면 채점관 입장에서는 "근거 없는 주장"이 됨 |
| 근거 | 문항별 faithfulness가 contexts에 없는 상품 수만큼 정확히 감점됨 (QA-002: 3개 중 1개 누락 → 0.667, QA-003: 3개 중 2개 누락 → 0.5). 답변 내용 자체는 실제 상품 데이터와 일치 |
| 수정 | `dataset_builder.py`에서 리랭커가 고른 상품의 원문으로 contexts 구성 |

```python
# 수정 전
contexts = [c["document"].page_content for c in candidates[:top_k]]
# 수정 후
pid_to_doc = {c["document"].metadata.get("product_id"): c["document"] for c in candidates}
contexts = [pid_to_doc[r["product_id"]].page_content for r in reranked if r["product_id"] in pid_to_doc]
```
```
수정 전: 답변 상품 ≠ 평가 문맥 → 리랭커가 잘할수록 faithfulness 하락
수정 후: 답변 상품 = 평가 문맥 → faithfulness 0.575 → 0.88~0.94
```
> 프롬프트를 고치기 전에 문항별 데이터를 먼저 확인해서, 생성 문제가 아니라 평가 파이프라인 문제임을 찾아냈습니다.

### 버그 6. context_recall이 두 모드 모두 0.33 (리트리버 문제 아님)

| | 내용 |
|---|---|
| 증상 | vector_only, hybrid 모두 recall 0.333 = 문항별 `[1, 0, 0]` |
| 원인 ① | 정답(ground_truth)이 **긴 문장 1개** → 사실 하나만 애매해도 0점 (부분 점수 없음). hybrid는 QA-002 정답 상품을 모두 찾았는데도 0점 |
| 원인 ② | QA-003 정답에 특정 모델코드(KR0032, KR0064)를 고정. 질문에는 그 모델을 고를 단서가 없고, 조건을 만족하는 TS4는 9개 |
| 원인 ③ | QA-002 정답에 KVM이 없는 모델(KR0058)이 포함되어 질문 조건과 모순 |
| 수정 | `data/eval_golden_dataset.json`의 정답을 **짧은 사실 문장 4~6개**로 분리. QA-002는 조건에 맞는 KR0002 하나로, QA-003은 조건을 만족하는 모든 TS4에 공통인 사실로 작성 (모든 문장을 `korean_products.json`으로 검증) |

```
수정 전: "A 또는 B 모델이 4K이고 피벗을 지원하여 적합하다." (1문장 → 0 또는 1점)
수정 후: "추천 모델은 A이다. 가격은 46만원이다. KVM 스위치를 내장한다. ..." (6문장 → 부분 점수)
```

---

## 5. 평가 결과 변화 (실습 3)

| 단계 | vector_only (CP / CR / F / AR) | hybrid_rerank (CP / CR / F / AR) | passed |
|---|---|---|---|
| ① 버그 4 수정 전 | null | null | - |
| ② 채점 동작 | 1.00 / 0.33 / 0.92 / 0.79 | 0.94 / 0.67 / **0.57** / 0.71 | false |
| ③ 버그 6 수정 (contexts 정합) | 1.00 / 0.33 / 0.82 / 0.69 | 1.00 / 0.33 / **0.88** / 0.67 | true |
| ④ 버그 7 수정 (정답 사실 단위화) | 1.00 / 0.93 / 0.86 / 0.71 | **1.00 / 1.00 / 0.94** / 0.68 | false |

CP = Context Precision, CR = Context Recall, F = Faithfulness, AR = Answer Relevancy

### 최종 결과 (④)

| 지표 | Baseline | Improved | Δ |
|---|---|---|---|
| Context Precision | 1.0000 | 1.0000 | 0.0000 |
| Context Recall | 0.9333 | **1.0000** | **+0.0667** |
| Faithfulness | 0.8611 | **0.9392** | **+0.0781** |
| Answer Relevancy | 0.7054 | 0.6753 | -0.0301 |

**해석**
- hybrid_rerank는 **검색(Recall)과 근거 충실도(Faithfulness)가 모두 향상**됐습니다. 정답 상품을 빠짐없이 가져오고, 답변이 문맥에 더 충실합니다.
- `regression_passed: false`는 Answer Relevancy가 -0.03으로 기준(-0.02)을 조금 넘었기 때문입니다. 이 결과는 조정하지 않고 그대로 제출합니다.
  - AR은 LLM 채점 편차가 큰 지표입니다. 같은 코드의 vector_only도 실행마다 0.79 → 0.69 → 0.71로 ±0.1 범위에서 움직였습니다.
  - hybrid 답변은 리랭킹된 상품 3개를 추천 사유와 함께 나열하는 형식이라, 단일 답을 묻는 질문에서 AR이 약간 낮게 나올 수 있습니다.
- 평가셋이 3문항이라 한 문항의 판정이 평균을 크게 흔듭니다. 결과는 단일 실행 수치보다 경향으로 보는 것이 적절합니다.

---

## 6. 한계와 개선 방향

- **평가셋 규모**: 3문항 → 10문항 이상으로 확장 필요 (RAGAS TestsetGenerator + 사람 검토)
- **LLM 채점 편차**: 추론 모델은 temperature를 낮출 수 없음 → 여러 번 실행해 평균, 또는 `product_id` 기반 Recall@K / MRR 같은 결정적 검색 지표 병행
- **AR 개선**: 단일 답을 묻는 질문에는 리랭킹 상위 1개 위주로 답변하도록 답변 형식 조정 검토
- **코드 정리**: `dataset_builder.py`의 `DEFAULT_GOLDEN_QA`를 수정된 `eval_golden_dataset.json`과 동기화 (현재는 JSON 파일이 우선 사용됨)
- **로깅**: `catalog_loader.py`의 예외 로그를 `debug` → `warning`으로 올려 버그 2 같은 조용한 실패 방지
