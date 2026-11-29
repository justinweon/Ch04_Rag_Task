# CH4 실습 과제 마스터 가이드 — RAG Enterprise API

> **이 문서의 용도**
> Chapter 4의 네 개 실습 페이지([실습공통] / [실습 1] / [실습 2] / [실습 3])를 한 문서로 정리한 것입니다.
> 사람이 읽고 과제 전체 구조를 파악하는 용도이면서, 동시에 **AI 어시스턴트에게 통째로 붙여넣어 과제 컨텍스트를 주입하는 용도**로 설계했습니다.

---

## 0. AI 어시스턴트에게 (이 섹션을 먼저 읽어주세요)

당신이 돕고 있는 사람은 **Teamsparta [AX] Agentic AI 1기 Chapter 4 실습 과제**를 수행 중입니다.

- 과제는 **네 개의 분리된 과제가 아니라, 하나의 FastAPI 프로젝트를 네 단계로 쌓아 올리는 것**입니다.
  `[실습공통]`이 토대이고, `[실습 1·2·3]`은 그 위에 올리는 세 개의 도메인 모듈입니다.
- 따라서 **실습 1을 도울 때도 `shared/core/`의 팩토리 함수(`get_llm`, `get_embeddings`, `get_vector_store`)와 `APIResponse` 스키마를 반드시 전제로 삼아야 합니다.** 새로 `ChatOpenAI()`를 직접 생성하는 코드를 제안하면 과제 의도에 어긋납니다.
- 기술 스택은 고정입니다: **Python 3.13 / uv / FastAPI / LangChain / PostgreSQL + pgvector / gpt-5-mini / text-embedding-3-small / rank_bm25 / RAGAS**
- 참고 레포: `https://github.com/yonggyo1125/rag_practice/tree/main/rag-enterprise-api`

**코드를 제안할 때 지켜야 할 규칙**

1. 구체 클래스가 아니라 **추상 인터페이스**(`BaseChatModel`, `Embeddings`, `VectorStore`)를 타입 힌트로 쓸 것
2. `gpt-5-mini`에는 **`temperature`를 넘기지 말 것** (오류 발생). `reasoning_effort="low"`를 사용
3. 모든 `/v1/...` 응답은 **`APIResponse[T]`로 감쌀 것**
4. 적재 로직은 항상 **증분(incremental)** 이어야 함 — 이미 있는 건 건너뛰기
5. 경로 접두사: `/v1/chatbot/...`, `/v1/recommend/...`, `/v1/evaluations/...`

---

## 1. 한눈에 보기 — 이 과제의 정체

| 단계 | 페이지 | 만드는 것 | 한 줄 요약 |
|---|---|---|---|
| 0 | **[실습공통]** | `shared/core/*` + `src/main.py` | 세 과제가 공유할 **뼈대와 공장(factory)** |
| 1 | **[실습 1]** | `src/chatbot/*` | **"정확한 RAG"** — 청킹·증분적재·필터검색·출처표기 |
| 2 | **[실습 2]** | `src/recommend/*` | **"똑똑한 검색"** — BM25 + 벡터 하이브리드 + 리랭킹 |
| 3 | **[실습 3]** | `src/evaluation/*` | **"증명하는 RAG"** — RAGAS 정량 평가 + 회귀 검증 |

**핵심 서사(story)는 이것 하나입니다.**

> 실습 1에서 "되는 RAG"를 만들고 → 실습 2에서 "더 잘 되는 RAG"를 만들고 → 실습 3에서 **"실제로 더 잘 된다는 것을 숫자로 증명"** 한다.

실습 3의 `regression_passed: true`가 이 과제 전체의 최종 결승선입니다.

---

## 2. 과제 목표 — 왜 이걸 시키는가

### 2.1 표면적 목표
RAG 파이프라인(적재 → 검색 → 생성 → 평가)을 **프로덕션 수준의 API 서버**로 구현한다.

### 2.2 진짜 목표 (출제 의도)

| 목표 | 설명 | 어느 실습에서 배우나 |
|---|---|---|
| **① 벤더 종속 탈출** | 모델/DB가 바뀌어도 `.env`만 고치면 되는 구조 | 실습공통 |
| **② 벡터 검색의 한계 체감** | 임베딩은 "의미"는 잡지만 "정확한 코드·숫자"는 못 잡는다 | 실습 1 → 2 |
| **③ 환각(Hallucination) 통제** | 검색 임계치 + 구조화 출력 + 출처 표기 | 실습 1 |
| **④ 비용·안정성 엔지니어링** | 증분 적재, 배치 분할, 재개 가능성 | 실습 1, 2 |
| **⑤ "감"이 아니라 "숫자"로 말하기** | RAGAS로 개선을 정량 증명 | 실습 3 |

### 2.3 이해하면 좋은 핵심 개념 10가지

> 이 10개만 제대로 이해하면 과제 전체가 풀립니다.

1. **임베딩(Embedding)** — 문장을 1,536차원 숫자 벡터로 바꾸는 것. 의미가 비슷하면 벡터도 가까워진다.
2. **코사인 유사도** — 두 벡터 사이의 *각도*로 유사도를 재는 법. 문서 길이에 영향을 안 받는 게 장점.
3. **청킹(Chunking)** — 긴 문서를 검색 가능한 조각으로 자르기. **너무 작으면 문맥이 끊기고, 너무 크면 초점이 흐려진다.**
4. **메타데이터 필터링(Pre-filtering)** — 벡터 검색 *전에* 부서·가격·카테고리로 후보를 좁히는 것. 임베딩은 "180만원 이하" 같은 숫자 비교를 못 하기 때문에 필수.
5. **증분 인덱싱** — 해시(SHA-256)나 ID로 "이미 넣은 건 다시 안 넣기". 돈과 검색 품질을 동시에 지킨다.
6. **BM25** — 고전 키워드 검색. 희귀한 단어(`16ZD90SP-KR0193`, `RTX4070`)에 높은 점수를 준다. 임베딩이 못 하는 걸 한다.
7. **RRF(Reciprocal Rank Fusion)** — 점수 체계가 전혀 다른 두 검색 결과를 **"순위"만 가지고** 합치는 공식.
8. **리랭킹(Re-ranking)** — 1차로 넓게 건진 후보들을 LLM이 질문과 1:1로 다시 비교해 정밀 재정렬.
9. **구조화 출력(`with_structured_output`)** — LLM이 자유 텍스트 대신 **스키마에 맞는 객체**를 뱉게 강제. 정규식 파싱 지옥에서 탈출.
10. **LLM-as-a-Judge / RAGAS** — LLM을 채점관으로 써서 RAG 품질을 0~1 점수로 측정.

---

## 3. 과제 전체 흐름 시각화

### 3.1 네 실습의 의존 관계

```mermaid
graph TD
    A["【실습공통】<br/>공통 인프라 · 뼈대<br/>shared/core/*"] --> B["【실습 1】<br/>사내 규정 챗봇<br/>src/chatbot/*"]
    A --> C["【실습 2】<br/>하이브리드 상품 추천<br/>src/recommend/*"]
    B --> C
    C --> D["【실습 3】<br/>RAGAS 평가 · 회귀검증<br/>src/evaluation/*"]
    B --> D

    A -.->|"get_llm()<br/>get_embeddings()<br/>get_vector_store()<br/>APIResponse[T]"| B
    C -.->|"vector_only vs<br/>hybrid_rerank<br/>두 파이프라인을 평가 대상으로 제공"| D

    style A fill:#e8eaf6,stroke:#3f51b5,stroke-width:2px
    style B fill:#e8f5e9,stroke:#43a047,stroke-width:2px
    style C fill:#fff8e1,stroke:#f9a825,stroke-width:2px
    style D fill:#fce4ec,stroke:#d81b60,stroke-width:2px
```

### 3.2 RAG 파이프라인 전체 흐름 (데이터 관점)

```mermaid
flowchart LR
    subgraph IN["① 적재 (Indexing)"]
        D1["원본 문서<br/>규정 PDF / 상품 JSON"] --> D2["청킹<br/>Recursive Splitter"]
        D2 --> D3["메타데이터 부착<br/>부서 / 가격 / 해시"]
        D3 --> D4{"이미 있나?<br/>hash / product_id"}
        D4 -->|있음| D5["SKIP"]
        D4 -->|없음| D6["임베딩 → PGVector<br/>batch 100건"]
    end

    subgraph RT["② 검색 (Retrieval)"]
        R1["사용자 질문 / 활동로그"] --> R2["쿼리 변환<br/>Query Rewrite"]
        R2 --> R3["BM25 키워드 검색"]
        R2 --> R4["PGVector 의미 검색<br/>+ 메타데이터 필터<br/>+ score_threshold"]
        R3 --> R5["RRF 결합"]
        R4 --> R5
        R5 --> R6["LLM 리랭킹"]
    end

    subgraph GN["③ 생성 (Generation)"]
        G1["문맥에 번호 부여<br/>[1][2][3]"] --> G2["with_structured_output"]
        G2 --> G3["answer + cited_numbers"]
        G3 --> G4["실제 인용된 출처만<br/>역매핑해 반환"]
    end

    subgraph EV["④ 평가 (Evaluation)"]
        E1["Golden QA 데이터셋"] --> E2["RAGAS 4대 지표"]
        E2 --> E3["실패 원인 자동 진단<br/>검색실패 vs 환각"]
        E3 --> E4["Baseline vs Improved<br/>회귀 검증 Δ"]
    end

    D6 --> R4
    R6 --> G1
    G4 --> E1

    style IN fill:#e3f2fd,stroke:#1565c0
    style RT fill:#e8f5e9,stroke:#2e7d32
    style GN fill:#fff3e0,stroke:#ef6c00
    style EV fill:#fce4ec,stroke:#ad1457
```

### 3.3 최종 프로젝트 구조

```
rag-enterprise-api/
├── pyproject.toml            # [tool.uv] package = false
├── .env                      # 모델·DB 설정
├── data/
│   └── korean_products.json  # 1,000건 상품 데이터 (약 800KB)
│
├── shared/core/              # ◀ 실습공통: 세 도메인이 공유
│   ├── config.py             #   Settings (LLM / 임베딩 / PGVector)
│   ├── logger.py             #   전역 로거
│   ├── vector_store.py       #   get_llm / get_embeddings / get_vector_store 팩토리
│   ├── schemas.py            #   APIResponse[T] 제네릭 응답
│   ├── exceptions.py         #   도메인 비즈니스 예외
│   └── exception_handlers.py #   전역 예외 처리기
│
└── src/
    ├── main.py               # FastAPI 엔트리포인트 (lifespan + 라우터 등록)
    │
    ├── chatbot/              # ◀ 실습 1
    │   ├── schemas.py        #   PolicyMetadata, CitedAnswerOutput
    │   ├── chunker.py        #   청킹 + SHA-256 해시
    │   ├── indexer.py        #   증분 적재
    │   ├── retriever.py      #   부서 필터 + score_threshold
    │   ├── generator.py      #   구조화 출력 + 출처 표기
    │   └── router.py         #   /v1/chatbot/...
    │
    ├── recommend/            # ◀ 실습 2
    │   ├── schemas.py        #   KoreanProductMetadata
    │   ├── catalog_loader.py #   1,000건 배치(100) 적재
    │   ├── bm25_retriever.py #   BM25Okapi + 한국어/모델코드 토크나이저
    │   ├── hybrid_rrf.py     #   RRF 결합 + 가중치
    │   ├── query_rewriter.py #   활동로그 → 이원화 질의
    │   ├── reranker.py       #   LLM 정밀 재정렬 + 스펙 압축
    │   └── router.py         #   /v1/recommend/...
    │
    └── evaluation/           # ◀ 실습 3
        ├── schemas.py        #   EvalQAItem, SampleEvaluationResult
        ├── dataset_builder.py#   Golden QA 생성 + 파이프라인 실행
        ├── metrics_runner.py #   RAGAS 4대 지표 측정
        ├── failure_analyzer.py # 실패 원인 자동 진단
        ├── regression_service.py # Baseline vs Improved 비교
        └── router.py         #   /v1/evaluations/...
```

---

## 4. [실습공통] 공통 인프라 및 애플리케이션 뼈대 구축

> **목표**: 세 도메인(챗봇 / 추천 / 평가)이 공통으로 쓸 모듈을 먼저 깔아둔다.

### 4.1 왜 공통 모듈을 먼저 만드나?

세 과제 모두 "LLM을 부르고, 임베딩을 만들고, PGVector에 넣고, JSON으로 응답한다"는 동작이 똑같습니다.
이걸 각 도메인에서 따로 만들면 **모델을 바꿀 때 세 곳을 다 고쳐야 합니다.** 그래서 공장(factory) 하나로 모읍니다.

### 4.2 단계별 내용

#### ① 프로젝트 생성 및 의존성

```bash
uv init rag-enterprise-api --python 3.13
cd rag-enterprise-api
uv add fastapi uvicorn langchain langchain-core langchain-community \
       langchain-openai langchain-text-splitters langchain-postgres \
       "psycopg[binary,pool]" pypdf rank-bm25 ragas datasets pydantic python-dotenv
```

**`pyproject.toml`에 `[tool.uv] package = false`를 넣는 이유**
`uv init`은 기본적으로 이 프로젝트를 "배포용 파이썬 라이브러리"로 간주해서 `src/rag_enterprise_api/` 구조를 강제합니다.
하지만 우리는 **독립 실행형 FastAPI 서버**이고 루트에 `shared/`와 `src/`를 직접 두고 싶습니다.
이 설정이 없으면 `Failed to find source directory` 에러가 납니다.

#### ② `shared/core/config.py` — 설정 중앙화

LLM 모델, 임베딩 모델, PGVector 접속 정보, 컬렉션 이름을 `Settings` 클래스 하나에 모아 `settings` 싱글톤으로 노출합니다.

> ⚠️ **gpt-5-mini에서는 `temperature` 대신 `reasoning_effort`**
> `gpt-5-mini`는 내부적으로 사고 과정(reasoning tokens)을 거치는 **추론 모델**입니다.
> `gpt-4o-mini` 등에서 쓰던 `temperature=0.0`이나 `top_p`를 넘기면 **`Unsupported parameter` 오류가 나거나 무시됩니다.**
> 대신 `reasoning_effort`를 `"low" | "medium" | "high"` 중에서 고릅니다.
> RAG처럼 **문맥이 이미 주어져 있고**, 응답 속도(Latency)와 문맥 충실도(Groundedness)가 중요한 API에서는 **`"low"`가 속도·정확도의 최적점**입니다.

> **임베딩 모델**: `text-embedding-3-small` → 문장을 **1,536차원 밀집 벡터(Dense Vector)** 로 변환.
> 단어가 달라도 문맥이 비슷하면 벡터 공간에서 가까운 위치에 놓입니다.

#### ③ `shared/core/logger.py` — 전역 로거

포맷과 로그 레벨을 한 곳에서 지정합니다. `logging.basicConfig(..., force=True)`로 설정해 **다른 라이브러리가 먼저 잡아놓은 핸들러를 덮어씁니다.**

#### ④ `shared/core/vector_store.py` — 핵심 팩토리

**코드 작성 전에 DBeaver에서 먼저 실행:**
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

여기서 세 개의 팩토리 함수를 만듭니다.

| 함수 | 반환 타입(추상) | 내부 구현(구체) |
|---|---|---|
| `get_llm()` | `BaseChatModel` | `init_chat_model(model=settings.LLM_MODEL, model_provider=settings.LLM_PROVIDER)` |
| `get_embeddings()` | `Embeddings` | `OpenAIEmbeddings` |
| `get_vector_store()` | `VectorStore` | `PGVector` |

> **왜 구체 클래스 대신 추상 인터페이스를 쓰나?**
> `ChatOpenAI`, `OpenAIEmbeddings`, `PGVector`, `psycopg.Connection` 같은 **벤더 클래스를 코드 전반에 직접 노출하면, 나중에 모델이나 DB를 바꿀 때 모든 호출부의 import와 타입 힌트를 전부 수정해야 합니다.**
> 반환 타입을 `BaseChatModel` / `Embeddings` / `VectorStore` / `DBConnection(Protocol)`로 통일해두면, 호출부는 기술 스택을 몰라도 되고 **`.env` 수정만으로 LLM 공급자나 DB를 교체**할 수 있습니다. (다형성 설계)

> **코사인 유사도(COSINE)**
> 두 벡터 **A**, **B** 사이의 *각도* θ를 측정합니다.
> `Cosine Similarity(A,B) = (A·B) / (‖A‖‖B‖)`
> 길이가 아니라 **방향의 일치도**를 보기 때문에, 문서가 길든 짧든 공정하게 "의미가 같은 방향인가"를 판단합니다.

> **`use_jsonb=True`**
> 문서 메타데이터(`cmetadata`)를 PostgreSQL의 **바이너리 JSONB 타입**으로 저장합니다.
> 덕분에 부서·예산 같은 메타데이터 조건 필터링 검색에서 **고속 인덱스 스캔**이 가능합니다.

#### ⑤ `shared/core/schemas.py` — 표준 응답

모든 `/v1/...` 엔드포인트의 응답을 **제네릭 `APIResponse[T]`** 로 통일합니다. (성공 여부, 메시지, 데이터 페이로드)

#### ⑥ `shared/core/exceptions.py` & `exception_handlers.py`

도메인 비즈니스 예외 클래스들과 **전역 예외 처리기(Global Exception Handler)** 를 만들어, 어떤 에러가 나도 `APIResponse` 형태로 일관되게 내려가도록 합니다.

#### ⑦ `src/main.py`

FastAPI **수명주기(lifespan)** 와 라우터를 관리하는 엔트리포인트.

#### ⑧ `.env`

모델명, API 키, PGVector 접속 정보, 컬렉션 이름, 로그 레벨 등을 정의합니다.

---

## 5. [실습 1] 임베딩을 이용한 사내 규정 챗봇 시스템

> **목표**: 사내 인사·보안 규정 문서를 적재하고, **부서별로 필터링해서 검색**하고, **출처를 정확히 표기**하는 챗봇 API를 만든다. 핵심은 **"환각 없이 정확한 출처"**.

### 5.1 흐름

```mermaid
flowchart TD
    A["규정 문서 로딩"] --> B["chunker.py<br/>청킹 + 메타데이터 + SHA-256"]
    B --> C{"indexer.py<br/>content_hash 비교"}
    C -->|기존 해시 존재| C1["건너뜀"]
    C -->|신규/수정| C2["임베딩 → PGVector 적재"]
    D["질문 + 부서"] --> E["retriever.py<br/>department 필터 →<br/>score_threshold 검색"]
    C2 --> E
    E --> F["generator.py<br/>문맥에 [1][2] 번호 부여"]
    F --> G["with_structured_output<br/>CitedAnswerOutput"]
    G --> H["cited_numbers로<br/>실제 인용 출처만 역매핑"]
    H --> I["APIResponse 반환"]
```

### 5.2 단계별 — 무엇을 / 왜

#### ① `src/chatbot/schemas.py`
`PolicyMetadata`(규정 메타데이터), 요청 DTO, 그리고 LLM 구조화 출력용 `CitedAnswerOutput`을 정의.

> **왜 메타데이터 스키마를 "사전에" 설계하나?**
> - **벡터 검색의 한계 보완(Pre-filtering)**: 임베딩은 의미적 유사성은 잘 잡지만 *"이게 인사팀 문서인가 보안팀 문서인가"* 같은 **정확한 범주 구분에는 취약**합니다. `department`를 메타데이터로 분리하면 벡터 검색 **전에** 후보군을 정확히 제한할 수 있습니다.
> - **출처 증명 + 증분 관리**: `doc_id`와 `page`는 답변 근거를 사용자에게 제시할 때 쓰고, `content_hash`는 **문서가 개정됐을 때 변경된 청크만 골라내는 기준점**이 됩니다.

#### ② `src/chatbot/chunker.py`
문서를 로딩하고 `chunk_size` / `chunk_overlap`에 따라 분할, 각 청크에 메타데이터와 SHA-256 해시를 부여.

> **왜 `separators=["\n\n", "\n", ". ", " ", ""]` 순서인가?**
> 단순히 글자 수로 자르면 **조항 본문과 예외 단서 조항이 두 청크로 찢어져 문맥이 왜곡**됩니다.
> 문단(`\n\n`) → 줄바꿈(`\n`) → 문장(`. `) 순으로 **큰 단위부터 자르기를 시도**해야 하나의 조항이 한 청크 안에 온전히 보존됩니다.

> **`chunk_size` 트레이드오프**
> - 너무 작으면(예: 100자) → 문맥이 끊겨 LLM이 답변할 근거가 부족
> - 너무 크면(예: 2,000자) → 여러 조항이 섞여 **임베딩 벡터의 초점이 흐려짐**
> - **규정 문서는 400~600자 내외가 균형점**

#### ③ `src/chatbot/indexer.py`
PGVector에 이미 저장된 `content_hash`를 조회해서 **신규 또는 수정된 청크만** 임베딩·적재(증분 갱신).

> **왜 증분 인덱싱이 필수인가?**
> - **임베딩 비용 절감**: 문서 일부만 개정됐는데 안 바뀐 청크까지 매번 OpenAI 임베딩 API를 호출하는 건 낭비
> - **검색 결과 중복 오염 방지**: 같은 문서가 중복 적재되면 `top_k=4` 검색 시 **똑같은 청크 4개**가 돌아와 실질적으로 1개만 참조하는 꼴이 됩니다

#### ④ `src/chatbot/retriever.py`
부서 메타데이터 필터 + 유사도 임계치 검색.

> **`score_threshold`의 역할 (노이즈 차단)**
> 단순 `top_k` 검색은 **규정과 전혀 무관한 질문에도 무조건 K개 문서를 반환**합니다.
> `similarity_score_threshold`를 설정하면 기준치 미만의 무관한 청크를 걸러내어 **LLM의 환각을 예방**합니다.

> **Pre-filtering `filter={"department": {"$eq": ...}}`**
> PGVector의 JSONB 필터로 **먼저 해당 부서 문서로 탐색 공간을 좁힌 뒤** 코사인 유사도 상위 K개를 뽑습니다. 타 부서 규정이 섞여 들어오는 걸 원천 차단.

#### ⑤ `src/chatbot/generator.py`
검색된 문맥에 `[1]`, `[2]` 번호를 부여하고, `get_llm().with_structured_output(CitedAnswerOutput)`으로 **인라인 인용 + 검증된 출처 목록**을 생성.

> **왜 `with_structured_output`인가? (정규식 파싱 탈출)**
> LLM이 뱉은 자유 텍스트에서 정규식으로 출처 번호를 긁어내는 방식은 포맷이 조금만 흔들려도 깨집니다.
> `with_structured_output(CitedAnswerOutput)`은 모델의 **Native Structured Outputs** 기능을 호출해서 `answer`와 `cited_numbers: list[int]`가 **100% 스키마에 맞게** 반환되도록 보장합니다.

> **실제 인용된 출처만 필터링(후처리)**
> 검색된 문서가 4개(`top_k=4`)여도 실제 답변엔 `[1]`번만 쓰였을 수 있습니다.
> `result.cited_numbers`에 포함된 인덱스의 메타데이터만 **역매핑**해서, 진짜 근거가 된 문서만 사용자에게 보여줍니다.

#### ⑥⑦ `router.py` + `main.py` 등록
`/v1/chatbot/...` 프리픽스 라우터 작성 후 `src/main.py`에 등록.

### 5.3 API 테스트

| # | 메서드 | 엔드포인트 | 목적 |
|---|---|---|---|
| 8.1 | POST | `/v1/chatbot/chunks/preview` | 청킹 사이즈별 분할 결과 비교 |
| 8.2 | POST | `/v1/chatbot/documents/index` | 문서 청킹 + PGVector 증분 적재 |
| 8.3 | POST | `/v1/chatbot/ask` | 부서 필터링 검색 + 출처 표기 답변 |

헤더는 모두 `Content-Type: application/json`, 서버는 `http://localhost:8000`.

---

## 6. [실습 2] 고객 활동 로그를 통한 하이브리드 상품 추천 시스템

> **목표**: 1,000건의 한국어 IT·가전 상품을 적재하고, **고객 활동 로그 → 질의 변환 → BM25 + 벡터 하이브리드 검색 → RRF 결합 → 리랭킹** 으로 초개인화 추천 API를 만든다.

### 6.1 이 실습의 핵심 통찰

> **벡터 검색만으로는 `16ZD90SP-KR0193`을 못 찾는다.**
>
> 데이터셋엔 `16ZD90SP-KR0193`, `16ZD90SP-KR0361`, `16ZD90SP-KR0393`처럼 **설명이 거의 똑같은 파생 모델이 수십 개** 있습니다.
> 벡터 검색만 하면 코사인 유사도가 0.841, 0.839처럼 **거의 차이가 안 납니다.**
> 그래서 **희귀 토큰에 강한 BM25**를 붙여야 합니다.

### 6.2 흐름

```mermaid
flowchart TD
    subgraph LOAD["적재"]
        L1["korean_products.json<br/>1,000건"] --> L2["catalog_loader.py<br/>기존 product_id 조회"]
        L2 --> L3["신규만 100건씩 배치 적재"]
    end

    subgraph SEARCH["검색"]
        Q1["고객 활동 로그<br/>최근 검색·클릭·예산"] --> Q2["query_rewriter.py<br/>LLM 질의 이원화"]
        Q2 --> Q3["BM25용 스펙 키워드<br/>'16ZD90SP-KR0193 RTX4070 64GB'"]
        Q2 --> Q4["벡터용 서술형 문장<br/>'백팩에 넣고 다닐 도커 작업용 노트북'"]
        Q3 --> B1["bm25_retriever.py<br/>BM25Okapi"]
        Q4 --> B2["PGVector 의미 검색<br/>+ price/category 필터"]
        B1 --> R1["hybrid_rrf.py<br/>RRF 결합 (가중치 튜닝)"]
        B2 --> R1
        R1 --> R2["reranker.py<br/>LLM 정밀 재정렬 + 스펙 압축"]
        R2 --> R3["최종 추천 + 추천 사유"]
    end

    L3 --> B1
    L3 --> B2
```

### 6.3 단계별 — 무엇을 / 왜

#### ① `src/recommend/schemas.py`
`korean_products.json`의 필드 규격에 맞춘 메타데이터 스키마와 요청/응답 DTO.

**데이터 필드**: `product_id`, `model_code`, `title`, `brand`, `category`, `price`, `specs`, `description`, `reviews`

> **왜 본문(`page_content`)과 메타데이터로 이원화하나?**
>
> **(가) 검색 본문의 정보 밀도 극대화**
> 데이터엔 정형 스펙(`specs: "1.19kg, 코어 울트라7, RTX4070 8GB, 64GB"`), 서술형 설명(`description`), 구어체 리뷰(`reviews: "외부 미팅이 잦은데 무게가 가벼워서 백팩에 넣고 다니기 정말 편합니다"`)가 모두 있습니다.
> 이들을 **하나의 구조화된 텍스트로 묶어 `page_content`로 만들면** → BM25는 `16ZD90SP-KR0193`, `RTX4070` 같은 스펙 토큰을 정확히 때리고, PGVector는 *"백팩에 넣고 다니기 편한 도커 작업용"* 이라는 의미 맥락을 동시에 포착합니다.
>
> **(나) 정확한 수치·범주 제어**
> **임베딩 벡터는 "180만 원 이하"라는 숫자 대소 비교를 못 합니다.**
> `price`와 `category`를 정형 메타데이터(JSONB)로 분리하면 검색 단계에서 **예산 초과 상품이나 타 카테고리를 100% 배제(Pre-filtering)** 할 수 있습니다.

#### ② `src/recommend/catalog_loader.py`
1,000건 JSON을 읽어 **이미 적재된 `product_id`는 건너뛰고**, 신규 상품만 **100건씩 배치 분할**하여 PGVector에 적재.

> **왜 `batch_size=100`인가?**
> - **API 한도 보호**: 1,000개를 단일 `add_documents()` 호출로 보내면 페이로드가 너무 커져 **OpenAI 임베딩 API의 요청당 토큰 제한이나 타임아웃**에 걸립니다.
> - **트랜잭션 안정성**: 100건 단위로 끊으면 중간에 네트워크가 끊겨도 이미 적재된 배치는 `_fetch_existing_product_ids()` 덕분에 보존되어 **안전하게 이어서 적재(Resume)** 할 수 있습니다.

#### ③ `src/recommend/bm25_retriever.py`
PGVector에 저장된 1,000개 코퍼스를 로드해 `rank_bm25`의 `BM25Okapi` 검색기를 구현. 커스텀 토크나이저 `tokenize_korean_catalog`.

> **토크나이저가 왜 중요한가?**
> 모델 코드는 `{베이스모델}-KR{일련번호}` 형태입니다 (`16ZD90SP-KR0193`, `GU605MV-KR0057`).
> 토크나이저에서 **전체 문자열(`16zd90sp-kr0193`)과 하이픈 분리 토큰(`16zd90sp`, `kr0193`)을 함께 색인**하면,
> 사용자가 베이스 모델명만 검색하든 정확한 일련번호를 검색하든 **BM25 역색인이 놓치지 않습니다.**

> **BM25의 IDF(역문서 빈도) 변별력**
> `Score(D,Q) = Σ IDF(qᵢ) · [ f(qᵢ,D)·(k₁+1) ] / [ f(qᵢ,D) + k₁·(1 − b + b·|D|/avgdl) ]`
> 1,000개 상품 거의 전부에 들어있는 **"쾌적한", "작업", "환경"** 같은 일반 어휘는 IDF가 **0에 가까워 무시**되고,
> 특정 상품에만 나오는 **`16ZD90SP-KR0193`, `RTX4070`, `64GB`** 같은 희소 스펙 토큰이 점수를 주도합니다.

#### ④ `src/recommend/hybrid_rrf.py`
BM25 순위와 PGVector 코사인 유사도 순위를 **RRF 공식**으로 결합하고 `bm25_weight` / `vector_weight`를 튜닝.

> **RRF 공식**: `RRF(d) = Σ_m  w_m / (k + rank_m(d))`
> 점수 스케일이 전혀 다른 두 검색기를 **"순위"만으로 합치기** 때문에 정규화 고민이 필요 없습니다.

> **왜 RRF가 필수인가?**
> 같은 "LG 그램 17" 또는 "ASUS ROG 제피러스 G16" 라인업 안에도 CPU·GPU·RAM 조합이 다른 파생 모델이 수십 개 있습니다.
> 벡터만 쓰면 점수가 0.841 vs 0.839로 사실상 구분이 안 됩니다.
> 여기에 **BM25의 세부 스펙 순위를 RRF로 결합**하면 → **용도 문맥(Vector) + 세부 스펙(BM25)을 동시에 만족하는 단 하나의 모델이 정확히 1위로 부상**합니다.

#### ⑤ `query_rewriter.py` & `reranker.py`
- **`query_rewriter.py`**: 고객 활동 로그 → **BM25용 스펙 키워드 쿼리**와 **벡터용 서술형 쿼리**로 **이원화 변환**
- **`reranker.py`**: 후보 상품군을 LLM이 정밀 재정렬 + 스펙 압축

> **리랭킹이 발휘하는 위력 (Cross-Attention 효과)**
> 1차 검색 후보엔 똑같은 그램 17이라도 16GB RAM 모델(`SKU-0001-17Z90S`), 64GB RAM 모델(`SKU-0049-17Z90S`), 그램 프로 16 64GB(`SKU-0193-16ZD90SP`)가 섞여 올라옵니다.
> 2단계 리랭커는 고객의 *"도커 컨테이너 여러 개와 로컬 LLM 구동"* 이라는 **의도와 후보 문서의 RAM·GPU·무게 스펙을 1:1로 교차 검증**해서, `64GB RAM + RTX4070 + 1.19kg` 조건을 만족하는 상품을 1순위로 끌어올립니다.

#### ⑥⑦ `router.py` + `main.py` 등록

### 6.4 API 테스트

| # | 메서드 | 엔드포인트 | 목적 |
|---|---|---|---|
| 8.1 | POST | `/v1/recommend/catalog/sync` | 1,000건 상품 증분 적재 |
| 8.2 | POST | `/v1/recommend/search/hybrid` | BM25 가중치 튜닝 + RRF 순위 비교 |
| 8.3 | POST | `/v1/recommend/personalized` | 고객 로그 기반 개인화 추천 |

---

## 7. [실습 3] RAGAS 기반 RAG 정량 평가 및 회귀 검증 시스템

> **목표**: Golden QA 데이터셋을 만들고 LLM을 **채점관(LLM-as-a-Judge)** 으로 써서 RAGAS 4대 지표를 측정, **실패 원인을 자동 진단**하고, **`vector_only` 대비 `hybrid_rerank`의 개선 폭(Δ)을 증명**한다.

### 7.1 흐름

```mermaid
flowchart TD
    A["dataset_builder.py<br/>Golden QA 데이터셋 구축"] --> B{"파이프라인 선택"}
    B -->|Baseline| C1["vector_only<br/>순수 벡터 검색"]
    B -->|Improved| C2["hybrid_rerank<br/>BM25+벡터+RRF+리랭킹"]
    C1 --> D["metrics_runner.py<br/>RAGAS 4대 지표 측정"]
    C2 --> D
    D --> E["failure_analyzer.py<br/>지표 조합으로 원인 진단"]
    E --> E1["Context Recall 낮음<br/>→ RETRIEVAL_FAILURE<br/>(검색 실패 · BM25 도입 권고)"]
    E --> E2["Faithfulness 낮음<br/>→ GENERATION_FAILURE<br/>(환각 · 프롬프트 개선 권고)"]
    D --> F["regression_service.py<br/>Baseline vs Improved Δ 비교"]
    F --> G["regression_passed: true/false"]
```

### 7.2 RAGAS 4대 지표 — 쉽게 이해하기

| 지표 | 분류 | 묻는 질문 | 낮으면 범인은? |
|---|---|---|---|
| **Context Precision** | 검색 | "건져온 Top-K 중 **정답 관련 문서가 상위에 몰려 있나?**" | 순위 매기기(랭킹) |
| **Context Recall** | 검색 | "모범 정답을 구성하는 정보가 **문맥 안에 빠짐없이 있나?**" | 검색 자체 (→ BM25 필요) |
| **Faithfulness** | 생성 | "답변의 모든 주장이 **오직 검색된 문맥에만 근거하나?**" | **환각** |
| **Answer Relevancy** | 생성 | "답변이 **질문 의도에 직접 부합하나?**" | 프롬프트 / 동문서답 |

**수식 감 잡기**

```
Context Recall  = (검색 문맥으로 뒷받침되는 정답 문장 수) / (모범 정답의 전체 문장 수)

Faithfulness    = (검색 문맥에 근거가 있는 답변 내 주장 수) / (답변에 포함된 전체 주장 수)
```

> **이 네 지표를 조합하면 "원인 진단"이 됩니다.**
> - Context Recall ↓ + Faithfulness ↑ → **검색이 문제** (못 찾아온 것)
> - Context Recall ↑ + Faithfulness ↓ → **생성이 문제** (찾아왔는데 지어낸 것)
>
> 이게 `failure_analyzer.py`가 하는 일입니다.

### 7.3 단계별

| 모듈 | 하는 일 |
|---|---|
| `schemas.py` | `EvalQAItem`(평가 문항), `SampleEvaluationResult`(단일 문항 진단), 평가·회귀검증 요청 DTO |
| `dataset_builder.py` | 실제 데이터에 존재하는 모델(`16ZD90SP-KR0193`, `27UQ850V-KR0002`, `TS4-US-AMZ-KR0008` 등)을 타깃으로 Golden QA 생성·로드 → 선택된 파이프라인 실행 → RAGAS 입력 수집 |
| `metrics_runner.py` | `get_llm()`과 임베딩을 **`LangchainLLMWrapper` / `LangchainEmbeddingsWrapper`** 로 감싸 RAGAS에 연결, 4대 지표 측정 |
| `failure_analyzer.py` | 지표 조합 분석 → 실패 원인 자동 진단 + **엔지니어링 처방 가이드** 반환 |
| `regression_service.py` | Baseline(`vector_only`) vs Improved(`hybrid_rerank`) 점수를 나란히 측정 → 개선 폭 Δ 산출 |
| `router.py` | `/v1/evaluations/...` |

> **왜 `vector_only`는 실패하고 `hybrid_rerank`는 높은 점수를 받나? (QA-001 사례)**
> 데이터엔 `16ZD90SP-KR0193`, `16ZD90SP-KR0361`, `16ZD90SP-KR0393` 등 **설명이 거의 같은 그램 프로 16 파생 모델**이 여럿 있습니다.
> - `vector_only` → 임베딩 유사도가 다 비슷해 **엉뚱한 파생 모델**을 가져옴 → **Context Recall 급락**
> - `hybrid_rerank` → **BM25가 `16ZD90SP-KR0193` 토큰을 정확히 1위로** 끌어올림 → 만점에 가까운 점수

### 7.4 테스트 시나리오와 합격 기준 ✅

#### 7.1 카탈로그 적재 + 하이브리드 검색
- **Step 1** `POST /v1/recommend/catalog/sync`
  → 1차 호출: `"newly_inserted_count": 1000`
  → 2차 호출: `"newly_inserted_count": 0`, `"skipped_existing_count": 1000` *(증분 체크 동작 증명)*
- **Step 2** `POST /v1/recommend/search/hybrid`
  → `SKU-0193-16ZD90SP` (`16ZD90SP-KR0193`, 1,500,000원)이 **`bm25_rank: 1`로 최상단**

#### 7.2 개인화 추천
- `rewritten_queries`에 **BM25용 스펙 키워드**(`16ZD90SP-KR0193 UX3405MA-KR0089 RTX4070 64GB`)와 **벡터용 서술형 문장**이 **분리 생성**
- `recommendations`에 `SKU-0193-16ZD90SP`(150만원, 1.19kg, RTX4070, 64GB), `SKU-0089-UX3405MA`(173만원, 1.20kg, RTX4070, 32GB) 등 **예산 180만원 이하 초경량 고성능 노트북**이 선정되고 **구매자 리뷰가 반영된 추천 사유** 출력

#### 7.3 RAGAS 평가 + 회귀 검증
- `vector_only` 실행 시 → 정확한 모델 코드를 못 찾아 **`RETRIEVAL_FAILURE` 진단 + BM25 도입 가이드** 출력
- `POST /v1/evaluations/regression` 결과에서 `improved_hybrid_rerank`의 **`context_precision`과 `context_recall`이 큰 폭(+)으로 상승**하며 **`"regression_passed": true`** 달성

---

## 8. API 엔드포인트 총정리

| 도메인 | 메서드 | 엔드포인트 | 설명 |
|---|---|---|---|
| chatbot | POST | `/v1/chatbot/chunks/preview` | 청킹 파라미터별 분할 미리보기 |
| chatbot | POST | `/v1/chatbot/documents/index` | 규정 문서 증분 적재 |
| chatbot | POST | `/v1/chatbot/ask` | 부서 필터 검색 + 출처 표기 답변 |
| recommend | POST | `/v1/recommend/catalog/sync` | 1,000건 상품 배치 증분 적재 |
| recommend | POST | `/v1/recommend/search/hybrid` | BM25 / 벡터 / RRF 가중치 실험 |
| recommend | POST | `/v1/recommend/personalized` | 활동로그 기반 개인화 추천 |
| evaluation | POST | `/v1/evaluations/...` | RAGAS 4대 지표 평가 + 실패 진단 |
| evaluation | POST | `/v1/evaluations/regression` | Baseline vs Improved 회귀 검증 |

모두 `Content-Type: application/json`, 베이스 URL `http://localhost:8000`.

---

## 9. 자주 막히는 지점 & 체크리스트

| 증상 | 원인 | 해결 |
|---|---|---|
| `Failed to find source directory` | `uv`가 라이브러리 프로젝트로 인식 | `pyproject.toml`에 `[tool.uv] package = false` |
| `Unsupported parameter: temperature` | gpt-5-mini는 추론 모델 | `temperature` 제거, `reasoning_effort="low"` 사용 |
| `type "vector" does not exist` | pgvector 확장 미설치 | DBeaver에서 `CREATE EXTENSION IF NOT EXISTS vector;` |
| 같은 청크가 4개 반환됨 | 중복 적재 | `content_hash` / `product_id` 증분 체크 |
| 1,000건 적재 중 타임아웃 | 단일 요청 페이로드 과대 | `batch_size=100` 배치 분할 |
| 엉뚱한 부서 규정이 섞임 | 메타데이터 필터 미적용 | `filter={"department": {"$eq": ...}}` Pre-filtering |
| 무관한 질문에도 답변함 | threshold 없음 | `similarity_score_threshold` 적용 |
| 모델 코드 검색이 안 맞음 | 벡터 단독 사용 | BM25 추가 + RRF 결합 |
| 출처 파싱이 자꾸 깨짐 | 정규식 파싱 | `with_structured_output(CitedAnswerOutput)` |
| `regression_passed: false` | 개선 파이프라인 미적용/오동작 | 하이브리드 가중치·리랭커 점검 |

**진행 체크리스트**

- [ ] 실습공통 ①~⑧ 완료, `uvicorn` 기동 성공
- [ ] `CREATE EXTENSION vector` 실행
- [ ] 실습1: 청킹 미리보기 → 적재 → 부서필터 질의 3개 API 동작
- [ ] 실습1: 답변에 `[1]` 인라인 인용 + 실제 인용 출처만 반환
- [ ] 실습2: `catalog/sync` 2회 호출로 증분 동작 증명 (1000 → 0)
- [ ] 실습2: `16ZD90SP-KR0193`가 `bm25_rank: 1`
- [ ] 실습2: `rewritten_queries` 이원화 확인
- [ ] 실습3: `vector_only`에서 `RETRIEVAL_FAILURE` 진단
- [ ] 실습3: `regression_passed: true`

---

## 10. AI에게 질문할 때 쓰는 프롬프트 템플릿

```
[컨텍스트] 첨부한 CH4_RAG_실습과제_가이드.md 를 먼저 읽어줘.
나는 지금 [실습 N]의 [파일명.py] 단계를 하고 있어.

[현재 상태]
- 완료한 것: ...
- 지금 작성 중인 파일: src/.../....py
- 에러/문제: (에러 메시지 전문 붙여넣기)

[요청]
1. 이 단계가 전체 파이프라인에서 무슨 역할인지 한 문단으로 다시 설명해줘
2. shared/core의 팩토리(get_llm/get_embeddings/get_vector_store)와 APIResponse를 반드시 사용하는 코드로 작성해줘
3. 왜 그렇게 짜는지 주석으로 설명해줘
4. 합격 기준(가이드 9장 체크리스트)을 통과하는지 검증 방법도 알려줘
```

---

## 11. 용어 사전 (빠른 참조)

| 용어 | 뜻 |
|---|---|
| **PGVector** | PostgreSQL에 벡터를 저장·검색하게 해주는 확장 |
| **JSONB** | PostgreSQL의 바이너리 JSON 타입. 메타데이터 고속 필터링용 |
| **Dense Vector** | 임베딩이 만드는 1,536차원 실수 벡터 |
| **Pre-filtering** | 벡터 검색 *전에* 메타데이터로 후보를 좁히는 것 |
| **top_k** | 검색해서 가져올 문서 개수 |
| **score_threshold** | 이 유사도 미만은 버리는 하한선 |
| **BM25Okapi** | `rank_bm25` 라이브러리의 BM25 구현체 |
| **IDF** | 역문서 빈도. 흔한 단어는 낮고 희귀 단어는 높은 가중치 |
| **RRF** | 여러 검색 결과를 "순위"로 합치는 공식 |
| **Re-ranking** | 1차 후보를 LLM이 정밀 재정렬 |
| **Query Rewrite** | 사용자 로그/질문을 검색에 좋은 질의로 변환 |
| **Golden QA** | 정답(ground truth)이 정해진 평가용 질문-답변 세트 |
| **LLM-as-a-Judge** | LLM을 채점관으로 사용하는 평가 방식 |
| **회귀 검증(Regression)** | 개선 전/후를 같은 기준으로 재서 "진짜 나아졌나" 확인 |
| **Groundedness** | 답변이 주어진 문맥에 충실한 정도 |

---

*출처: Notion — [AX] Agentic AI 1기 › Chapter.4 › 실습 › [실습공통] / [실습 1] / [실습 2] / [실습 3]*
*참고 레포: https://github.com/yonggyo1125/rag_practice/tree/main/rag-enterprise-api*
