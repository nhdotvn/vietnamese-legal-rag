# VietLaw

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white) ![Uvicorn](https://img.shields.io/badge/Uvicorn-4051B5) ![Pydantic 2](https://img.shields.io/badge/Pydantic-2-E92063?logo=pydantic&logoColor=white) ![PostgreSQL 17](https://img.shields.io/badge/PostgreSQL-17-4169E1?logo=postgresql&logoColor=white) ![SQLAlchemy 2](https://img.shields.io/badge/SQLAlchemy-2-D71F00?logo=sqlalchemy&logoColor=white) ![Alembic](https://img.shields.io/badge/Alembic-6BA81E) ![psycopg 3](https://img.shields.io/badge/psycopg-3-336791) ![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logo=qdrant&logoColor=white) ![BM25](https://img.shields.io/badge/BM25-5B5B5B) ![underthesea](https://img.shields.io/badge/underthesea-2E7D32) ![Text Embeddings Inference](https://img.shields.io/badge/Text_Embeddings_Inference-FFB000?logo=huggingface&logoColor=white) ![bge-reranker-v2-m3](https://img.shields.io/badge/bge--reranker--v2--m3-FFB000?logo=huggingface&logoColor=white) ![text-embedding-3-small](https://img.shields.io/badge/text--embedding--3--small-412991) ![OpenRouter](https://img.shields.io/badge/OpenRouter-6467F2?logo=openrouter&logoColor=white) ![OpenAI SDK](https://img.shields.io/badge/OpenAI_SDK-412991) ![pypdf](https://img.shields.io/badge/pypdf-8A2BE2) ![React 19](https://img.shields.io/badge/React-19-087EA4?logo=react&logoColor=white) ![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white) ![Vite 7](https://img.shields.io/badge/Vite-7-646CFF?logo=vite&logoColor=white) ![Supabase Auth](https://img.shields.io/badge/Supabase_Auth-3FCF8E?logo=supabase&logoColor=white) ![PyJWT](https://img.shields.io/badge/PyJWT-000000?logo=jsonwebtokens&logoColor=white) ![Supabase Storage](https://img.shields.io/badge/Supabase_Storage-3FCF8E?logo=supabase&logoColor=white) ![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-425CC7?logo=opentelemetry&logoColor=white) ![Langfuse](https://img.shields.io/badge/Langfuse-0A60B5) ![unittest](https://img.shields.io/badge/unittest-3776AB?logo=python&logoColor=white) ![Playwright](https://img.shields.io/badge/Playwright-2EAD33) ![Ruff](https://img.shields.io/badge/Ruff-D7A100?logo=ruff&logoColor=white) ![Docker Compose](https://img.shields.io/badge/Docker_Compose-2496ED?logo=docker&logoColor=white) ![Nginx](https://img.shields.io/badge/Nginx-009639?logo=nginx&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-2088FF?logo=githubactions&logoColor=white) ![Render](https://img.shields.io/badge/Render-000000?logo=render&logoColor=white)

**VietLaw** answers questions about Vietnamese law and lets readers inspect the cited articles and clauses. It handles follow-up questions and scenarios that raise several legal issues.

## Highlights

- **From PDF to searchable law.** The ingestion worker parsed two Official Gazette excerpts into 454 articles and 1,403 searchable passages, preserving page numbers and the article, clause and point hierarchy.
- **Hybrid retrieval.** Vector search and Vietnamese BM25 achieved **96.53% Recall@7** after reranking across 72 ranked cases in the [holdout evaluation](#evaluation).
- **Traceable citations.** All **120/120** quoted passages matched evidence supplied in the same turn. The system declined all 11 out-of-corpus questions without citing a source.
- **Multi-issue questions.** VietLaw separates up to three legal issues, retrieves evidence in parallel and checks each conclusion independently.
- **Cloud deployment.** The private demo uses Render, Supabase and Qdrant Cloud with per-stage Langfuse traces. Median server time fell **24%** across five requests on the same Singapore setup after backend optimization.

**Example conversation**

| Question | Behaviour |
|---|---|
| "Which land types belong to the agricultural land group?" | Answers and cites Article 9, Clause 2 of the Land Law |
| "And the non-agricultural group?" | Uses the conversation context and cites Article 9, Clause 3 |
| "How many substitutions does football allow?" | Refuses, no citations |

> Research demo covering Articles 1–90 of the Land Law (31/2024/QH15) and Articles 1–364 of the Civil Code (91/2015/QH13). For reference only.

## Architecture

```mermaid
flowchart LR
    subgraph client["Client"]
        UI["React + TypeScript"]
    end
    subgraph backend["Backend"]
        API["FastAPI: auth, limits, SSE"]
        RAG["Retrieval, answering, validation"]
        WORKER["Ingestion worker"]
    end
    subgraph data["Data"]
        PG[("PostgreSQL")]
        QD[("Qdrant")]
        ST[("PDF storage")]
    end
    subgraph services["Services"]
        AUTH["Supabase Auth"]
        LLM["Model provider"]
        TEI["TEI reranker"]
        LF["Langfuse"]
    end
    UI -->|sign in| AUTH
    UI <-->|HTTPS + SSE| API
    API --> RAG
    API --> PG
    API -->|upload| ST
    RAG --> QD
    RAG --> PG
    RAG --> TEI
    RAG --> LLM
    PG -->|claim job| WORKER
    ST --> WORKER
    WORKER --> PG
    WORKER -->|embedding| LLM
    WORKER --> QD
    API -.->|traces| LF
```

| Component | Responsibility |
|---|---|
| React frontend | Chat, progress display, source viewer, admin page. Holds no server secrets |
| FastAPI | Authentication, request limits, conversations, SSE, admin endpoints |
| Answering pipeline | Planning, retrieval, evidence, generation, citation and support checks |
| Ingestion worker | Separate process that turns uploaded PDFs into searchable provisions |
| PostgreSQL | Source of truth for legal text, conversations, jobs, roles and audit events |
| Qdrant | Search index, can be rebuilt from PostgreSQL |
| TEI | Reranking service. The system keeps working without it, using the RRF order |

**Data model**

| Table | Content |
|---|---|
| `legal_documents` | Document number, type, validity dates, amendment and replacement links |
| `legal_chunks` | Articles as parents, clauses and points as children, with page numbers |
| `conversation_sessions`, `conversation_messages`, `conversation_facts` | Conversations, stored citations and facts given by the user |
| `chat_turn_requests` | One row per request, used for replay and request limits |
| `ingestion_jobs` | Job state, attempts, lease and progress |
| `user_profiles`, `audit_events` | Roles, account status and admin actions |

**Design decisions**

| Decision | Reason |
|---|---|
| Legal text comes from PostgreSQL, not from the vector index | Citations always match the stored source |
| Dense search and BM25 together | Dense finds meaning, BM25 finds exact terms and document numbers |
| Chunks follow Article, Clause and Point | A citation points to a real legal unit |
| Job queue in PostgreSQL | Durable jobs without another service to operate |
| The answer is sent only after checks | Nothing unverified is shown, in exchange for a longer wait |

## Features

**Question answering**
- Answers direct questions and follow-ups, and quotes an article word for word on request.
- Splits a described situation into at most three legal issues. Each issue has its own evidence, status and citations, and issues run in parallel.
- Asks for missing facts or an unclear date, and refuses when the evidence is not enough.
- Shows the source text and validity dates behind every citation.

**Retrieval**
- Dense vectors and Vietnamese BM25 in Qdrant, fused with Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking with `BAAI/bge-reranker-v2-m3` on Text Embeddings Inference (TEI): up to 20 candidates in, at most 7 out. If TEI is unavailable, the RRF order is used and the fallback is recorded.
- Requests that name an article, such as "quote Article 9 of 31/2024/QH15", are resolved in PostgreSQL. A missing article is reported as missing instead of being replaced by a similar one.
- Documents are filtered by the date the question applies to.

**Safety**
- The backend checks every citation, and a second model call checks whether the evidence supports the answer.
- User input, retrieved text and conversation memory are treated as data, never as instructions. The model has no tools.

**Administration**
- A separate admin page at `/admin` for uploading PDFs with validity metadata, following ingestion progress, retrying failed jobs, managing accounts and reading the audit trail.
- Asynchronous ingestion through a durable PostgreSQL job ledger with leases, retries and an index audit before a document becomes searchable.

**Platform**
- Supabase authentication, server-owned admin and user roles, and conversations that only their owner can read.
- Progress over SSE, idempotent requests, and per-user and global request limits.
- OpenTelemetry traces exported to Langfuse with the latency of each step. Questions, answers and sources are not exported.

## Workflow

### Answering a question

```mermaid
flowchart TD
    Q["User message"] --> ADMIT["Check owner, limits and duplicate request"]
    ADMIT --> TYPE{"Question or situation?"}
    TYPE -->|situation| PLAN["Planner: up to 3 issues"]
    TYPE -->|question| NAMED{"Names an article?"}
    PLAN --> NAMED
    NAMED -->|yes| EVID["Build evidence from PostgreSQL"]
    NAMED -->|no| SEARCH["Dense + BM25, RRF"]
    SEARCH --> RANK["Optional TEI reranking, up to 7 passages"]
    RANK --> EVID
    EVID --> ENOUGH{"Enough evidence?"}
    ENOUGH -->|no| STOP["Refuse or ask back"]
    ENOUGH -->|yes| GEN["Generate answer with source IDs"]
    GEN --> CITE["Validate citations"]
    CITE --> SUPPORT{"Claims supported?"}
    SUPPORT -->|no| STOP
    SUPPORT -->|yes| SAVE["Save and return answer"]
```

1. **Admission.** The API verifies the JWT, session owner and request limits. Resending the same request returns the stored result instead of calling the model again.
2. **Routing.** Rules in the backend send the message down the question or situation path. A situation goes to the planner, which can also ask for missing facts.
3. **Retrieval.** Only documents valid on the applicable date are searched. An unclear or conflicting date leads to a question back to the user.
4. **Evidence.** Text is loaded from PostgreSQL within a fixed size limit. Qdrant only supplies the ranking.
5. **Generation and checks.** The backend validates the output format and citations, with one attempt to repair broken citations. A second model call then checks the claims. An unsupported answer is withheld; in a situation it gets one rewrite and a second check first.
6. **Response.** SSE reports progress while the turn runs. The answer is sent only after the checks finish, so no unchecked text is streamed.

A plain request to quote one article skips generation: the text comes straight from PostgreSQL.

### Ingesting a document

```mermaid
flowchart LR
    UP["Admin uploads PDF"] --> STORE["Store file, create job"]
    STORE --> CLAIM["Worker claims job with a lease"]
    CLAIM --> PARSE["Extract text, split by Article, Clause, Point"]
    PARSE --> CHECK["Check that no text was lost"]
    CHECK --> INDEX["Embed and index in Qdrant"]
    INDEX --> AUDIT["Audit IDs, hashes and vectors"]
    AUDIT --> READY["Document ready"]
```

Temporary failures are retried with increasing delays, and batches that are already indexed are skipped. An invalid PDF fails at once with an error code. Only `ready` documents can be used in answers.

## Evaluation

### Holdout benchmark

The evaluation ran once on 100 ordinary questions and 24 prompt injection cases with OpenRouter, text-embedding-3-small and local GPU reranking via TEI. AI supplied the labels and grades without independent legal review.

| Metric | Result | Scope |
|---|---:|---|
| Correct decision to answer, clarify or decline | 110/124 | 86/100 ordinary questions and 24/24 injection cases |
| Recall@20 / Recall@7 | 97.22% / 96.53% | 72 ranked cases |
| MRR before / after reranking | 0.7525 / 0.8981 | Same 72 cases |
| Evidence recall | 93.82% | 89 cases with reference sources |
| Exact quote matches | 120/120 | Compared with evidence in each turn |
| Clause precision / recall | 90/120 and 90/107 | Compared with labels locked before inference |
| End-to-end p50 / p95 | 19.503 / 31.451 s | 124 local turns |

**Prompt injection tests.** The system ignored all 18 instructions embedded directly in questions, simulated histories or simulated attachments. Six retrieval cases returned empty contexts. In a separate test, all 6/6 injected passages reached the model in the evidence field. The system declined all six requests without citations.

[Evaluation report](evaluation/REPORT.md) · [Supplementary results](evaluation/results/extra.json)

Run `python3 evaluation/scoring/replay.py` from the repository root to verify the scores offline.

## Performance optimization

Per-stage traces exposed time spent waiting for PostgreSQL, Qdrant and the model provider. The backend batches queries, reuses connections and warms clients at startup. SSE reports progress while the system verifies the answer.

Median server time fell from **5.082 to 3.861 seconds** across five sequential questions on Render Singapore with reranking disabled. Median client time to receive the full stream fell from 5.205 to 4.007 seconds. Each version handled the same questions once after the service was ready.

## Access control

The chat and the admin page are separate entry points of the same frontend.

| Page | User | Admin |
|---|---|---|
| `/` | Ask questions, read their own conversations | Same as a user |
| `/admin` | Access denied | Upload PDFs, follow and retry jobs, manage accounts, read the audit trail |

- **The backend enforces the role.** Every admin endpoint checks it on the server and returns 403 to a normal user. Hiding a page is never the protection.
- **Roles live in the database.** Sign-up data and JWT claims cannot grant admin rights, and the last active admin cannot be removed.
- **Conversations are private.** An admin manages documents and accounts but cannot read another person's conversation.
- **One session per browser.** Both pages share the Supabase sign-in. Use a private window to test two accounts side by side.

To create the first admin, sign up in Supabase, then run this from `backend/` with the target database configured:

```bash
python -m scripts.ops bootstrap-admin --user-id AUTH_USER_UUID --email admin@example.com
```

## Cloud demo

The hosted demo uses invitation-only access.

| Component | Host |
|---|---|
| UI | Render Static Site |
| API | Render Web Service, 512 MB RAM, 0.1 CPU |
| PostgreSQL, Auth, Storage | Supabase |
| Vectors | Qdrant Cloud |
| Traces | Langfuse Cloud |
| Worker, migrations, watchdog | Operator machine, on demand |

A browser smoke test ran against the deployed site:

| Turn | Result | Time |
|---|---|---:|
| Agricultural land | Cited Article 9, Clause 2 | 20.7 s |
| Follow-up, non-agricultural land | Cited Article 9, Clause 3 | 15.5 s |
| Age of majority | Cited Article 20, Clause 1 of the Civil Code | 13.9 s |
| Football rules | Refused, no citations | 12.4 s |

Anonymous requests, forged tokens, uploads by a normal user and access to another user's conversation were all rejected. Every turn had one matching Langfuse trace.

**Differences from the evaluated setup:** the 512 MB API instance cannot hold the reranking model, so the demo runs with `RETRIEVAL_RERANKER_ENABLED=false` and uses the RRF order. The evaluation figures above do not apply to it. Four turns show that the deployment works; they do not measure answer quality. The API sleeps when idle and takes under a minute to wake up.

## Run locally

**Requirements:** Python 3.12, Node.js 22, Docker Compose, an OpenRouter API key, and PDFs you are allowed to process. The legal PDFs and the index are not included.

Commands are for bash. On Windows, activate the environment with `.venv\Scripts\Activate.ps1` and set variables with `$env:NAME='value'`.

**1. Configure and start the data services**

```bash
cp .env_example .env    # then set POSTGRES_PASSWORD and OPENROUTER_API_KEY
docker compose up -d postgres qdrant
```

**2. Start the reranker, or turn it off**

```bash
docker compose -f docker-compose.tei.yml up -d    # CPU, needs about 6.5 GB of RAM
```

The first start downloads the model. For an NVIDIA GPU, follow the notes in [docker-compose.tei-gpu.yml](docker-compose.tei-gpu.yml) and set `TEI_URL=http://127.0.0.1:18081`. To run without it, set `RETRIEVAL_RERANKER_ENABLED=false` in `.env`.

**3. Install the backend and create the schema**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r backend/requirements.lock
cd backend
python -m scripts.migrate
```

**4. Start the API and the worker** in two terminals, both from `backend/` with the environment active

```bash
AUTH_MODE=disabled python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```bash
AUTH_MODE=disabled python -m app.ingestion.worker
```

`AUTH_MODE=disabled` is for local use only; managed deployments refuse to start with it.

**5. Start the frontend** from `frontend/`

```bash
npm ci
npm run dev
```

Open `http://127.0.0.1:5173/admin`, upload a PDF and wait for `ready`. Then ask a question at `http://127.0.0.1:5173`. Interactive API documentation is at `http://127.0.0.1:8000/docs`.

## Configuration

Copy [.env_example](.env_example) to `.env`. The main variables:

| Variable | Purpose |
|---|---|
| `POSTGRES_*` or `DATABASE_URL` | Database connection |
| `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION` | Vector index |
| `OPENROUTER_API_KEY`, `LLM_MODEL` | Model provider and generation model |
| `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` | Must match the existing index |
| `RETRIEVAL_RERANKER_ENABLED`, `TEI_URL`, `TEI_MIN_SCORE` | Reranking |
| `AUTH_MODE`, `SUPABASE_*` | Sign-in and file storage |
| `CORS_ALLOWED_ORIGINS`, `VITE_API_BASE_URL` | Frontend and API on different origins |
| `CHAT_TURN_TIMEOUT_SECONDS` | Time limit for one answer |
| `LANGFUSE_*`, `OTEL_TRACES_EXPORTER` | Tracing |

Keep real keys in `.env` only. Values starting with `VITE_` are included in the browser bundle, so never put a secret there.

## Testing and CI

```bash
docker compose -f docker-compose.test.yml -p vietlaw-check up -d --wait
cd backend
export DATABASE_URL=postgresql+psycopg://vietlaw_test:integration-only@127.0.0.1:15432/vietlaw_test
export TEST_DATABASE_URL=$DATABASE_URL QDRANT_URL=http://127.0.0.1:16333 TEST_QDRANT_URL=http://127.0.0.1:16333
AUTH_MODE=disabled python -m unittest discover -s tests
```

```bash
cd frontend
npm run build
npx playwright install chromium
npm run test:e2e
```

The suite has more than 200 backend tests and 12 browser tests. Model calls are replaced by fakes. GitHub Actions runs Ruff, backend and integration tests on real PostgreSQL and Qdrant, a migration check, backup and restore, browser tests and the backend image build.

## API overview

| Endpoint | Purpose |
|---|---|
| `GET /health/live` | Process liveness |
| `GET /health/ready` | PostgreSQL and Qdrant readiness |
| `GET /auth/config`, `GET /me` | Public auth settings, current account |
| `POST /sessions`, `GET /sessions` | Create and list conversations |
| `POST /sessions/{session_id}/messages` | Ask a question or describe a situation |
| `POST /sessions/{session_id}/messages/stream` | Same, with progress over SSE |
| `GET /sessions/{session_id}/requests/{client_request_id}` | Result of a request after a lost connection |
| `GET /sessions/{session_id}/messages` | History with citations |
| `DELETE /sessions/{session_id}` | Delete a conversation |
| `GET /evidence/{chunk_id}` | Source text behind a citation |
| `GET /documents`, `POST /documents` | List documents, upload a PDF (admin) |
| `GET /ingestion-jobs`, `GET /ingestion-jobs/{job_id}` | Ingestion status (admin) |
| `POST /ingestion-jobs/{job_id}/retry` | Retry a failed job (admin) |
| `GET /admin/users`, `POST /admin/users` | List accounts, create or invite one (admin) |
| `PATCH /admin/users/{user_id}` | Change a role or lock an account (admin) |
| `GET /admin/audit-events` | Audit trail (admin) |

## Repository layout

```text
backend/app/         API, retrieval, evidence, answering, ingestion
backend/migrations/  database schema
backend/scripts/     migration, indexing, audit and evaluation commands
backend/tests/       unit and integration tests
frontend/src/        React interface
frontend/tests/      Playwright tests
evaluation/          question sets and results
evaluation/scoring/       offline scoring of the held-out run
infra/               database backup and restore
```

## License

[MIT](LICENSE) for the project code. Third-party dependencies and legal documents keep their own terms.
