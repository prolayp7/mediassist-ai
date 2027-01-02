# MediAssist AI

MediAssist AI is the Python/FastAPI service for the MediAssist RAG knowledge
base. It processes authorized knowledge documents, creates embeddings, and
writes indexed vectors to Qdrant. The MediAssist CodeIgniter application
remains the authority for users, permissions, document metadata, indexing
operations, and accepted indexing results.

> **Scope:** this repository is an internal AI service, not the MediAssist MCP
> server. It currently provides internal document-processing and indexing
> endpoints; it does not expose a patient-facing chat or RAG query endpoint.
> The separate MCP server uses the MediAssist application API. There is no
> direct MCP-to-this-service connection in the current implementation.

## Contents

- [System design](#system-design)
- [Architecture and request flow](#architecture-and-request-flow)
  - [High-level design (HLD)](#31-high-level-design-hld)
  - [Low-level design (LLD)](#32-low-level-design-lld)
  - [Indexing flow](#33-indexing-flow)
  - [Current boundaries](#34-current-boundaries)
- [Security](#security)
- [Project structure](#project-structure)
- [Requirements and setup](#requirements-and-setup)
- [Configuration](#configuration)
- [Run and operate](#run-and-operate)
- [API surface](#api-surface)
- [Tests and coding standards](#tests-and-coding-standards)
- [Resolved issues recorded in history](#resolved-issues-recorded-in-history)
- [Troubleshooting](#troubleshooting)

## System design

### Responsibilities

| Component | Responsibility |
|---|---|
| MediAssist (CodeIgniter/PHP) | Owns business authorization and MySQL state; authorizes document/generation access; provides private files; records execution lifecycle and validates indexing results. |
| MediAssist AI (this repository) | Performs document extraction, normalization, chunking, embedding, authorized indexing, and callbacks to PHP. |
| Qdrant | Stores vectors and payloads in the authorized generation collection. |
| Gemini embedding API | Produces document embeddings when enabled and configured. |
| MediAssist MCP Server | Separately exposes selected MediAssist business APIs to MCP clients. It is not the transport or authentication layer for this AI service. |

### Decisions and rationale

1. **Keep the AI service separate from PHP and MySQL.** AI processing has
   different dependencies and resource limits from the web application. The
   Python process talks to PHP over authenticated HTTP and must not connect
   directly to PHP's MySQL database.
2. **Keep PHP authoritative.** Python can report its indexing result, but PHP
   validates and records the result against the operation and generation
   lifecycle. A Python response alone does not promote a generation.
3. **Use short-lived, delegated Ed25519 JWTs.** PHP issues scoped credentials
   bound to an operation and context. This allows the service to verify
   authorization using public keys without holding PHP's signing key.
4. **Authorize the target before writing.** Python asks PHP to authorize the
   specific organization, generation, document/version, content identity,
   operation, and configuration fingerprints, then checks the returned
   authorization against the request.
5. **Transfer private files from PHP, not a public upload URL.** The
   file-specific token and expected SHA-256/length bind the download to the
   authorized version. Python verifies the bytes before processing and removes
   the temporary file afterward.
6. **Use deterministic vector IDs and explicit batch verification.** The
   vector identity is derived from generation, document, version, and chunk.
   The service waits for Qdrant writes and checks the expected point IDs before
   producing its result.
7. **Budget the whole operation, not just individual calls.** The indexing
   deadline reserves time to submit the result to PHP and preserves a safety
   margin. This avoids starting work that cannot leave time for a completion
   callback.
8. **Treat uncertain outcomes as uncertain.** A lost response does not prove a
   write or callback failed. Preserve operation identity and let PHP's
   persisted lifecycle/recovery contract determine next steps; do not infer
   that a lease expiry or client cancellation stopped work.
9. **Use a modular ingestion pipeline.** Extraction, normalization, chunking,
   embedding, and indexing are separate services with typed Pydantic
   contracts. This keeps validation and provider-specific logic at clear
   boundaries.

These are current code-level design decisions, not a claim that production
deployment topology, network policy, backups, or exclusive Qdrant writer
controls have been independently verified.

## Architecture and request flow

### 3.1 High-level design (HLD)

#### Service relationship

```mermaid
flowchart LR
    Client["MCP-capable client"] --> MCP["MediAssist MCP server"]
    MCP -->|authenticated business API| PHP["MediAssist CodeIgniter API"]
    PHP --> MySQL[("MySQL")]

    PHP -->|delegated indexing execution| AI["MediAssist AI<br/>FastAPI"]
    AI -->|generation authorization,<br/>private file, lifecycle, result| PHP
    AI -->|embeddings, when enabled| Gemini["Gemini Embedding API"]
    AI -->|collection reads/writes| Qdrant[("Qdrant")]
```

The MCP service and AI service are separate integrations with PHP. MCP tool
calls do not currently route through the AI service, and the AI service does
not implement the MCP protocol. This distinction prevents MCP tool
authentication and AI indexing credentials from being confused.

### 3.2 Low-level design (LLD)

The internal router authenticates delegated credentials before dispatching
work. The indexing orchestrator coordinates generation authorization,
attempt-bound callbacks, private-file verification, the typed processing
pipeline, Qdrant writes, and PHP result acceptance.

```mermaid
flowchart TB
    subgraph PHP["MediAssist PHP / CodeIgniter"]
        PHP_AUTH["Delegated-token issuer<br/>business authorization"]
        PHP_API["Internal APIs<br/>generation, private file, lifecycle, result"]
        MYSQL[("MySQL")]
        PHP_AUTH --> PHP_API
        PHP_API --> MYSQL
    end

    subgraph AI["MediAssist AI / FastAPI"]
        MAIN["app/main.py<br/>health, readiness, middleware"]
        ROUTER["app/api/internal.py<br/>/internal/v1 routes"]
        AUTH["app/security/internal_auth.py<br/>Ed25519, scope, audience, claim validation"]
        ORCH["IndexingAuthorizationOrchestrator"]
        DEADLINE["ExecutionDeadline"]
        GEN["GenerationAuthorizationClient"]
        FILE["PrivateFileClient<br/>hash and length verification"]
        CALLBACKS["Lifecycle and result callback clients"]
        PIPE["IngestionPipeline<br/>extract -> normalize -> chunk"]
        EMBED["EmbeddingService<br/>optional Gemini"]
        INDEX["VectorIndexingService"]
        QCLIENT["MediAssistQdrantClient"]

        MAIN --> ROUTER
        ROUTER --> AUTH
        ROUTER --> ORCH
        ORCH --> DEADLINE
        ORCH --> GEN
        ORCH --> FILE
        ORCH --> CALLBACKS
        ORCH --> PIPE
        PIPE --> EMBED
        ORCH --> INDEX
        INDEX --> QCLIENT
    end

    GEN --> PHP_API
    FILE --> PHP_API
    CALLBACKS --> PHP_API
    EMBED --> GEMINI["Gemini Embedding API"]
    QCLIENT --> QDRANT[("Qdrant collection authorized by PHP")]
```

The API router is composed in `app/main.py`; handlers and shared service
instances are in `app/api/internal.py`. The `MediAssistQdrantClient` only
operates on the collection returned by PHP authorization. This diagram is a
code-level component view, not a deployment or network-security diagram.

### 3.3 Indexing flow

```mermaid
sequenceDiagram
    participant PHP as MediAssist PHP
    participant AI as MediAssist AI
    participant Gemini as Gemini Embeddings
    participant Q as Qdrant

    PHP->>AI: POST internal indexing execute + delegated credentials
    AI->>AI: Validate signed token, scope, audience, operation and claim context
    AI->>PHP: Start lifecycle callback (attempt-bound)
    AI->>PHP: Authorize generation/collection
    PHP-->>AI: Authorized collection and matching operation context
    AI->>PHP: Download private document with delegated file token
    PHP-->>AI: File bytes + SHA-256 and length
    AI->>AI: Verify file identity; extract, normalize and chunk
    AI->>Gemini: Embed chunks (only when transmission is enabled)
    Gemini-->>AI: Embeddings
    AI->>Q: Upsert deterministic point IDs with wait=true
    AI->>Q: Retrieve expected point IDs for verification
    Q-->>AI: Found point records
    AI->>PHP: Submit result with delegated result token and claim context
    PHP-->>AI: Accepted/duplicate response for matching operation
    AI-->>PHP: Completed only after confirmed PHP acceptance
```

If execution or callback confirmation is lost, the service returns an
uncertain outcome instead of inventing success. Attempt identity and lifecycle
callbacks are used to prevent an old attempt's result from being mistaken for
the current attempt.

### 3.4 Current boundaries

- Python currently writes directly to Qdrant as part of indexing. The PHP
  contract validates and records results, but this code does not establish
  infrastructure-level exclusive-writer enforcement.
- PHP owns MySQL state. Python has no PHP database client or database
  credentials.
- MCP remains its own service and calls MediAssist business APIs. It does not
  provide the private document transfer or indexing execution protocol.
- The endpoint list below is not a public patient API and should not be exposed
  as one.

## Security

### What is enforced and why

| Control | Implementation and purpose |
|---|---|
| Delegated authentication | Internal calls use Ed25519-signed JWTs. The AI service verifies signatures using configured public keys; the PHP private signing key belongs on the PHP side only. |
| Narrow authorization | Tokens require a supported scope, matching operation audience, active user status, issuer, subject, timestamps, permission version, JTI, and operation ID. Index execution credentials also bind document/generation/configuration and P2 claim context. |
| Context binding | Execution, file-read, generation-authorization, lifecycle, and result tokens have distinct scopes/audiences and validated context. The top-level execution bearer is compared with the bundled execution token. |
| Private-file integrity | Downloads require delegated authorization and exact expected SHA-256/length. The streamed file is bounded, verified, written with owner-only permissions, and removed after processing or failure. |
| Resource limits | Request body size, extraction size/page/character limits, normalization/chunk limits, processing timeouts, embedding batch sizes, and Qdrant timeouts are configurable. |
| TLS verification | HTTP clients verify TLS by default. Keep verification enabled outside local development and use HTTPS for non-loopback service URLs. |
| Safe errors and logs | Unexpected exceptions return a generic message; structured logs carry correlation/operation IDs and safe error codes rather than raw document contents or bearer tokens. |
| Lifecycle/result checks | Callback responses must confirm the expected attempt and state. A result is considered accepted only when PHP confirms the operation and correlation identity. |
| Generation isolation | The PHP authorization response must match the requested collection and generation context. Collection naming and point metadata are checked before the write. |

### Operational requirements

- Do not commit `.env`, private keys, API keys, bearer tokens, patient data, or
  production data. `.env.example` contains placeholders, not usable
  credentials.
- Keep the PHP delegated-token private key outside this repository. Configure
  only its corresponding public key(s) in this service.
- Set `GEMINI_API_KEY` only in the runtime secret store. Keep
  `GEMINI_EMBEDDING_TRANSMISSION_ENABLED=false` until external transmission is
  explicitly approved and configured.
- Set `QDRANT_API_KEY` using a least-privilege credential and protect Qdrant
  behind the deployment's private network and TLS controls. A `QDRANT_URL`
  beginning with `http://` is accepted for local development; it is not a
  recommendation for production.
- `QDRANT_REQUIRED=false` skips Qdrant connectivity in readiness checks; it
  does not make an indexing request independent of Qdrant.
- Network-level controls must still prevent unintended service access. The
  application code alone does not prove production firewall rules, exclusive
  writer status, backup integrity, or restore readiness.
- This is a document indexing component, not a clinical decision system.
  Outputs must not independently diagnose, prescribe, or make clinical
  decisions.

## Project structure

```text
app/
  main.py                         FastAPI app, middleware, health/readiness
  api/internal.py                 Internal FastAPI routes and service composition
  core/
    config.py                     Validated environment settings
    execution_deadline.py         Whole-operation and callback budget
    logging.py                    Structured JSON logging
    middleware.py                 Correlation IDs and request-size limits
  schemas/
    authorization.py              Delegated credentials and claim context
    chunking.py                   Chunking request/result contracts
    embedding.py                  Embedding request/result contracts
    extraction.py                 Extraction request/result contracts
    indexing.py                   Index execution request/result/error contracts
    ingestion.py                  Ingestion request/result contracts
    normalization.py              Normalization request/result contracts
    qdrant.py                     Qdrant point and payload contracts
  security/internal_auth.py       Ed25519 delegated-token verification
  services/
    extraction/                   PDF, DOCX, Markdown and text adapters/services
    normalization/                Deterministic text cleanup and stage errors
    chunking/                     Structure/token-aware chunks and token counting
    embedding/                    Provider interface, Gemini adapter and batches
    ingestion/                    Extraction-to-chunk pipeline orchestration
    file_transfer/                Authorized private-file download and integrity
    generation_authorization/     PHP generation/collection authorization client
    indexing/                     Authorization, orchestration, lifecycle, result and Qdrant
    qdrant/                       Qdrant client, collection naming and errors
    status/                       PHP operation-status client
tests/
  test_indexing_execution_deadline.py       Deadline and external timeout tests
  test_indexing_lifecycle_callbacks.py      Attempt-bound credential/callback tests
.env.example                      Environment-variable template with safe placeholders
pyproject.toml                    Python version, dependencies and build metadata
.vscode/settings.json             Workspace-specific editor settings
```

Every package's `__init__.py` marks a Python package; the modules above hold
the application behavior. `__pycache__/` contains generated bytecode rather
than source and is not an application configuration location.

The service modules are organized as follows:

| Location | Responsibility |
|---|---|
| `app/main.py`, `app/api/internal.py` | Compose the FastAPI application, register health/readiness and internal routes, and wire shared services. |
| `app/core/config.py`, `execution_deadline.py`, `logging.py`, `middleware.py` | Validate settings and deadlines; provide structured logging, request limits, and correlation-ID middleware. |
| `app/schemas/*.py` | Typed request/response and domain contracts for authorization, extraction, normalization, chunking, ingestion, embeddings, indexing, and Qdrant payloads. |
| `app/security/internal_auth.py` | Verify Ed25519 bearer tokens, key IDs, issuer, scope-specific audience, claims, operation context, and delegated permissions. |
| `app/services/extraction/*.py` | Extract text from PDF, DOCX, Markdown, and plain-text inputs; enforce extraction constraints. |
| `app/services/normalization/*.py` | Normalize extracted text and surface typed normalization errors. |
| `app/services/chunking/*.py` | Count tokens, split content into bounded chunks, and surface chunking errors. |
| `app/services/embedding/*.py` | Define the embedding provider, Gemini adapter, service, and batch pipeline. |
| `app/services/ingestion/*.py` | Coordinate extraction, normalization, and chunking into an ingestion result. |
| `app/services/file_transfer/private_file_client.py` | Download PHP-authorized private files and verify expected integrity metadata. |
| `app/services/generation_authorization/client.py` | Request PHP authorization for an indexing generation and its collection/configuration. |
| `app/services/indexing/*.py` | Authorize and orchestrate indexing, execute attempts, report lifecycle events, write vectors, and submit results to PHP. |
| `app/services/qdrant/*.py` | Create the Qdrant client, derive collection names, and expose typed vector-store errors. |
| `app/services/status/operation_status_client.py` | Query operation status from the PHP integration. |
| `tests/test_indexing_execution_deadline.py` | Cover indexing deadlines and timeout boundaries. |
| `tests/test_indexing_lifecycle_callbacks.py` | Cover attempt-bound lifecycle callback behavior. |

## Requirements and setup

### Prerequisites

- Python 3.11 or newer (`pyproject.toml` sets `requires-python = ">=3.11"`).
- Git, pip, and OpenSSL for local delegated-key setup.
- For a complete indexing integration: a reachable MediAssist PHP API, valid
  delegated-token public-key configuration, Qdrant, and an approved Gemini
  embedding configuration.
- Docker is optional for running a disposable/local Qdrant instance.

The project declares dependency ranges in `pyproject.toml`; it currently has
no committed Python lockfile. Resolve and lock dependencies in the deployment
process if reproducible builds are required.

### Local development setup

Clone the repository if it is not already checked out, then create the
environment from the repository root:

```bash
git clone https://github.com/prolayp7/mediassist-ai.git
cd mediassist-ai
python3 --version
python3 -m venv .venv
```

Activate the virtual environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1
```

Install the project and its declared dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

Create local configuration:

```bash
cp .env.example .env
```

Edit `.env` for the local services you intend to use. Do not copy real secrets
into `.env.example` or commit `.env`. The placeholder Ed25519 public key in the
example is intentionally invalid and must be replaced for authenticated
internal calls.

For local development only, create an Ed25519 keypair outside the repositories:

```bash
mkdir -p ~/.config/mediassist
chmod 700 ~/.config/mediassist
umask 077
openssl genpkey -algorithm Ed25519 \
  -out ~/.config/mediassist/rag-signing-private.pem
openssl pkey \
  -in ~/.config/mediassist/rag-signing-private.pem \
  -pubout \
  -out ~/.config/mediassist/rag-signing-public.pem
chmod 600 ~/.config/mediassist/rag-signing-private.pem
```

For local development, store `rag-signing-private.pem` outside both
repositories and configure only the PHP process to read it as
`RAG_DELEGATED_PRIVATE_KEY`. Set the matching `RAG_DELEGATED_KEY_ID` in PHP.
In production, use secret storage accessible only to the PHP service.
For a local PHP signing key ID of `configured`, put the public PEM in
`RAG_INTERNAL_AUTH_PUBLIC_KEY`. For any other `kid`, put that PEM in both
`RAG_INTERNAL_AUTH_PUBLIC_KEY` and the matching `kid` entry in
`RAG_INTERNAL_AUTH_PUBLIC_KEYS_JSON`. The single-key setting is registered as
`configured`; the additional JSON entry maps the same key to PHP's custom
`kid`. The current readiness/configuration check requires the single-key
setting to be non-empty even when a custom-key entry is present. For example:

```dotenv
RAG_INTERNAL_AUTH_PUBLIC_KEY="-----BEGIN PUBLIC KEY-----\n<public-key-body>\n-----END PUBLIC KEY-----"
RAG_INTERNAL_AUTH_PUBLIC_KEYS_JSON=[{"kid":"local-rag-2026-01","public_key":"-----BEGIN PUBLIC KEY-----\\n<public-key-body>\\n-----END PUBLIC KEY-----"}]
```

Replace `<public-key-body>` with the generated public key contents and make
the JSON `kid` exactly match PHP's `RAG_DELEGATED_KEY_ID`. The public key is
not secret; the private key is. Do not overwrite an existing production key
or key-rotation policy.

The delegated-token issuer must match PHP's configured issuer. The AI
service's `RAG_INTERNAL_AUTH_AUDIENCE` is also required configuration; each
operation token must additionally use the audience mapped to its single
scope by the AI service's internal-token contract.

The AI service does not use `MCP_INTROSPECTION_SECRET` or
`MCP_AUDIT_REPORT_SECRET`; those keys belong to the separate MCP/PHP
integration. Do not copy them into this service's `.env`.

Before starting AI, complete the PHP application's own local setup (including
its database and delegated-token configuration). In a separate terminal, run
its CodeIgniter development server, adjusting the path if needed:

```bash
cd /path/to/mediassist
php spark serve --host 127.0.0.1 --port 8080
```

Keep `MEDIASSIST_PHP_BASE_URL=http://127.0.0.1:8080` in the AI `.env` when
using that address.

For a local Qdrant instance with persistent Docker-managed storage, run this
in a separate terminal:

```bash
docker run --rm --name mediassist-ai-qdrant \
  -p 127.0.0.1:6333:6333 \
  -v mediassist-ai-qdrant:/qdrant/storage \
  qdrant/qdrant
```

The named volume persists after the container stops. This binds Qdrant to
loopback only; do not publish a development vector store publicly. Set
`QDRANT_REQUIRED=true` if readiness should check the local Qdrant connection.

## Configuration

`app/core/config.py` reads `.env` and environment variables through
`pydantic-settings`. Environment variable names are case-insensitive. The
complete setting list and example values are in [.env.example](.env.example).

| Group | Important settings | Purpose |
|---|---|---|
| App | `APP_ENV`, `APP_HOST`, `APP_PORT`, `APP_LOG_LEVEL`, `APP_MAX_REQUEST_SIZE_BYTES`, `APP_TEMP_STORAGE_DIRECTORY` | Runtime mode, listener, logging, body limit, and private temporary-file directory. |
| Processing | `APP_PROCESSING_LIMITS_JSON`, `EXTRACTION_*`, `NORMALIZATION_*`, `CHUNK_*` | Bound document/batch workload and configure extraction, normalization, and chunking. Invalid processing-limit JSON or inconsistent chunk sizes fail validation/readiness. |
| Embeddings | `GEMINI_API_KEY`, `GEMINI_EMBEDDING_*`, `EMBEDDING_BATCH_*` | Provider, model, dimensions, batch limits, retry/timeouts, and explicit external-transmission gate. |
| Qdrant | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_TIMEOUT_SECONDS`, `QDRANT_REQUIRED`, `QDRANT_TLS_VERIFY`, `QDRANT_TENANT_ID`, `QDRANT_INDEX_*` | Vector-store connection, tenant, timeouts, batch/retry behavior, and whether readiness requires a Qdrant connection. |
| PHP internal auth | `RAG_INTERNAL_AUTH_ISSUER`, `RAG_INTERNAL_AUTH_AUDIENCE`, `RAG_INTERNAL_AUTH_PUBLIC_KEY`, `RAG_INTERNAL_AUTH_PUBLIC_KEYS_JSON`, `RAG_INTERNAL_AUTH_CLOCK_SKEW_SECONDS` | Verify PHP-issued delegated tokens and support key IDs/rotation. |
| PHP callbacks | `MEDIASSIST_PHP_BASE_URL`, `MEDIASSIST_PHP_REQUEST_TIMEOUT_SECONDS`, `MEDIASSIST_PHP_TLS_VERIFY` | Private file, authorization, lifecycle, and result HTTP calls back to PHP. |
| Index deadlines | `RAG_AI_EXECUTION_TIMEOUT_SECONDS`, `RAG_AI_EXECUTION_SAFETY_MARGIN_SECONDS`, `RAG_AI_REQUEST_TIMEOUT_SECONDS` | Bound execution and reserve callback time. Settings validation rejects inconsistent budgets. |

Notable example defaults include listener port `8002`, local Qdrant at
`http://127.0.0.1:6333`, Qdrant readiness not required, Gemini transmission
disabled, and a 180-second indexing execution deadline. These are development
defaults, not production recommendations.

## Run and operate

### Start the development server

With the virtual environment active and `.env` configured:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8002 --reload
```

The app's default listener settings are `APP_HOST=127.0.0.1` and
`APP_PORT=8002`. The command supplies those values explicitly; change the
command as needed for a local environment. Do not bind a development server to
all interfaces on an untrusted network.

### Check health and readiness

In another terminal:

```bash
curl --fail-with-body http://127.0.0.1:8002/health
curl --fail-with-body http://127.0.0.1:8002/ready
```

- `/health` reports that the process is running.
- `/ready` validates processing settings, temporary storage, internal auth
  configuration, and (when `QDRANT_REQUIRED=true`) Qdrant connectivity. In
  production it also requires internal auth to be configured.
- A `503` readiness response includes safe check names such as
  `processing_limits`, `temporary_storage`, `internal_auth`, `qdrant`, or
  `production_security`; fix the named configuration/dependency and retry.

### Useful development commands

```bash
# Run all unittest-discoverable tests
python -m unittest discover -s tests -v

# Compile Python source and tests without running the app
python -m compileall -q app tests

# Check installed dependency metadata
python -m pip check
```

There is currently no formatter, linter, or type-checker configured in
`pyproject.toml`; do not treat an unconfigured tool as a passing project check.

### Stop and restart

Stop the foreground development server with `Ctrl+C`. After changing
configuration, restart the process so Pydantic settings are loaded again.

## API surface

The FastAPI application is composed in `app/main.py`. Interactive Swagger and
ReDoc routes are disabled. The current internal router prefix is
`/internal/v1`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Process liveness response. |
| `GET` | `/ready` | Configuration and optional dependency readiness checks. |
| `POST` | `/internal/v1/auth-check` | Validate the delegated bearer token and return safe identity scope information. |
| `POST` | `/internal/v1/extraction` | Extract text from an uploaded document (delegated file-read scope). |
| `POST` | `/internal/v1/ingestion` | Run the ingestion pipeline over submitted document input (delegated file-read scope). |
| `POST` | `/internal/v1/chunking` | Chunk validated normalized content (delegated file-read scope). |
| `POST` | `/internal/v1/normalization` | Normalize validated extraction output (delegated file-read scope). |
| `POST` | `/internal/v1/knowledge/indexing/execute` | Execute a PHP-authorized indexing operation with attempt-bound lifecycle callbacks. |

These routes are internal integration contracts. They require the correct
delegated credentials and must not be used as unauthenticated public endpoints.
Request/response schemas and exact field validation live in `app/schemas/` and
`app/api/internal.py`.

## Tests and coding standards

### Test suite

Tests use Python's built-in `unittest` runner and mock external providers and
HTTP calls. The focused current test files cover indexing execution deadlines
and lifecycle credential/callback behavior.

Run the suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

Tests should not require production PHP, Gemini, or Qdrant credentials. Do not
point tests at production services.

### Coding standards

- Follow the existing Python style: four-space indentation, descriptive
  `snake_case` functions/variables, `PascalCase` classes, and standard-library
  imports before third-party and local imports.
- Add type annotations to function inputs/outputs and use Pydantic models for
  service/API contracts.
- Validate external data at boundaries. Keep authorization scope, audience,
  operation ID, context, hashes, byte lengths, and claim identity checks
  explicit.
- Reuse service clients and exception types rather than duplicating transport
  or validation behavior.
- Keep secrets out of logs, response bodies, tests, and committed files. Use
  safe error messages and preserve useful correlation IDs.
- Bound external calls with configured timeouts and respect the shared
  execution deadline when indexing.
- When a callback or provider outcome is ambiguous, represent the uncertainty
  explicitly; do not return success-shaped fallbacks or trigger unapproved
  redispatch.
- Add focused tests for changed behavior, especially mismatched credentials,
  deadline boundaries, external-call failures, and uncertain outcomes.
- Keep the PHP-owned authorization and lifecycle contract in sync with the
  CodeIgniter repository when changing cross-service schemas.

## Resolved issues recorded in history

The following are evidenced by commit subjects in this repository. This is a
summary of recorded implementation changes, **not** a complete incident log
or a claim that every historical operational error is documented.

| Recorded issue/change | Resolution represented in project history |
|---|---|
| PHP/Python delegated context and claim contract mismatch (`5dc852d`) | Aligned delegated context and claim handling across the two services. |
| Indexing operation/result contract alignment (`8f5a5dc`) | Established a versioned contract shared by PHP and Python. |
| Result validation and lifecycle recording (`74e615e`) | Added PHP-side independent result validation and generation lifecycle recording. |
| Generation/collection authorization (`1aa5a89`) | Added an authenticated authorization contract for a specific indexing operation and Qdrant collection. |
| Private document access (`f1f3abe`) | Added short-lived PHP-authorized file transfer for Python processing. |
| Whole-operation timeout (`247d5f7`) | Added a configurable indexing deadline with time reserved for result submission and safety margin. |
| Authenticated indexing execution endpoint (`e826168`) | Added the PHP-authorized Python execution endpoint and credential validation. |
| Execution attempt identity and callback acceptance (`d197206`) | Added authenticated lifecycle callbacks, durable PHP/MySQL attempt records, attempt-specific identity, redispatch protection, and exact-attempt result acceptance. |

See `git log --oneline` for the complete available commit history. For a new
production incident, record the observed error, affected version, evidence,
root cause, mitigation, and regression test in the incident/change system
rather than inferring details from a commit title.

## Troubleshooting

| Symptom | Checks and next step |
|---|---|
| App fails during startup with settings validation error | Read the validation message; check numeric ranges, supported `APP_ENV`, embedding dimensions/task type, execution timeout relationships, and JSON in `APP_PROCESSING_LIMITS_JSON`. |
| `/health` works but `/ready` returns `503` | Inspect the returned `errors` list. Configure signing public keys/issuer/audience, ensure the temp directory is writable, correct processing limits, and check Qdrant only if it is required. |
| Internal request returns `401` | Confirm a Bearer token is present, unexpired, signed with EdDSA, signed by a configured public key `kid`, and has expected issuer and required claims. Never paste the token into logs or issue reports. |
| Internal request returns `403` | Confirm scope, audience, operation ID, credential-bundle binding, and exact operation/claim context agree with PHP's contract. |
| Private-file request is rejected or hash validation fails | Check PHP file authorization, version identity, expected hash/length, and the PHP service URL/TLS path. Do not bypass identity validation. |
| Gemini embedding fails | Check the secret is set, transmission is explicitly enabled, model/dimensions are compatible, and provider timeout/quota is available. Do not enable transmission just to silence an error. |
| Qdrant is unreachable or collection is incompatible | Check URL, TLS, API key, tenant/generation collection authorization, and configured timeout. Do not point at production to test connectivity or mutate collections without approval. |
| Indexing returns an uncertain outcome | Preserve the same operation identity and follow the PHP operation status/recovery contract. A timeout is not proof that the Qdrant write or PHP callback failed; do not manually redispatch based only on the timeout. |
| A local test cannot import a dependency | Activate `.venv`, then run `python -m pip install -e .`. Do not install unrelated packages until the missing dependency is identified. |
