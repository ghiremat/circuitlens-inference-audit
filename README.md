# CircuitLens Inference Audit

Circuit-level attribution and explainability engine for EU AI Act Art. 13 compliance.

Wraps [circuit-tracer](https://github.com/decoderesearch/circuit-tracer) (v0.4.1) to generate mechanistic attribution graphs showing *why* a transformer model made a prediction, paired with plain-English explanations suitable for regulatory submission.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/trace` | Synchronous circuit attribution + explanation (30-120s) |
| `POST` | `/trace/async` | Async trace — returns immediately, poll for result |
| `GET` | `/traces/{trace_id}/status` | Poll trace status/result |
| `GET` | `/traces/{system_id}` | Paginated trace history for a system |
| `GET` | `/traces/{trace_id}/export` | PDF-ready Art. 13 export bundle |
| `POST` | `/hypothesize` | Feature intervention ("what if we ablate this feature?") |
| `GET` | `/health` | Health check |

## Supported Models

| Model | Transcoder Set | Backend |
|-------|---------------|---------|
| `google/gemma-2-2b` | `gemma` (GemmaScope PLTs) | transformerlens |
| `google/gemma-2-2b` | `mntss/clt-gemma-2-2b-426k` (CLTs) | transformerlens |
| `meta-llama/Llama-3.2-1B` | `llama` (PLTs) | transformerlens |
| `meta-llama/Llama-3.2-1B` | `mntss/clt-llama-3.2-1b-524k` (CLTs) | transformerlens |

## Setup

```bash
cp .env.example .env
# Fill in DATABASE_URL, NVIDIA_API_KEY, INTERNAL_API_SECRET
```

## Deploy

```bash
docker build -t circuitlens-inference-audit .
docker run --gpus all -p 8080:8080 --env-file .env circuitlens-inference-audit
```

Requires NVIDIA GPU with >= 15GB VRAM (A10G, L4, or better).

## Architecture

- **FastAPI** service with async background task processing
- **circuit-tracer v0.4.1** for mechanistic interpretability (attribution graphs + feature interventions)
- **NVIDIA Nemotron** for plain-English Art. 13 explanations
- **Neon PostgreSQL** for immutable audit trail with RLS tenant isolation
- **CUDA 12.4** runtime with PyTorch 2.11

## License

MIT
