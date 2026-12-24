# FinRAG-Eval Lab — Production Deployment Runbook

This guide covers every DevOps artifact included in the repository and how to deploy **FinRAG-Eval Lab** cleanly across local Docker, GHCR, Google Cloud Run, Kubernetes, and Hugging Face Spaces.

---

## 1. What Was Hardened

| Artifact | Purpose |
|---|---|
| `.dockerignore` | Excludes `.env`, `.venv/`, `.git/`, `data/raw/` (~74 MB), `vectorstores/`, `logs/`, and dev docs from Docker build contexts |
| `requirements-deploy.txt` | Lean runtime deps (drops `deepeval`, `pytest`, `sec-edgar-downloader`, `bs4`, `lxml`) |
| `Dockerfile` | Multi-stage build with **CPU-only PyTorch** (~2 GB smaller than CUDA), non-root `appuser` (`UID 10001`), dynamic `${PORT:-8000}`, Python `HEALTHCHECK`, optional `PREBUILD_INDEX=1` |
| `scripts/bootstrap_index.py` | Idempotent startup builder that constructs `vectorstores/v3_table_fixed` from `data/processed/` if missing |
| `docker-compose.yml` | Hardened local stack (`no-new-privileges`, `cap_drop: [ALL]`, `2 GiB` / `2 vCPU` limits, read-only data mounts, named volumes, `tmpfs /tmp`) |
| `deploy/k8s/` | Kustomize manifests: `ConfigMap`, `Secret` template, `Deployment` (zero-downtime `maxUnavailable: 0`, startup/readiness/liveness probes, non-root `securityContext`), `Service`, `HPA` (1–4 pods) |
| `deploy/nginx.conf` | Reverse-proxy config with security headers, rate limiting (`10 req/min` on `/api/`), unthrottled `/health`, and `120s` timeouts for multi-hop LLM calls |
| `.github/workflows/eval_gate.yml` | 3-job CI/CD: (1) `pytest` + `run_suite --safety-only`, (2) Trivy fs/secret/misconfig scan, (3) multi-stage Docker build, PR Trivy scan, and **GHCR push** on `main` |
| `Makefile` | Unified targets (`make test`, `make eval-ci`, `make eval-full`, `make index`, `make docker-build`, `make docker-up`, `make k8s-dry-run`) |

---

## 2. Option A — Local Hardened Docker Compose

```bash
# Ensure .env contains GROQ_API_KEY (and optional TAVILY_API_KEY)
cp .env.example .env

# On Linux hosts, ensure bind-mounted writable dirs match container UID 10001:
# mkdir -p logs results && sudo chown -R 10001:10001 logs results

# Build & start (first startup auto-builds v3_table_fixed into a named volume)
docker compose up --build -d

# Or bake v3_table_fixed directly into the image for instant restarts
PREBUILD_INDEX=1 docker compose up --build -d

# Verify health & logs
curl http://localhost:8000/health
docker compose logs -f finrag
```

---

## 3. Option B — Google Cloud Run (Recommended Serverless Prod)

Uses **2 GiB RAM / 2 vCPU**, dynamic `$PORT` (`8080`), scales to zero when idle, and keeps keys in Secret Manager.

```bash
# 1. Build with prebuilt index so cold starts skip indexing
docker build -t gcr.io/<PROJECT_ID>/finrag-eval-lab:latest --build-arg PREBUILD_INDEX=1 .
docker push gcr.io/<PROJECT_ID>/finrag-eval-lab:latest

# 2. Deploy
gcloud run deploy finrag-eval-lab \
  --image gcr.io/<PROJECT_ID>/finrag-eval-lab:latest \
  --region us-central1 \
  --memory 2Gi \
  --cpu 2 \
  --port 8080 \
  --timeout 120 \
  --min-instances 0 \
  --max-instances 3 \
  --set-env-vars ENVIRONMENT=production,ENABLE_WEB_SEARCH_FALLBACK=false \
  --set-secrets GROQ_API_KEY=groq-api-key:latest \
  --allow-unauthenticated
```

---

## 4. Option C — Kubernetes (`deploy/k8s/`)

```bash
# 1. Create secrets in the cluster (never commit real secret values)
kubectl create secret generic finrag-secrets \
  --from-literal=GROQ_API_KEY="your_groq_key" \
  --from-literal=TAVILY_API_KEY="your_tavily_key"

# 2. Update the image owner in deploy/k8s/deployment.yaml (from GHCR workflow)
#    e.g., ghcr.io/prvn-kumar01/finrag:latest

# 3. Validate & apply
kubectl apply --dry-run=client -k deploy/k8s/
kubectl apply -k deploy/k8s/

# 4. Verify rollout & probes
kubectl rollout status deployment/finrag-eval-lab
kubectl get pods,svc,hpa
```

---

## 5. Option D — Hugging Face Spaces (Best Free Demo — 16 GB RAM)

1. Create a new Space → SDK: **Docker**.
2. Push this repo (set Space Secrets: `GROQ_API_KEY`, optional `TAVILY_API_KEY`).
3. Set Space Variables: `PORT=7860`, `ENVIRONMENT=production`.
4. HF Spaces builds the Dockerfile and exposes the dashboard at `https://<user>-<space>.hf.space`.

---

## 6. Production Security & Rollback Checklist

- **Secrets:** Never commit `.env` or `secret.yaml`. Pass API keys via platform secret managers only.
- **Vulnerability gates:** Trivy scans in `.github/workflows/eval_gate.yml` default to `exit-code: "0"` (non-blocking report mode); switch to `"1"` to fail PRs on `HIGH`/`CRITICAL` fixable CVEs.
- **CORS:** Restrict `allow_origins` in `api/main.py` before pairing with a separate custom domain.
- **Admin endpoint:** `POST /api/v1/eval/run` writes to `results/`; restrict it behind authentication or internal network policy on public deployments.
- **Rollback:**
  - **Cloud Run:** `gcloud run services update-traffic finrag-eval-lab --to-revisions=<PREV_REV>=100`
  - **Kubernetes:** `kubectl rollout undo deployment/finrag-eval-lab`
  - **GHCR:** Pin `image: ghcr.io/<owner>/finrag:sha-<commit>` instead of `:latest` for deterministic deployments.
- **Note on local validation:** Docker Desktop daemon was not running when these manifests were authored; YAML syntax, Python bootstrap script, and pytest suite were verified locally. Run `docker compose up --build` once Docker Desktop is active.
