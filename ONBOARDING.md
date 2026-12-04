# Project Onboarding Guide

> **Who this is for:** a new engineer joining this project.
> **Who wrote it:** the engineer who built the pipeline, explaining it the way I wish someone had explained it to me.
> **How to read it:** skim sections 1–4 first (the *why*), then read section 5–7 with the code open. Keep it beside you during your first week.

---

## 1. What this project is (the 30-second version)

This is an **end-to-end recommendation and ranking system** built on public e-commerce review data. Given a user's past interactions, it recommends products they are likely to engage with next.

It is deliberately built as a **two-stage system**, which is how real recommenders work:

1. **Retrieval (candidate generation):** cheaply narrow a huge catalog down to ~200 plausible items.
2. **Ranking:** use a stronger model to order those ~200 items and return the top-K.

The whole pipeline is also wrapped in a **FastAPI + Redis + SQLite + Docker** serving stack with metrics, so it does not stop at a notebook. That is the "end to end" promise: raw data → trained models → evaluated results → a running API.

One thing to internalize early: this is a **research prototype and portfolio project**, not a production business system. The README is careful about this, and we should be too. There are no real users, no clicks, no revenue, and no A/B tests.

---

## 2. What problem are we solving, and why?

### The problem

E-commerce catalogs are huge and sparse. Most users interact with a tiny fraction of items, and most items have very few interactions. We want to answer:

> **"For this user, which items should we show next, and in what order?"**

Doing that directly against a 14k-item catalog is expensive and noisy. So we split the problem:

- **Retrieval** answers *"what is even worth considering?"* It must be fast, and it must cover different kinds of users and items.
- **Ranking** answers *"of the candidates, which are best and in what order?"* It can be slower and more accurate because it only sees a small pool.

### Why we built *this* version

Beyond just "build a recommender", the project was built to answer specific engineering and research questions that make a recommender *trustworthy*:

- **Leakage-aware evaluation.** Most student recommender projects accidentally leak future information. We build strict per-user chronological splits and evaluate on a genuinely held-out last interaction.
- **Honest baselines.** We compare a neural Two-Tower model against Popularity and ItemCF, and we report when the neural model *loses* (it does, on accuracy versus ItemCF).
- **Cold-start retrieval.** What do you do when an item has zero training interactions? We add a content (metadata) channel and measure it on strict-cold users.
- **Offline/online consistency.** Does the API return exactly what the offline ranker would? We check Top-10 parity for fixed users.
- **Reproducibility.** Configs, checksums, version manifests, and promotion gates, not vibes.

So the real deliverable is not only a model — it is a **reproducible, measured, deployable pipeline** with its trade-offs documented.

---

## 3. The data we build on

| Item | Detail |
| --- | --- |
| Source | UCSD McAuley Lab, **Amazon Reviews 2018, Video Games 5-core** (public) |
| Interactions | Reviews (user, item, timestamp, rating) |
| Metadata | Product title, brand, category path |
| Positive signal | Ratings **≥ 3** are treated as implicit positive feedback |
| Interactions used | **197,597** processed interactions |
| Evaluated users / items | **19,621 users / 14,391 items** |
| Retrieval-training catalog | **13,923 items** |
| Second category (extension) | **Musical Instruments**, for replication |

Two caveats you must keep in mind:

1. A review is **not** an impression, click, or purchase. We only have "the user reviewed this and gave ≥3 stars". Any claim about CTR or conversion would be wrong.
2. The metadata is a **static snapshot**. We cannot prove when a title/brand was historically available, so content features are used only as a cold-start signal, with that limitation stated in the reports.

How an interaction flows through cleaning (`src/recsys/data/clean.py`):

- Keep required fields, drop nulls.
- Convert timestamps to UTC, normalize IDs to contiguous `user_idx`/`item_idx`.
- Remove exact duplicates, then keep each user's last review per item.
- Keep rating ≥ `min_rating` (3.0).
- Apply **iterative 5-core** filtering: users and items must each appear ≥ 5 times, repeated until stable.
- Cap total interactions for tractability.

Then `src/recsys/data/split.py` performs the most important design decision:

```
For each user, sorted by time:
  ...all older interactions... -> retrieval_train
  3rd-from-last interaction     -> rank_train
  2nd-from-last interaction     -> validation
  last interaction              -> test
```

Each user needs ≥ 5 interactions. The split validator enforces **strict** time ordering and checks that target items never appeared earlier in that user's history. This is the backbone of every metric we report.

---

## 4. The big picture

```mermaid
flowchart LR
    subgraph Offline[Offline: data + training + evaluation]
      A[Raw Amazon reviews + metadata] --> B[clean + 5-core]
      B --> C[per-user temporal split]
      C --> D1[Popularity]
      C --> D2[ItemCF]
      C --> D3[Two-Tower + FAISS]
      C --> D4[TF-IDF content]
      D1 --> E[RRF fusion to 200 candidates]
      D2 --> E
      D3 --> E
      D4 --> E
      E --> F[16 or 18 features]
      F --> G[LightGBM LambdaRank]
      G --> H[Offline metrics + saved artifacts]
    end

    subgraph Online[Serving]
      I[GET /recommend/user_id] --> J[load history]
      J --> K[4 retrieval channels]
      K --> L[RRF -> 200 candidates]
      L --> M[build features -> LambdaRank]
      M --> N[top-K]
      N --> O[Redis cache + SQLite feedback + Prometheus metrics]
    end

    H --> Online
```

The key idea: **the offline and online paths share the same logic**. Offline we evaluate it; online we serve it. A parity check verifies they agree.

---

## 5. End-to-end offline flow (step by step)

Everything is driven by YAML configs in `configs/` and Python entry points in `src/recsys/` (or thin wrappers in `scripts/`).

### Step 1 — Download and audit the raw data

`src/recsys/data/download.py`

- Downloads the review and metadata `.jsonl.gz` files atomically.
- Streams them to validate JSON shape and required fields.
- Writes a manifest with **SHA-256 checksums** so later steps can prove which data was used.

### Step 2 — Clean the interactions

`src/recsys/data/clean.py`

- Filters, deduplicates, applies 5-core, creates mappings and Parquet tables:
  - `data/processed/.../interactions_clean.parquet`
  - `items.parquet`, `users.parquet`, mappings under `artifacts/.../mappings/`
- Writes a `data_manifest.json` describing every stage count and output hash.

### Step 3 — Create leakage-safe splits

`src/recsys/data/split.py` writes `interactions.parquet` with a `split` column and validates:
strict time ordering, one target per user per split, and no target repeated from history.

### Step 4 — Build retrieval channels

All channels are fit **only on `retrieval_train`** unless noted.

| Channel | File | How it scores |
| --- | --- | --- |
| Popularity | `retrieval/popularity.py` | `log1p(interaction_count)`, unseen items only |
| ItemCF | `retrieval/itemcf.py` | Cosine-normalized item co-occurrence over recent history, recency decay, top-200 neighbors |
| Two-Tower | `retrieval/two_tower.py` + `retrieval/train.py` | User tower (ID + mean/GRU history + length) and item tower, L2-normalized dot product |
| Content | `retrieval/content.py` | TF-IDF over title + brand + category; cosine to the mean history vector |

**Two-Tower detail worth knowing:** it is trained with an in-batch softmax (multi-positive), with optional **logQ sampling correction**. The first neural model actually underperformed Popularity; logQ correction raised validation Recall@100 from ~4.64% to ~11.47% across seeds (at the cost of coverage). That story is documented so nobody "fixes" it by accident.

**FAISS** (`retrieval/faiss_index.py`) stores the item vectors in an exact `IndexFlatIP` index, maps internal rows back to stable `item_idx`, and supports seen-item filtering. At this catalog size, exact search is cheap and avoids approximate-index errors.

**Content** is fitted on retrieval-training documents only, then applied to all metadata-visible items (including cold items with no interactions). That is what makes cold-start retrieval possible.

### Step 5 — Fuse candidates with RRF

`src/recsys/ranking/pipeline.py` → `fuse_candidates()`

Candidate budgets: **Two-Tower 100 + ItemCF 100 + Popularity 20 (+ Content 100)**.

Each channel is a ranked list. We combine with **Reciprocal Rank Fusion**:

```
RRF(item) = Σ_channels  1 / (constant + rank_of_item_in_channel)     # constant = 60
```

Why RRF? It needs no score calibration across very different channels; only ranks matter. We then take the top **200** fused items and backfill from popularity if a user has fewer.

Important distinction the docs keep repeating:
- **Frozen three-channel baseline:** 21.00% Candidate Recall@200.
- **Matched content ablation:** 3-channel **20.65%** vs 4-channel **24.20%**.
- Never compare 21.00% to 24.20% — they use different budgets. This is a classic trap.

### Step 6 — Build ranking features

The ranker consumes a fixed, **model-declared** schema:

- **16-feature baseline:** per-channel scores/ranks, `source_count`, `rrf_score`, `best_source_rank`, user stats, item stats.
- **18-feature content-aware:** the above plus `content_score` and `content_rank`.

Feature construction lives in `FeaturePipeline` (`ranking/pipeline.py`) offline and mirrors it in `ServingPipeline._candidate_features()` online. Feature names are read from the LightGBM model itself — never assume 16 vs 18 from the count alone.

### Step 7 — Train the ranker

`src/recsys/ranking/pipeline.py` → `train_ranker()`

- Model: **LightGBM `LGBMRanker`** with `objective="lambdarank"`.
- Trains on `rank_train`, early-stops on `validation` using NDCG@10.
- Saves the model, feature schema, feature importance, per-user comparison, and metrics.
- Test is **not** touched here.

### Step 8 — Evaluate the frozen model once on test

`src/recsys/ranking/evaluate.py`

- Rebuilds test candidates and features with the same pipeline.
- Loads the frozen ranker and scores.
- Reports Candidate Recall@200, Recall/MRR/NDCG@K for **retrieval order vs LambdaRank**, plus a 95% bootstrap interval.

### Step 9 — Package and version artifacts

- `scripts/package_github_release.py` builds the runtime ZIP.
- `scripts/retrain.py` runs stages, snapshots artifacts into `artifacts/versions/<version>/`, and writes `manifest.json` with checksums, metrics, and threshold acceptance.
- `scripts/promote_model.py` gates promotion on metric thresholds **and** 20-user offline/online parity.
- `src/recsys/serving/versioning.py` resolves `artifacts/versions/current.json` at startup, falling back to the config file.

---

## 6. Online serving flow

`src/recsys/serving/pipeline.py` + `src/recsys/serving/api.py`

At startup, `ServingPipeline` loads everything **once**: interactions, item metadata, popularity, ItemCF, FAISS index, Two-Tower checkpoint, TF-IDF artifacts (if content enabled), and the ranker. Then per request:

```
GET /recommend/{user_id}?k=10
  -> history (retrieval_train + rank_train + validation)
  -> Two-Tower encode -> FAISS top-100
  -> ItemCF top-100 + Popularity top-20 (+ Content top-100)
  -> RRF fusion + backfill to 200
  -> build 16/18 features
  -> LambdaRank predict -> sort -> dedupe/remove seen -> top-k
  -> Redis cache  rec:{model_version}:{user_id}:{k}  (TTL 300s)
  -> response with request_id, model_version, fallback
```

Behaviors you must know:

- **Unknown user:** deterministic **popularity fallback** (flag `fallback=true`), not an error.
- **`k` is validated** to 1..50.
- **Redis is best-effort:** any Redis error becomes a cache miss; the service keeps working.
- **Feedback** (`POST /events`) writes to SQLite (`data/feedback/events.db`) with `simulated` events; export via `scripts/export_feedback.py`.
- **Metrics** at `/metrics` (JSON) and `/metrics?format=prometheus` for Prometheus → Grafana. Per-stage latency is tracked for history prep, Two-Tower, FAISS, ItemCF, Popularity, content, merge, feature build, ranker, assembly.

**Parity check:** `scripts/check_serving_parity.py` compares offline Top-10 with serving Top-10 for 20 fixed users. It currently reports 20/20. If you change features or fusion, rerun this before claiming anything.

---

## 7. Directory map — what lives where

```
recommend-and-rank-engine/
├─ src/recsys/                 # the actual library (installed as a package)
│  ├─ config.py                # YAML loader shared everywhere
│  ├─ logging.py               # logging setup
│  ├─ data/                    # download, clean, metadata audit, temporal split
│  ├─ retrieval/               # popularity, ItemCF, Two-Tower, FAISS, TF-IDF,
│  │                           #   datasets, candidate filtering, training loop
│  ├─ ranking/                 # candidate fusion (RRF), features, LambdaRank,
│  │                           #   final test evaluation
│  ├─ evaluation/              # recall/MRR/NDCG/coverage/bootstrap metrics,
│  │                           #   full-catalog evaluator, baseline comparison
│  ├─ serving/                 # FastAPI app, serving pipeline, Redis cache,
│  │                           #   SQLite feedback, metrics, artifact manifest, versioning
│  └─ utils/                   # IO helpers, deterministic seeding
│
├─ configs/                    # experiment + serving YAML (the knobs)
│  ├─ data*.yaml               # dataset, category, cleaning, paths
│  ├─ two_tower*.yaml          # neural retrieval variants
│  ├─ itemcf.yaml, popularity.yaml, faiss.yaml
│  ├─ ranker.yaml              # 16-feature baseline
│  ├─ ranker_content.yaml      # 18-feature content-aware
│  ├─ serving.yaml             # baseline serving
│  ├─ serving_content.yaml     # frozen content-serving version
│  ├─ replication/             # second-category experiment configs
│  └─ sequence/                # mean vs GRU history encoder configs
│
├─ scripts/                    # orchestration and one-off experiments/benchmarks
│  ├─ retrain.py               # run stages + snapshot + manifest
│  ├─ promote_model.py         # gated promotion
│  ├─ check_serving_parity.py  # offline vs online Top-K parity
│  ├─ build_serving_artifacts.py
│  ├─ profile_serving_pipeline.py, benchmark_api.py, load_test_api.py
│  ├─ benchmark_candidate_budget.py, benchmark_scaling.py
│  ├─ run_content_retrieval.py, run_global_cutoff_experiment.py,
│  │  run_logq_ablation.py     # controlled experiments
│  ├─ compare_replication_rankers.py, compare_sequence_encoders.py
│  ├─ export_feedback.py, package_github_release.py
│  └─ docker_smoke.sh, download_segmented.ps1
│
├─ tests/                      # unit/API/leakage tests on synthetic fixtures
├─ data/                       # raw / interim / processed tables (large, gitignored)
├─ artifacts/                  # indexes, mappings, feature schemas, version snapshots
├─ models/                     # Two-Tower checkpoints and LightGBM models (gitignored)
├─ results/                    # compact machine-readable experiment evidence (JSON/CSV)
├─ reports/                    # research write-ups, failure analysis, audits
├─ monitoring/                 # Prometheus scrape config + Grafana dashboard/provisioning
├─ deploy/                     # single-VM bootstrap and cloud VM guide
├─ runs/                       # timestamped training/feedback outputs
├─ docker-compose.yml          # API + Redis + Prometheus + Grafana (baseline)
├─ docker-compose.content.yml  # content-serving stack (port 8001)
├─ Dockerfile
├─ Makefile                    # common commands (install/lint/test/train/serve)
├─ pyproject.toml              # dependencies, Ruff, pytest config
└─ README.md, README_SERVING.md, artifacts/README.md, models/README.md
```

Quick "where do I edit X?" cheatsheet:

| I want to change... | Go to |
| --- | --- |
| Cleaning rules / 5-core / rating threshold | `configs/data.yaml` + `data/clean.py` |
| Train/val/test logic | `data/split.py` |
| Retrieval candidate counts / RRF constant | `configs/ranker*.yaml` |
| Two-Tower architecture or loss | `retrieval/two_tower.py` |
| Ranker hyperparameters | `configs/ranker*.yaml` |
| Feature definitions | `ranking/pipeline.py` and `serving/pipeline.py` (keep in sync!) |
| API endpoint / cache / metrics | `serving/api.py`, `serving/cache.py` |
| Deploy topology | `docker-compose*.yml`, `deploy/` |

---

## 8. Results you should know before your first standup

| Result | Value |
| --- | --- |
| Four-channel Candidate Recall@200 (content) | **24.20%** |
| Matched three-channel baseline | **20.65%** |
| Frozen baseline Candidate Recall@200 | 21.00% (different config) |
| Strict-cold Recall@100 | Content **14.29%** vs Two-Tower **0%** (721 users) |
| Validation NDCG@10 | LambdaRank **3.85%** vs RRF order **3.19%** |
| Offline/serving Top-10 parity | **20/20** users |
| Second category (Musical Instruments) | 17.29% → **19.68%** Recall@200 |
| Serving scaling (1 vs 4 processes, conc. 20) | 19.04 → **35.11 QPS** |

The headline is not "neural wins". It is: **neural retrieval lost to ItemCF, so we kept complementary channels; content retrieval added cold-start coverage and a measurable recall gain at the same 200-candidate budget.**

---

## 9. How to run and verify (first day checklist)

```bash
# setup
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3"
python -m pip install -e ".[dev]"

# checks that need no dataset (use synthetic fixtures)
python -m ruff check .
python -m pytest -q

# the data/training chain (needs downloaded data)
python -m recsys.data.download --config configs/data.yaml
python -m recsys.data.clean    --config configs/data.yaml
python -m recsys.data.split    --config configs/data.yaml

# serve the frozen demo (after restoring the release bundle)
docker compose -p recsys-content -f docker-compose.content.yml up -d --build
curl http://127.0.0.1:8001/health
curl "http://127.0.0.1:8001/recommend/A0266076X6KPZ6CCHGVS?k=10"
```

Large data and models are **not committed**. The runtime bundle is attached to the `recsys_phase6_content_v1` GitHub release; `artifacts/README.md` explains checksum verification and extraction. Unit/API tests do **not** need the bundle.

---

## 10. Traps, limitations, and how to not get burned

- **Never leak the future.** Target rows for a split must not appear in that user's earlier history. `split.py` enforces this; do not disable it.
- **Feature parity is by name, not count.** Offline and serving must build the same columns in the same order. The model stores the schema; read it, don't guess.
- **Don't mix evaluation protocols.** 21.00% (frozen baseline) ≠ 20.65% (matched ablation). Content vocabulary is fit on retrieval-train only.
- **No online claims.** Reviews are not exposure or clicks. No CTR/CVR/GMV/A-B conclusions are valid from this data.
- **This is CPU-bound.** Local one-process throughput is ~11–15 QPS and P95 degrades hard under concurrency. The docs report this as a limitation, not an SLA.
- **SQLite + anonymous Grafana are demo-grade.** Do not treat them as multi-tenant production infrastructure.
- **Content is TF-IDF + score-level RRF**, not a jointly trained hybrid tower. Say so when describing it.

---

## 11. Suggested first-week reading order

1. `README.md` — the one-page story.
2. `reports/research_notes_en.md` — the evidence map and why decisions were made.
3. `src/recsys/data/split.py` — understand the split before anything else.
4. `src/recsys/ranking/pipeline.py` — fusion, features, and the ranker.
5. `src/recsys/serving/pipeline.py` — how the same logic runs online.
6. `src/recsys/serving/api.py` — cache, metrics, fallback, feedback.
7. `README_SERVING.md` — API contract and operations.
8. `reports/extension_study_en.md` — the second category, GRU, and scaling studies.

## 12. Mini glossary

- **Candidate generation / retrieval:** fast narrowing to a small pool.
- **LambdaRank:** LightGBM ranking objective optimizing NDCG-like ordering.
- **RRF:** Reciprocal Rank Fusion; combines ranked lists by rank only.
- **logQ correction:** corrects bias from popularity-based negative sampling in in-batch softmax.
- **Strict-cold item/user:** item absent from retrieval-training interactions (or a user with no history).
- **Parity:** offline and serving paths produce identical Top-K.
- **Candidate Recall@200:** fraction of users whose single relevant target appears in the 200 candidates.

---

If you are unsure where to start, run the tests first, then trace one user from `history -> channels -> RRF -> features -> ranker -> top-k` in `ServingPipeline`. Once that clicks, the rest of the repository is just configuration and evidence around that one path.
