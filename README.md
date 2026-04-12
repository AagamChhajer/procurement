---
title: Procurement Decision RL Environment
emoji: 📦
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
app_port: 7860
base_path: /web
tags:
  - openenv
---

# Procurement Decision RL Environment

This OpenEnv environment simulates supplier procurement for electronics manufacturing.
An agent must source raw materials while balancing cost, quality, credibility,
delivery timing, and payment flexibility.

## Why This Environment

Real procurement teams continuously trade off:
- unit economics vs quality compliance,
- faster delivery vs supplier reliability,
- short-term liquidity vs payment term flexibility.

This environment turns those trade-offs into deterministic RL tasks with shaped rewards
and programmatic scores in the range [0.0, 1.0].

## OpenEnv Interface

The environment implements:
- `reset()` -> returns initial observation
- `step(action)` -> returns observation with reward and done
- `state` -> returns current episode metadata (`episode_id`, `step_count`)

Server endpoints are exposed via `server/app.py` using OpenEnv `create_app`.

## Observation Space

`ProcurementObservation` includes:
- `task`: current task id, difficulty, objective
- `requirement`: material, quantities, budget remaining, deadline remaining, quality threshold, urgency
- `supplier_options[]`: supplier offers (`price_per_unit`, `quality_score`, `credibility_score`, `delivery_time_days`, `payment_terms`)
- `past_selections[]`: executed order legs
- `score_components`: deterministic score breakdown including `total_score`
- `invalid_action_count`

## Action Space

`ProcurementAction.action_type` supports:
- `select_supplier`: single-supplier order with `supplier_id`, `quantity`, `payment_method`
- `split_order`: multi-supplier allocation with `supplier_splits[]`, `payment_method`
- `delay_order`: postpone by `delay_days`
- `negotiate_price`: request discount with `supplier_id`, `negotiate_delta`

Negotiation behavior:
- the environment supports `negotiate_price` after supplier selection context is established,
- acceptance difficulty scales with task difficulty and dynamic mode,
- hard task grading includes a negotiation component.

## Tasks and Graders

The environment rotates tasks on each `reset()` in this order:
1. `task_easy` (easy): choose cheapest valid supplier
2. `task_medium` (medium): balance price and delivery under strict deadline
3. `task_hard` (hard): optimize split orders with delivery, reliability, and payment constraints

Each task score is deterministic and clamped to [0.0, 1.0].

### Weighting
- Easy: `0.70*cost + 0.20*quality + 0.10*credibility`
- Medium: `0.40*cost + 0.40*delivery + 0.20*credibility`
- Hard: `0.27*cost + 0.22*delivery + 0.18*credibility + 0.13*quality + 0.10*payment + 0.10*negotiation (+ split bonus)`

### Penalties
- invalid actions
- quality below threshold
- missed deadline
- budget exhaustion

## Episode Termination

Episode ends on any condition:
- procurement complete
- budget exhausted
- deadline exceeded by tolerance
- repeated invalid actions
- max steps reached

## Baseline Inference

`inference.py` evaluates all 3 tasks and emits strict structured logs:
- `[START]`
- `[STEP]`
- `[END]`

Environment variables:
- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN` (or `API_KEY`)
- `LOCAL_IMAGE_NAME` (optional, if using Docker image startup)
- `ENV_BASE_URL` (optional, default `http://localhost:7860`)
- `PROCUREMENT_SEED` (optional, default `42`)
- `PROCUREMENT_DIFFICULTY_MODE` (`static` or `dynamic`)
- `LLM_JUDGE_WEIGHT` (optional, default `0.0`, max recommended `0.3`)

LLM-as-judge note:
- deterministic grader remains the primary score,
- optional LLM judge can be blended in inference only when `LLM_JUDGE_WEIGHT > 0`,
- keep `LLM_JUDGE_WEIGHT=0.0` for strict reproducibility.

Run baseline:

```bash
python inference.py
```

## Local Development

Install deps:

```bash
uv sync
```

Run server:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 7860 --reload
```

Run validation:

```bash
openenv validate
```

## Docker

Build and run:

```bash
docker build -t procurement-env:latest .
docker run --rm -p 7860:7860 procurement-env:latest
```

## Hugging Face Space

From this folder:

```bash
openenv push
```

After deployment:
- web UI: `/web`
- docs: `/docs`
- health: `/health`
- reset endpoint: `/reset`

## Quick Demo Flow (Playground)

Quick demo flow someone can run:
1. Click Reset.
2. In Raw JSON, note:
   - `task.task_id`
   - `supplier_options`
   - `requirement.remaining_quantity`
3. For easy task:
   - Action Type: `select_supplier`
   - `supplier_id`: `Supplier_C`
   - `quantity`: `500`
   - `payment_method`: `net30`
4. Click Step.
5. Observe `reward`, `total_score`, and `done`.
6. Click Reset again for next task.

Example values for each action:

- `select_supplier`
  - `supplier_id`: `Supplier_D`
  - `quantity`: `200`
  - `payment_method`: `net30`

- `split_order`
  - `supplier_splits`:
    `[ {"supplier_id":"Supplier_D","quantity":300}, {"supplier_id":"Supplier_A","quantity":200} ]`
  - `payment_method`: `upfront`

- `delay_order`
  - `delay_days`: `1`

- `negotiate_price`
  - `supplier_id`: `Supplier_D`
  - `negotiate_delta`: `0.04`
