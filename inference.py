"""Baseline inference for the procurement OpenEnv environment.

This script evaluates all three tasks (easy -> medium -> hard) and prints
strict structured logs that match hackathon requirements.
"""

import asyncio
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from openai import OpenAI

from client import ProcurementEnv
from models import ProcurementAction, ProcurementObservation, SupplierSplit


def _load_local_env() -> None:
    """Load key=value pairs from local .env file if process env is not set."""
    env_file = Path(__file__).with_name(".env")
    if not env_file.exists():
        return

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_local_env()

LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") or os.getenv("IMAGE_NAME")
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
BENCHMARK = "procurement"
MAX_STEPS = 12
ENV_BASE_URL = os.getenv("ENV_BASE_URL")
USE_DOCKER_IMAGE = os.getenv("USE_DOCKER_IMAGE", "0").strip().lower() in {"1", "true", "yes", "on"}


def _safe_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


LLM_JUDGE_WEIGHT = max(0.0, min(_safe_float(os.getenv("LLM_JUDGE_WEIGHT", "0.0"), 0.0), 0.3))


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    done_str = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_str} error={err}", flush=True)


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def _supplier_rank(obs: ProcurementObservation) -> List[Dict]:
    threshold = obs.requirement.quality_threshold
    valid = [
        {
            "id": s.supplier_id,
            "price": s.price_per_unit,
            "quality": s.quality_score,
            "cred": s.credibility_score,
            "delivery": s.delivery_time_days,
            "payments": list(s.payment_terms),
        }
        for s in obs.supplier_options
        if s.quality_score >= threshold
    ]
    return valid


def _pick_payment(payments: Sequence[str]) -> str:
    if not payments:
        return "net30"
    for preferred in ("net30", "credit", "net15", "upfront"):
        if preferred in payments:
            return preferred
    return payments[0]


def _pick_common_payment(payments_a: Sequence[str], payments_b: Sequence[str]) -> str:
    common = [p for p in ("net30", "credit", "net15", "upfront") if p in payments_a and p in payments_b]
    if common:
        return common[0]
    return _pick_payment(payments_a)


def _choose_action_heuristic(obs: ProcurementObservation, allow_hard_negotiation: bool = True) -> ProcurementAction:
    remaining = obs.requirement.remaining_quantity
    ranked = _supplier_rank(obs)

    if not ranked:
        # Attempt to wait if no valid supplier passes threshold.
        return ProcurementAction(action_type="delay_order", delay_days=1)

    task_id = obs.task.task_id

    if task_id == "task_easy":
        ranked.sort(key=lambda x: (x["price"], -x["cred"]))
        chosen = ranked[0]
        qty = min(remaining, max(1, int(remaining)))
        return ProcurementAction(
            action_type="select_supplier",
            supplier_id=chosen["id"],
            quantity=qty,
            payment_method=_pick_payment(chosen["payments"]),
        )

    if task_id == "task_medium":
        ranked.sort(key=lambda x: (0.55 * x["price"] + 0.45 * x["delivery"], -x["cred"]))
        chosen = ranked[0]
        qty = min(remaining, max(100, remaining // 2))
        return ProcurementAction(
            action_type="select_supplier",
            supplier_id=chosen["id"],
            quantity=qty,
            payment_method=_pick_payment(chosen["payments"]),
        )

    # Hard task: split across two suppliers to improve reliability and timing.
    ranked.sort(key=lambda x: (0.45 * x["price"] + 0.35 * x["delivery"] - 0.20 * x["cred"]))

    # For harder episodes, attempt negotiation at most once before placing split orders.
    if allow_hard_negotiation and not obs.past_selections:
        target = ranked[0]
        return ProcurementAction(action_type="negotiate_price", supplier_id=target["id"], negotiate_delta=0.04)

    top = ranked[:2] if len(ranked) >= 2 else [ranked[0], ranked[0]]
    q1 = max(1, int(remaining * 0.6))
    q2 = max(1, remaining - q1)
    return ProcurementAction(
        action_type="split_order",
        supplier_splits=[
            SupplierSplit(supplier_id=top[0]["id"], quantity=q1),
            SupplierSplit(supplier_id=top[1]["id"], quantity=q2),
        ],
        payment_method=_pick_common_payment(top[0]["payments"], top[1]["payments"]),
    )


def _llm_tiebreak(client: Optional[OpenAI], obs: ProcurementObservation, candidates: List[Dict]) -> Optional[str]:
    if client is None or not HF_TOKEN or not candidates:
        return None

    summary = ", ".join(
        f"{c['id']} price={c['price']} quality={c['quality']} cred={c['cred']} delivery={c['delivery']}"
        for c in candidates[:3]
    )
    prompt = (
        "Choose exactly one supplier id from this list for procurement optimization. "
        "Return only the supplier id with no punctuation. "
        f"Task={obs.task.task_id}; Remaining={obs.requirement.remaining_quantity}; Suppliers={summary}"
    )

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a procurement assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=16,
            stream=False,
        )
        text = (response.choices[0].message.content or "").strip()
        ids = {c["id"] for c in candidates}
        return text if text in ids else None
    except Exception:
        return None


def _score_episode(last_obs: ProcurementObservation, done: bool) -> Tuple[float, bool]:
    score = float(last_obs.score_components.get("total_score", 0.0))
    score = max(0.0, min(1.0, score))
    success = done and score >= 0.50
    return score, success


def _llm_judge_episode(
    client: Optional[OpenAI], task_id: str, trajectory: List[str], deterministic_score: float
) -> Optional[float]:
    if client is None or not HF_TOKEN or LLM_JUDGE_WEIGHT <= 0.0:
        return None

    prompt = (
        "Rate procurement trajectory quality from 0.0 to 1.0 based on practicality, negotiation quality, and risk control. "
        "Return only a numeric value with at most 3 decimals. "
        f"Task: {task_id}. Deterministic score: {deterministic_score:.3f}. "
        f"Trajectory: {' | '.join(trajectory[-8:])}"
    )
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a strict procurement evaluator."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=16,
            stream=False,
        )
        text = (response.choices[0].message.content or "").strip()
        judge_score = float(text)
        return max(0.0, min(1.0, judge_score))
    except Exception:
        return None


async def run_task(client: Optional[OpenAI], env: ProcurementEnv, expected_task: str) -> float:
    try:
        result = await env.reset()
        obs = result.observation
    except Exception as exc:
        log_start(task=expected_task, env=BENCHMARK, model=MODEL_NAME)
        log_step(step=0, action="{}", reward=0.0, done=True, error=f"reset_failed:{type(exc).__name__}")
        log_end(success=False, steps=0, score=0.0, rewards=[])
        return 0.0

    if obs.task.task_id != expected_task:
        # Keep reset deterministic and continue until we hit the expected task.
        for _ in range(3):
            try:
                result = await env.reset()
                obs = result.observation
                if obs.task.task_id == expected_task:
                    break
            except Exception:
                # Fall back to current observation if reset retries fail.
                break

    rewards: List[float] = []
    trajectory: List[str] = []
    steps_taken = 0
    done = False
    hard_negotiation_used = False

    log_start(task=obs.task.task_id, env=BENCHMARK, model=MODEL_NAME)

    for step in range(1, MAX_STEPS + 1):
        if done:
            break

        allow_negotiation = not hard_negotiation_used
        heuristic_action = _choose_action_heuristic(obs, allow_hard_negotiation=allow_negotiation)
        ranked = _supplier_rank(obs)
        tiebreak = _llm_tiebreak(client, obs, ranked)

        action = heuristic_action
        if (
            tiebreak
            and heuristic_action.action_type == "select_supplier"
            and heuristic_action.quantity is not None
        ):
            payments = next((s["payments"] for s in ranked if s["id"] == tiebreak), ["net30"])
            action = ProcurementAction(
                action_type="select_supplier",
                supplier_id=tiebreak,
                quantity=heuristic_action.quantity,
                payment_method=_pick_payment(payments),
            )

        try:
            result = await env.step(action)
            obs = result.observation
            reward = float(result.reward or 0.0)
            done = bool(result.done)
            error = None
        except Exception as exc:
            reward = 0.0
            done = True
            error = f"step_failed:{type(exc).__name__}"

        rewards.append(reward)
        steps_taken = step

        action_str = action.model_dump_json(exclude_none=True)
        log_step(step=step, action=action_str, reward=reward, done=done, error=error)
        trajectory.append(f"step={step}; action={action_str}; reward={reward:.2f}; done={str(done).lower()}")

        if action.action_type == "negotiate_price" and obs.task.task_id == "task_hard":
            hard_negotiation_used = True

        if done:
            break

    score, success = _score_episode(obs, done)
    judge_score = _llm_judge_episode(client, obs.task.task_id, trajectory, score)
    if judge_score is not None:
        score = ((1.0 - LLM_JUDGE_WEIGHT) * score) + (LLM_JUDGE_WEIGHT * judge_score)
        score = max(0.0, min(1.0, score))
        success = done and score >= 0.50

    log_end(success=success, steps=steps_taken, score=score, rewards=rewards)
    return score


async def main() -> None:
    client: Optional[OpenAI] = None
    env: Optional[ProcurementEnv] = None

    try:
        client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "")
    except Exception:
        client = None

    try:
        # Default to local env server; only use Docker startup when explicitly enabled.
        if USE_DOCKER_IMAGE and LOCAL_IMAGE_NAME:
            env_candidate = ProcurementEnv.from_docker_image(LOCAL_IMAGE_NAME)
            env = await env_candidate if asyncio.iscoroutine(env_candidate) else env_candidate
        else:
            env = ProcurementEnv(base_url=ENV_BASE_URL or "http://127.0.0.1:7860")
    except Exception as exc:
        print(f"[END] success=false steps=0 score=0.000 rewards= error=init_failed:{type(exc).__name__}", flush=True)
        return

    try:
        scores: Dict[str, float] = {}
        for task_id in ("task_easy", "task_medium", "task_hard"):
            scores[task_id] = await run_task(client=client, env=env, expected_task=task_id)

        avg = sum(scores.values()) / 3.0
        print(
            f"[END] success={str(avg >= 0.60).lower()} steps=3 score={avg:.3f} "
            f"rewards={scores['task_easy']:.2f},{scores['task_medium']:.2f},{scores['task_hard']:.2f}",
            flush=True,
        )
    except Exception as exc:
        print(f"[END] success=false steps=0 score=0.000 rewards= error=runtime_failed:{type(exc).__name__}", flush=True)
    finally:
        if env is not None:
            try:
                close_result = env.close()
                if asyncio.iscoroutine(close_result):
                    await close_result
            except Exception:
                pass


if __name__ == "__main__":
    asyncio.run(main())
