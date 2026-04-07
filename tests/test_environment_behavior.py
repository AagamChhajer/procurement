import os

try:
    from procurement.models import ProcurementAction
    from procurement.server.procurement_environment import ProcurementEnvironment
except ImportError:
    from models import ProcurementAction
    from server.procurement_environment import ProcurementEnvironment


def _reset_to_task(env: ProcurementEnvironment, task_id: str):
    for _ in range(4):
        obs = env.reset()
        if obs.task.task_id == task_id:
            return obs
    return obs


def test_step_reward_bounded_easy_task():
    env = ProcurementEnvironment()
    _reset_to_task(env, "task_easy")

    obs = env.step(
        ProcurementAction(
            action_type="select_supplier",
            supplier_id="Supplier_C",
            quantity=500,
            payment_method="net30",
        )
    )

    assert 0.0 <= float(obs.reward or 0.0) <= 1.0
    assert obs.done is True


def test_negotiation_requires_context_or_supplier():
    env = ProcurementEnvironment()
    _reset_to_task(env, "task_hard")

    obs = env.step(ProcurementAction(action_type="negotiate_price", negotiate_delta=0.03))

    assert obs.invalid_action_count >= 1
    assert 0.0 <= float(obs.reward or 0.0) <= 1.0


def test_seeded_determinism_for_negotiation_flow(monkeypatch):
    monkeypatch.setenv("PROCUREMENT_SEED", "123")
    monkeypatch.setenv("PROCUREMENT_DIFFICULTY_MODE", "dynamic")

    env_a = ProcurementEnvironment()
    env_b = ProcurementEnvironment()

    _reset_to_task(env_a, "task_hard")
    _reset_to_task(env_b, "task_hard")

    action = ProcurementAction(action_type="negotiate_price", supplier_id="Supplier_C", negotiate_delta=0.03)
    out_a = env_a.step(action)
    out_b = env_b.step(action)

    assert out_a.score_components.get("negotiation_score") == out_b.score_components.get("negotiation_score")
    assert out_a.metadata.get("negotiation_successes") == out_b.metadata.get("negotiation_successes")
