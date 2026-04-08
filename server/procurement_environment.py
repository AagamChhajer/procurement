# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Procurement decision environment implementation."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional
from uuid import uuid4

from sqlalchemy import text
from db import SessionLocal
from models import SupplierOption


from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import (
        OrderRecord,
        ProcurementAction,
        ProcurementObservation,
        ProcurementStateSnapshot,
        SupplierOption,
        TaskSpec,
    )
except ImportError:
    from models import (
        OrderRecord,
        ProcurementAction,
        ProcurementObservation,
        ProcurementStateSnapshot,
        SupplierOption,
        TaskSpec,
    )


@dataclass
class TaskConfig:
    task_id: str
    difficulty: str
    objective: str
    material_type: str
    required_quantity: int
    budget: float
    deadline_days: int
    quality_threshold: float
    urgency: str
    reward_weights: Dict[str, float]
    max_steps: int
    negotiation_difficulty: float


BASE_SUPPLIERS: List[SupplierOption] = [
    SupplierOption(
        supplier_id="Supplier_A",
        price_per_unit=52.0,
        quality_score=0.86,
        credibility_score=0.90,
        delivery_time_days=5,
        payment_terms=["upfront", "net15"],
    ),
    SupplierOption(
        supplier_id="Supplier_B",
        price_per_unit=47.0,
        quality_score=0.79,
        credibility_score=0.84,
        delivery_time_days=7,
        payment_terms=["upfront", "net30"],
    ),
    SupplierOption(
        supplier_id="Supplier_C",
        price_per_unit=55.0,
        quality_score=0.91,
        credibility_score=0.95,
        delivery_time_days=4,
        payment_terms=["net15", "net30", "credit"],
    ),
    SupplierOption(
        supplier_id="Supplier_D",
        price_per_unit=49.0,
        quality_score=0.83,
        credibility_score=0.88,
        delivery_time_days=6,
        payment_terms=["upfront", "net30"],
    ),
    SupplierOption(
        supplier_id="Supplier_E",
        price_per_unit=58.0,
        quality_score=0.93,
        credibility_score=0.97,
        delivery_time_days=3,
        payment_terms=["net30", "credit"],
    ),
]

PAYMENT_SCORES: Dict[str, float] = {
    "upfront": 0.60,
    "net15": 0.78,
    "net30": 1.00,
    "credit": 0.92,
}


class ProcurementEnvironment(Environment):
    """A deterministic procurement environment with easy/medium/hard tasks."""

    # Enable concurrent WebSocket sessions.
    # Set to True if your environment isolates state between instances.
    # When True, multiple WebSocket clients can connect simultaneously, each
    # getting their own environment instance (when using factory mode in app.py).
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def _load_suppliers_from_db(self):

        db = SessionLocal()

        rows = db.execute(text("SELECT * FROM suppliers")).fetchall()

        suppliers = []
        for r in rows:
            suppliers.append(
                SupplierOption(
                    supplier_id=r.supplier_id,
                    price_per_unit=r.price,
                    quality_score=r.quality,
                    credibility_score=r.credibility,
                    delivery_time_days=r.delivery,
                    payment_terms=["net30"],  # adjust later if needed
                )
            )

        db.close()
        return suppliers

    def _load_tasks_from_db(self):
        db = SessionLocal()
        rows = db.execute(text("SELECT * FROM tasks")).fetchall()

        tasks = []
        for r in rows:
            tasks.append(
                {
                    "task_id": r.task_id,
                    "difficulty": r.difficulty,
                    "objective": r.objective,
                    "material_type": r.material_type,
                    "required_quantity": r.required_quantity,
                    "budget": r.budget,
                    "deadline_days": r.deadline_days,
                    "quality_threshold": r.quality_threshold,
                    "urgency": r.urgency,
                    "max_steps": r.max_steps,
                    "negotiation_difficulty": r.negotiation_difficulty,
                }
            )

        db.close()
        return tasks

    def _get_random_task(self):
        tasks = self._load_tasks_from_db()
        t = random.choice(tasks)

        return TaskConfig(
            task_id=t["task_id"],
            difficulty=t["difficulty"],
            objective=t["objective"],
            material_type=t["material_type"],
            required_quantity=t["required_quantity"],
            budget=t["budget"],
            deadline_days=t["deadline_days"],
            quality_threshold=t["quality_threshold"],
            urgency=t["urgency"],
            reward_weights=self._get_reward_weights(t["task_id"]),
            max_steps=t["max_steps"],
            negotiation_difficulty=t["negotiation_difficulty"],
        )

    def _get_reward_weights(self, task_id):
        if task_id == "task_easy":
            return {
                "cost": 0.70,
                "quality": 0.20,
                "credibility": 0.10,
                "delivery": 0.0,
                "payment": 0.0,
            }
        elif task_id == "task_medium":
            return {
                "cost": 0.40,
                "quality": 0.00,
                "credibility": 0.20,
                "delivery": 0.40,
                "payment": 0.0,
            }
        else:
            return {
                "cost": 0.27,
                "quality": 0.13,
                "credibility": 0.18,
                "delivery": 0.22,
                "payment": 0.10,
                "negotiation": 0.10,
            }

    def __init__(self):
        """Initialize environment-level state shared across episodes."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0
        self._task_index = -1

        self._task_config = self._get_random_task()
        self._suppliers: List[SupplierOption] = []
        self._orders: List[OrderRecord] = []
        self._remaining_quantity = 0
        self._budget_remaining = 0.0
        self._elapsed_days = 0
        self._invalid_actions = 0
        self._episode_done = False
        self._best_unit_price = 0.0
        self._last_total_score = 0.0
        self._delayed_days = 0
        self._difficulty_mode = (
            os.getenv("PROCUREMENT_DIFFICULTY_MODE", "static").strip().lower()
        )
        self._dynamic_level = 0.0
        self._required_quantity_target = self._task_config.required_quantity
        self._deadline_target_days = self._task_config.deadline_days
        self._quality_threshold_target = self._task_config.quality_threshold
        self._budget_target = self._task_config.budget
        self._base_seed = int(os.getenv("PROCUREMENT_SEED", "42"))
        self._rng = random.Random(self._base_seed)
        self._last_selected_supplier_id: Optional[str] = None
        self._negotiation_attempts: Dict[str, int] = {}
        self._negotiation_successes = 0
        self._baseline_supplier_prices: Dict[str, float] = {}

    def reset(self) -> ProcurementObservation:
        """Reset environment state and rotate to next task."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1
        self._task_config = self._get_random_task()
        self._dynamic_level = self._compute_dynamic_level()
        self._suppliers = self._load_suppliers_from_db()
        self._apply_dynamic_difficulty()
        self._baseline_supplier_prices = {
            supplier.supplier_id: supplier.price_per_unit
            for supplier in self._suppliers
        }
        self._orders = []
        self._remaining_quantity = self._required_quantity_target
        self._budget_remaining = self._budget_target
        self._elapsed_days = 0
        self._invalid_actions = 0
        self._episode_done = False
        self._delayed_days = 0
        self._last_selected_supplier_id = None
        self._negotiation_attempts = {}
        self._negotiation_successes = 0
        self._rng = random.Random(
            self._base_seed + (self._reset_count * 100) + self._task_index
        )

        valid_suppliers = [
            s
            for s in self._suppliers
            if s.quality_score >= self._quality_threshold_target
        ]
        self._best_unit_price = min(s.price_per_unit for s in valid_suppliers)
        self._last_total_score = 0.0

        components = self._score_components()
        self._last_total_score = components["total_score"]

        return self._build_observation(components=components, reward=0.0, done=False)

    def step(self, action: ProcurementAction) -> ProcurementObservation:  # type: ignore[override]
        """Execute one procurement decision and return updated observation."""
        if self._episode_done:
            return self._build_observation(
                components=self._score_components(),
                reward=0.0,
                done=True,
                metadata={"reason": "episode_already_done"},
            )

        self._state.step_count += 1
        previous_remaining = self._remaining_quantity
        previous_score = self._last_total_score
        action_penalty = 0.0
        metadata: Dict[str, object] = {}

        if action.action_type == "select_supplier":
            action_penalty += self._handle_single_supplier_order(action)
        elif action.action_type == "split_order":
            action_penalty += self._handle_split_order(action)
        elif action.action_type == "delay_order":
            action_penalty += self._handle_delay(action)
        elif action.action_type == "negotiate_price":
            action_penalty += self._handle_negotiation(action)
        else:
            action_penalty += self._invalidate_action(
                "unsupported_action_type", metadata
            )

        done_reason = self._apply_termination_rules()
        components = self._score_components()

        total_score = components["total_score"]
        progress_delta = max(0, previous_remaining - self._remaining_quantity)
        progress_reward = 0.18 * (
            progress_delta / max(1, self._required_quantity_target)
        )
        score_delta = total_score - previous_score
        raw_reward = score_delta + progress_reward - action_penalty
        reward = min(max(raw_reward, 0.0), 1.0)
        self._last_total_score = total_score

        components["step_progress_reward"] = round(progress_reward, 4)
        components["step_score_delta"] = round(score_delta, 4)

        if done_reason:
            metadata["done_reason"] = done_reason
            self._episode_done = True
            if done_reason != "procurement_completed":
                raw_reward -= 0.20
                reward = min(max(raw_reward, 0.0), 1.0)

        metadata.update(
            {
                "remaining_quantity": self._remaining_quantity,
                "budget_remaining": round(self._budget_remaining, 2),
                "elapsed_days": self._elapsed_days,
                "dynamic_level": round(self._dynamic_level, 4),
                "difficulty_mode": self._difficulty_mode,
                "raw_reward": round(raw_reward, 4),
                "seed": self._base_seed,
                "negotiation_attempts": dict(self._negotiation_attempts),
                "negotiation_successes": self._negotiation_successes,
            }
        )

        return self._build_observation(
            components=components,
            reward=reward,
            done=self._episode_done,
            metadata=metadata,
        )

    def _handle_single_supplier_order(self, action: ProcurementAction) -> float:
        if (
            not action.supplier_id
            or action.quantity is None
            or not action.payment_method
        ):
            return self._invalidate_action("missing_supplier_or_quantity_or_payment")

        return self._place_order(
            supplier_id=action.supplier_id,
            quantity=action.quantity,
            payment_method=action.payment_method,
        )

    def _handle_split_order(self, action: ProcurementAction) -> float:
        if not action.supplier_splits:
            return self._invalidate_action("missing_supplier_splits")
        if not action.payment_method:
            return self._invalidate_action("missing_payment_method")

        total_requested = sum(split.quantity for split in action.supplier_splits)
        if total_requested <= 0:
            return self._invalidate_action("non_positive_split_quantity")

        penalty = 0.0
        for split in action.supplier_splits:
            penalty += self._place_order(
                split.supplier_id, split.quantity, action.payment_method
            )
        return penalty

    def _handle_delay(self, action: ProcurementAction) -> float:
        if action.delay_days is None:
            return self._invalidate_action("missing_delay_days")
        self._elapsed_days += action.delay_days
        self._delayed_days += action.delay_days
        return 0.03 * action.delay_days

    def _handle_negotiation(self, action: ProcurementAction) -> float:
        target_supplier_id = action.supplier_id or self._last_selected_supplier_id
        if not target_supplier_id or action.negotiate_delta is None:
            return self._invalidate_action("missing_negotiation_input")

        supplier = self._find_supplier(target_supplier_id)
        if not supplier:
            return self._invalidate_action("supplier_not_found")

        attempts = self._negotiation_attempts.get(target_supplier_id, 0) + 1
        self._negotiation_attempts[target_supplier_id] = attempts

        requested_discount = action.negotiate_delta
        max_discount = max(
            0.03,
            0.14
            - (self._task_config.negotiation_difficulty * 0.07)
            - (self._dynamic_level * 0.02),
        )
        if requested_discount > max_discount:
            return self._invalidate_action("discount_too_large")

        acceptance_score = (
            supplier.credibility_score
            - self._task_config.negotiation_difficulty
            - (0.08 * (attempts - 1))
            - (requested_discount * 2.2)
            + (self._rng.random() * 0.05)
        )
        if acceptance_score < 0.15:
            supplier.credibility_score = max(
                0.0, round(supplier.credibility_score - 0.01, 4)
            )
            return 0.05

        previous_price = supplier.price_per_unit
        supplier.price_per_unit = round(
            supplier.price_per_unit * (1.0 - requested_discount), 2
        )
        supplier.credibility_score = max(
            0.0, round(supplier.credibility_score - requested_discount * 0.08, 4)
        )
        self._negotiation_successes += 1
        return 0.0

    def _place_order(
        self, supplier_id: str, quantity: int, payment_method: str
    ) -> float:
        if quantity <= 0:
            return self._invalidate_action("quantity_must_be_positive")

        supplier = self._find_supplier(supplier_id)
        if not supplier:
            return self._invalidate_action("supplier_not_found")
        if payment_method not in supplier.payment_terms:
            return self._invalidate_action("invalid_payment_method")

        allowed_quantity = min(quantity, self._remaining_quantity)
        if allowed_quantity <= 0:
            return self._invalidate_action("nothing_left_to_procure")

        order_cost = allowed_quantity * supplier.price_per_unit
        if order_cost > self._budget_remaining:
            return self._invalidate_action("insufficient_budget")

        self._budget_remaining -= order_cost
        self._remaining_quantity -= allowed_quantity
        self._elapsed_days = max(self._elapsed_days, supplier.delivery_time_days)

        self._orders.append(
            OrderRecord(
                supplier_id=supplier.supplier_id,
                quantity=allowed_quantity,
                unit_price=supplier.price_per_unit,
                payment_method=payment_method,
                expected_delivery_days=supplier.delivery_time_days,
                quality_score=supplier.quality_score,
                credibility_score=supplier.credibility_score,
            )
        )
        self._last_selected_supplier_id = supplier_id
        return 0.0

    def _score_components(self) -> Dict[str, float]:
        required = self._task_config.required_quantity
        required = self._required_quantity_target
        procured = required - self._remaining_quantity
        progress_ratio = procured / required if required else 0.0

        total_cost = sum(order.unit_price * order.quantity for order in self._orders)
        weighted_quality = self._weighted_average(
            [order.quality_score for order in self._orders]
        )
        weighted_cred = self._weighted_average(
            [order.credibility_score for order in self._orders]
        )
        weighted_payment = self._weighted_average(
            [PAYMENT_SCORES[order.payment_method] for order in self._orders]
        )

        cost_score = 0.0
        if total_cost > 0 and procured > 0:
            reference_cost = self._best_unit_price * procured
            cost_score = min(max(reference_cost / total_cost, 0.0), 1.0)

        quality_gap = weighted_quality - self._quality_threshold_target
        quality_score = min(max((quality_gap + 0.15) / 0.35, 0.0), 1.0)

        deadline = self._deadline_target_days
        if self._elapsed_days <= deadline:
            delivery_score = (deadline - self._elapsed_days + 1) / (deadline + 1)
        else:
            delivery_score = max(
                0.0, 1.0 - ((self._elapsed_days - deadline) / (deadline + 3))
            )
        delivery_score = min(max(delivery_score, 0.0), 1.0)

        split_bonus = 0.0
        if self._task_config.task_id == "task_hard" and procured > 0:
            unique_suppliers = len({order.supplier_id for order in self._orders})
            split_bonus = min(unique_suppliers / 3.0, 1.0) * 0.10

        total_negotiation_attempts = sum(self._negotiation_attempts.values())
        negotiation_score = 0.0
        if total_negotiation_attempts > 0:
            negotiation_score = min(
                self._negotiation_successes / total_negotiation_attempts, 1.0
            )

        components: Dict[str, float] = {
            "progress": round(progress_ratio, 4),
            "cost_score": round(cost_score, 4),
            "quality_score": round(quality_score, 4),
            "credibility_score": round(weighted_cred, 4),
            "delivery_score": round(delivery_score, 4),
            "payment_score": round(weighted_payment, 4),
            "split_bonus": round(split_bonus, 4),
            "negotiation_score": round(negotiation_score, 4),
        }

        weighted_total = (
            self._task_config.reward_weights.get("cost", 0.0) * cost_score
            + self._task_config.reward_weights.get("quality", 0.0) * quality_score
            + self._task_config.reward_weights.get("credibility", 0.0) * weighted_cred
            + self._task_config.reward_weights.get("delivery", 0.0) * delivery_score
            + self._task_config.reward_weights.get("payment", 0.0) * weighted_payment
            + self._task_config.reward_weights.get("negotiation", 0.0)
            * negotiation_score
            + split_bonus
        )

        quality_penalty = 0.0
        if procured > 0 and weighted_quality < self._quality_threshold_target:
            quality_penalty = min(
                (self._quality_threshold_target - weighted_quality) * 1.4, 0.35
            )

        late_penalty = 0.0
        if self._elapsed_days > self._deadline_target_days:
            late_penalty = min(
                (self._elapsed_days - self._deadline_target_days) / 15.0, 0.30
            )

        budget_penalty = 0.0
        if self._budget_remaining < 0:
            budget_penalty = 0.40

        invalid_penalty = min(self._invalid_actions * 0.05, 0.25)

        total = weighted_total * progress_ratio - (
            quality_penalty + late_penalty + budget_penalty + invalid_penalty
        )
        components["total_score"] = round(min(max(total, 0.0), 1.0), 4)
        return components

    def _apply_termination_rules(self) -> str:
        if self._remaining_quantity <= 0:
            return "procurement_completed"
        if self._budget_remaining <= 0:
            return "budget_exhausted"
        if self._elapsed_days > self._deadline_target_days + 3:
            return "deadline_exceeded"
        if self._invalid_actions >= 3:
            return "too_many_invalid_actions"
        if self._state.step_count >= self._task_config.max_steps:
            return "max_steps_reached"
        return ""

    def _build_observation(
        self,
        components: Dict[str, float],
        reward: float,
        done: bool,
        metadata: Dict[str, object] | None = None,
    ) -> ProcurementObservation:
        deadline_remaining = self._deadline_target_days - self._elapsed_days
        requirement = ProcurementStateSnapshot(
            material_type=self._task_config.material_type,
            required_quantity=self._required_quantity_target,
            remaining_quantity=max(0, self._remaining_quantity),
            budget_remaining=round(max(0.0, self._budget_remaining), 2),
            deadline_remaining_days=deadline_remaining,
            quality_threshold=self._quality_threshold_target,
            urgency=self._task_config.urgency,  # type: ignore[arg-type]
        )

        task = TaskSpec(
            task_id=self._task_config.task_id,  # type: ignore[arg-type]
            difficulty=self._task_config.difficulty,  # type: ignore[arg-type]
            objective=self._task_config.objective,
        )

        return ProcurementObservation(
            task=task,
            requirement=requirement,
            supplier_options=self._suppliers,
            past_selections=self._orders,
            score_components=components,
            invalid_action_count=self._invalid_actions,
            reward=round(reward, 4),
            done=done,
            metadata=metadata or {},
        )

    def _compute_dynamic_level(self) -> float:
        if self._difficulty_mode != "dynamic":
            return 0.0
        return min(1.0, max(0.0, (self._reset_count - 1) / 10.0))

    def _apply_dynamic_difficulty(self) -> None:
        level = self._dynamic_level
        self._required_quantity_target = int(
            round(self._task_config.required_quantity * (1.0 + (0.10 * level)))
        )
        self._deadline_target_days = max(
            3, int(round(self._task_config.deadline_days * (1.0 - (0.20 * level))))
        )
        self._quality_threshold_target = min(
            0.96, self._task_config.quality_threshold + (0.04 * level)
        )
        self._budget_target = round(
            self._task_config.budget * (1.0 - (0.10 * level)), 2
        )

        for i, supplier in enumerate(self._suppliers):
            price_multiplier = 1.0 + (0.06 * level) + ((i % 2) * 0.01 * level)
            delivery_increase = 1 if (level > 0.6 and i % 2 == 1) else 0
            quality_drop = 0.015 * level if i in (1, 3) else 0.0
            credibility_drop = 0.02 * level if i in (1, 3) else 0.0

            supplier.price_per_unit = round(
                supplier.price_per_unit * price_multiplier, 2
            )
            supplier.delivery_time_days = (
                supplier.delivery_time_days + delivery_increase
            )
            supplier.quality_score = max(
                0.0, round(supplier.quality_score - quality_drop, 4)
            )
            supplier.credibility_score = max(
                0.0, round(supplier.credibility_score - credibility_drop, 4)
            )

    def _find_supplier(self, supplier_id: str) -> SupplierOption | None:
        for supplier in self._suppliers:
            if supplier.supplier_id == supplier_id:
                return supplier
        return None

    def _invalidate_action(
        self, reason: str, metadata: Dict[str, object] | None = None
    ) -> float:
        self._invalid_actions += 1
        if metadata is not None:
            metadata["invalid_reason"] = reason
        return 0.08

    def _weighted_average(self, values: List[float]) -> float:
        if not self._orders:
            return 0.0
        total_qty = sum(order.quantity for order in self._orders)
        weighted = 0.0
        for value, order in zip(values, self._orders):
            weighted += value * order.quantity
        return weighted / total_qty if total_qty else 0.0

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
