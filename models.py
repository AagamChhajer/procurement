# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Typed action and observation models for the procurement environment."""

from typing import Dict, List, Literal, Optional

from openenv.core.env_server.types import Action, Observation
from pydantic import BaseModel, Field


class SupplierOption(BaseModel):
    """Supplier offer details visible to the agent."""

    supplier_id: str = Field(..., description="Stable supplier identifier")
    price_per_unit: float = Field(..., ge=0, description="Unit price in USD")
    quality_score: float = Field(..., ge=0, le=1, description="Expected quality score")
    credibility_score: float = Field(..., ge=0, le=1, description="Supplier trust score")
    delivery_time_days: int = Field(..., ge=1, description="Lead time in days")
    payment_terms: List[Literal["upfront", "net15", "net30", "credit"]] = Field(
        ..., description="Payment methods accepted by this supplier"
    )


class TaskSpec(BaseModel):
    """Current task specification in the episode."""

    task_id: Literal["task_easy", "task_medium", "task_hard"]
    difficulty: Literal["easy", "medium", "hard"]
    objective: str


class ProcurementStateSnapshot(BaseModel):
    """Procurement requirement and constraint snapshot."""

    material_type: str
    required_quantity: int = Field(..., ge=1)
    remaining_quantity: int = Field(..., ge=0)
    budget_remaining: float = Field(..., ge=0)
    deadline_remaining_days: int
    quality_threshold: float = Field(..., ge=0, le=1)
    urgency: Literal["low", "medium", "high"]


class OrderRecord(BaseModel):
    """Executed order leg used in history and grading."""

    supplier_id: str
    quantity: int = Field(..., ge=1)
    unit_price: float = Field(..., ge=0)
    payment_method: Literal["upfront", "net15", "net30", "credit"]
    expected_delivery_days: int = Field(..., ge=1)
    quality_score: float = Field(..., ge=0, le=1)
    credibility_score: float = Field(..., ge=0, le=1)


class SupplierSplit(BaseModel):
    """Quantity allocation for split orders."""

    supplier_id: str
    quantity: int = Field(..., ge=1)


class ProcurementAction(Action):
    """Agent action for procurement decisions."""

    action_type: Literal["select_supplier", "split_order", "delay_order", "negotiate_price"]
    supplier_id: Optional[str] = Field(default=None, description="Supplier id for single-supplier actions")
    quantity: Optional[int] = Field(default=None, ge=1, description="Units for single-supplier order")
    supplier_splits: List[SupplierSplit] = Field(
        default_factory=list,
        description="Split allocations for multi-supplier orders",
    )
    payment_method: Optional[Literal["upfront", "net15", "net30", "credit"]] = Field(
        default=None,
        description="Requested payment method",
    )
    delay_days: Optional[int] = Field(default=None, ge=1, le=7, description="Delay procurement by N days")
    negotiate_delta: Optional[float] = Field(
        default=None,
        ge=0.01,
        le=0.20,
        description="Requested fractional discount in negotiation (e.g. 0.05)",
    )


class ProcurementObservation(Observation):
    """Structured observation provided to the agent each step."""

    task: TaskSpec
    requirement: ProcurementStateSnapshot
    supplier_options: List[SupplierOption]
    past_selections: List[OrderRecord] = Field(default_factory=list)
    score_components: Dict[str, float] = Field(default_factory=dict)
    invalid_action_count: int = 0
