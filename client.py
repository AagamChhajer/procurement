# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Procurement Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

try:
    from .models import ProcurementAction, ProcurementObservation
except ImportError:
    from models import ProcurementAction, ProcurementObservation


class ProcurementEnv(
    EnvClient[ProcurementAction, ProcurementObservation, State]
):
    """
    Client for the Procurement Environment.

    This client maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with lower latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with ProcurementEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset()
        ...     print(result.observation.echoed_message)
        ...
        ...     result = client.step(ProcurementAction(message="Hello!"))
        ...     print(result.observation.echoed_message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = ProcurementEnv.from_docker_image("procurement-env:latest")
        >>> try:
        ...     result = client.reset()
        ...     result = client.step(ProcurementAction(message="Test"))
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: ProcurementAction) -> Dict:
        """
        Convert ProcurementAction to JSON payload for step message.

        Args:
            action: ProcurementAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return action.model_dump(exclude_none=True)

    def _parse_result(self, payload: Dict) -> StepResult[ProcurementObservation]:
        """
        Parse server response into StepResult[ProcurementObservation].

        Args:
            payload: JSON response data from server

        Returns:
            StepResult with ProcurementObservation
        """
        obs_data = payload.get("observation", {})
        obs_payload = dict(obs_data)
        obs_payload.setdefault("done", payload.get("done", False))
        obs_payload.setdefault("reward", payload.get("reward"))
        observation = ProcurementObservation(**obs_payload)

        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from state request

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
