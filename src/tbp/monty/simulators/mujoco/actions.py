# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""MuJoCo-specific actions.

These extend the shared action framework (``tbp.monty.frameworks.actions``)
without modifying it, so simulator-specific actions never conflict with
upstream changes to that module. ``SetGripperState`` subclasses the shared
:class:`~tbp.monty.frameworks.actions.actions.Action` base, so it is encoded by
the generic ``ActionJSONEncoder`` automatically (registered for ``Action``).
For decoding, use :class:`MuJoCoActionJSONDecoder`, which handles these actions
and delegates everything else to the base decoder.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from typing_extensions import Protocol

from tbp.monty.frameworks.actions.actions import Action, ActionJSONDecoder

if TYPE_CHECKING:
    from numpy.random import RandomState

    from tbp.monty.frameworks.agents import AgentID

__all__ = [
    "MuJoCoActionJSONDecoder",
    "SetGripperState",
    "SetGripperStateActionSampler",
    "SetGripperStateActuator",
]


class SetGripperStateActionSampler(Protocol):
    def sample_set_gripper_state(
        self, agent_id: AgentID, rng: RandomState
    ) -> SetGripperState: ...


class SetGripperStateActuator(Protocol):
    def actuate_set_gripper_state(self, action: SetGripperState) -> None: ...


class SetGripperState(Action):
    """Open or close a mounted gripper.

    Closing attempts to grasp the nearest graspable object near the gripper's
    tool-center-point; opening releases any held object.
    """

    @staticmethod
    def sample(
        agent_id: AgentID, sampler: SetGripperStateActionSampler, rng: RandomState
    ) -> SetGripperState:
        return sampler.sample_set_gripper_state(agent_id, rng)

    def __init__(self, agent_id: AgentID, closed: bool) -> None:
        super().__init__(agent_id=agent_id)
        self.closed = closed

    def act(self, actuator: SetGripperStateActuator) -> None:
        actuator.actuate_set_gripper_state(self)


class MuJoCoActionJSONDecoder(ActionJSONDecoder):
    """Action decoder that also handles MuJoCo-specific actions.

    Decodes :class:`SetGripperState` and delegates all other actions to the
    base :class:`~tbp.monty.frameworks.actions.actions.ActionJSONDecoder`.
    """

    def object_hook(self, obj: dict[str, Any]) -> Any:
        if obj.get("action") == SetGripperState.action_name():
            return SetGripperState(agent_id=obj["agent_id"], closed=obj["closed"])
        return super().object_hook(obj)
