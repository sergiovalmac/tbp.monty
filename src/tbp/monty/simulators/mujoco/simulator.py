# Copyright 2025-2026 Thousand Brains Project
# Portions Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence, cast

from mujoco import (
    MjData,
    MjModel,
    MjSpec,
    Renderer,
    mj_forward,
    mjtGeom,
    mjtLightType,
)
from mujoco.viewer import launch_passive
from typing_extensions import Self, override

from tbp.monty.frameworks.actions.actions import Action
from tbp.monty.frameworks.agents import AgentID
from tbp.monty.frameworks.environments.environment import (
    ObjectID,
    ObjectInfo,
    SemanticID,
    SimulatedObjectEnvironment,
)
from tbp.monty.frameworks.models.abstract_monty_classes import Observations
from tbp.monty.frameworks.models.motor_system_state import ProprioceptiveState
from tbp.monty.frameworks.sensors import Resolution2D, SensorConfig, SensorID
from tbp.monty.math import IDENTITY_QUATERNION, ZERO_VECTOR, QuaternionWXYZ, VectorXYZ
from tbp.monty.simulators.mujoco.agents import Agent
from tbp.monty.simulators.mujoco.object_builders import (
    DataPathNotConfigured,
    MissingObjectModel,
    MissingObjectTexture,
    ObjectBuilderFactory,
    UnknownObjectType,
)

if TYPE_CHECKING:
    from functools import partial

logger = logging.getLogger(__name__)

# Map of names to MuJoCo primitive object types
PRIMITIVE_OBJECTS = {
    "box": mjtGeom.mjGEOM_BOX,
    "capsule": mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mjtGeom.mjGEOM_CYLINDER,
    "ellipsoid": mjtGeom.mjGEOM_ELLIPSOID,
    "sphere": mjtGeom.mjGEOM_SPHERE,
}

# Default rendering resolution in the event that there are no sensor
# configurations, e.g. in tests.
DEFAULT_RESOLUTION = Resolution2D(width=64, height=64)


MuJoCoAgentFactory = Callable[["MuJoCoSimulator"], Agent]

__all__ = [
    "DEFAULT_RESOLUTION",
    "PRIMITIVE_OBJECTS",
    "ActuateMethodMissing",
    "DataPathNotConfigured",
    "MissingObjectModel",
    "MissingObjectTexture",
    "MuJoCoAgentFactory",
    "MuJoCoSimulator",
    "UnknownObjectType",
]


class ActuateMethodMissing(RuntimeError):
    """The simulator applied an action to an agent that lacks that actuate method."""

    agent_class: type
    method_name: str

    def __init__(self, agent_class: type, method_name: str) -> None:
        msg = f"{agent_class.__name__} does not understand '{method_name}'"
        super().__init__(msg)
        self.agent_class = agent_class
        self.method_name = method_name


class MuJoCoSimulator(SimulatedObjectEnvironment):
    """Simulator implementation for MuJoCo.

    MuJoCo's data model consists of three parts, a spec defining the scene, a
    model representing a scene generated from a spec, and the associated data or state
    of the simulation based on the model.

    To allow programmatic editing of the scene, we're using an MjSpec that we will
    recompile the model and data from whenever an object is added or removed.
    """

    spec: MjSpec
    model: MjModel
    data: MjData

    _data_path: Path | None
    _raise_actuate_missing: bool
    _agent_partials: Sequence[MuJoCoAgentFactory]
    _agents: dict[AgentID, Agent]
    _object_count: int
    _renderers: dict[tuple[int, int], Renderer]
    id_to_semantic_id: dict[ObjectID, SemanticID]

    def __init__(
        self,
        agents: Sequence[MuJoCoAgentFactory] | None = None,
        data_path: str | Path | None = None,
        raise_actuate_missing: bool = True,
        show_viewer: bool = False,
    ) -> None:
        """Constructs a MuJoCo simulated environment.

        Args:
            agents: the agents to set up in the environment.
              These are provided by Hydra as partially applied constructors that
              are missing the `simulator` argument.
            data_path: the path to where custom object data should be loaded from.
            raise_actuate_missing: whether to raise an exception when an agent
              does not have an actuate method for an Action.
            show_viewer: whether to open an interactive MuJoCo viewer window
              that mirrors the simulation state.
        """
        self.spec = MjSpec()
        self.model = self.spec.compile()
        self.data = MjData(self.model)
        self._data_path = Path(data_path) if data_path else None
        self._object_builders = ObjectBuilderFactory(self._data_path)
        self._raise_actuate_missing = raise_actuate_missing

        self._agent_partials = [] if agents is None else agents
        self._agents = {}
        self._create_agents()

        # Track how many objects we add to the environment.
        # Note: We can't use the `model.ngeoms` for this since that will include parts
        # of the agents, especially when we start to add more structure to them.
        self._object_count = 0
        # Names of object bodies that have a free joint and can be grasped.
        self._graspable_object_bodies: list[str] = []
        # Maps MuJoCo object (geom) ids to the semantic ids assigned to the
        # objects they belong to, used for segmentation rendering.
        self.id_to_semantic_id = self._default_id_mapping()

        self._show_viewer = show_viewer
        self._viewer = None
        self._renderers = {}
        self._recompile()

    def _recompile(self) -> None:
        """Recompile the MuJoCo model while retaining any state data."""
        # The spec might be new, so reset all the options
        self._configure_spec_settings()
        self._configure_lights()
        self.model, self.data = self.spec.recompile(self.model, self.data)
        # The renderers have to be recreated when the model is updated.
        self._close_renderers()
        # Step the simulation so all objects are in their initial positions.
        mj_forward(self.model, self.data)
        self._reopen_viewer()

    def _reopen_viewer(self) -> None:
        """(Re)open the interactive viewer after the model is recompiled."""
        if not self._show_viewer:
            return
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.close()
        self._viewer = launch_passive(self.model, self.data)
        self._viewer.sync()

    def _sync_viewer(self) -> None:
        """Sync the viewer to reflect the current data state."""
        if not self._show_viewer:
            return
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

    def _configure_spec_settings(self) -> None:
        """Set all the relevant global settings on the spec object."""
        self.spec.option.gravity = (0.0, 0.0, 0.0)
        # Configure the maximum rendering resolution for the off-screen buffer.
        # Start with a default resolution in case we don't have agents and therefore
        # sensors to query, e.g. in tests.
        render_resolution = DEFAULT_RESOLUTION
        if self._agents:
            render_resolution = self._max_sensor_resolution()
        g = self.spec.visual.global_
        g.offheight = render_resolution.height
        g.offwidth = render_resolution.width

    def _configure_lights(self) -> None:
        """Configure the lights as needed.

        We're attempting to recreate the lighting setup we were getting from Habitat,
        i.e. a directional light from the front of the object, with ambient lighting
        on the back sides.

        Using a fixed ambient light on the back side doesn't provide good results, but
        putting it on the headlight does.

        Note: this makes a lot of assumptions about the layout of our scene and
          the objects in the scene.
        """
        # TODO: Consider making these configurable.

        # Configure the headlight to produce the ambient lighting we want on
        # the back of the objects.
        self.spec.visual.headlight.ambient = (0.5, 0.5, 0.5)
        self.spec.visual.headlight.diffuse = (0.0, 0.0, 0.0)
        self.spec.visual.headlight.specular = (0.0, 0.0, 0.0)
        # Add a directional light on the "front" side of the object.
        self.spec.worldbody.add_light(
            pos=(0, 0, 0.2),
            diffuse=(0.6, 0.6, 0.6),
            type=mjtLightType.mjLIGHT_DIRECTIONAL,
        )

    def renderer_for_res(self, resolution: Resolution2D) -> Renderer:
        """Creates or returns a renderer of the specified resolution.

        Used by Agents to get sensor specific renderers, since MuJoCo camera
        "resolution" doesn't affect the resolution of the captured images.

        Returns:
            a renderer of the specified resolution
        """
        resolution_key = (resolution.height, resolution.width)
        if resolution_key not in self._renderers:
            self._renderers[resolution_key] = Renderer(
                height=resolution.height, width=resolution.width, model=self.model
            )
        return self._renderers[resolution_key]

    def _create_agents(self) -> None:
        self._agents = {}
        for agent_partial in self._agent_partials:
            agent = agent_partial(self)
            self._agents[agent.id] = agent

    def _max_sensor_resolution(self) -> Resolution2D:
        """Returns the maximum width and heights of the sensors.

        Used by the simulator to determine the size of the off-screen rendering
        surface to ensure it is always large enough for any sensor images we
        need to render.

        Note: the maximum width and maximum height may come from separate sensors.

        Returns:
            max_width, max_height
        """
        max_width = max_height = 0
        # Introspect the agent partials to determine what the original sensor
        # configs were, so we can determine the maximum resolution needed.
        agent_sensor_cfgs: list[dict[SensorID, SensorConfig]] = []
        for p in cast("list[partial[Agent]]", self._agent_partials):
            agent_sensor_cfgs.append(p.keywords["sensor_configs"])
            # Wrist/gripper-mounted cameras live in a separate kwarg but
            # still render through the shared offscreen buffer.
            wrist_cfgs = p.keywords.get("wrist_sensor_configs")
            if wrist_cfgs:
                agent_sensor_cfgs.append(wrist_cfgs)
        for sensor_cfgs in agent_sensor_cfgs:
            for sensor_cfg in sensor_cfgs.values():
                max_height = max(max_height, sensor_cfg.resolution.height)
                max_width = max(max_width, sensor_cfg.resolution.width)
        return Resolution2D(height=max_height, width=max_width)

    def remove_all_objects(self) -> None:
        self.spec = MjSpec()
        self._create_agents()
        self._recompile()
        self._object_count = 0
        self._graspable_object_bodies = []
        self._object_builders.reset()
        self.id_to_semantic_id = self._default_id_mapping()

    @override
    def add_object(
        self,
        name: str,
        position: VectorXYZ = ZERO_VECTOR,
        rotation: QuaternionWXYZ = IDENTITY_QUATERNION,
        scale: VectorXYZ = (1.0, 1.0, 1.0),
        semantic_id: SemanticID | None = None,
        primary_target_object: ObjectID | None = None,
        graspable: bool = False,
    ) -> ObjectInfo:
        bodies_before = {b.name for b in self.spec.bodies} if graspable else set()
        geom_names_before = {self.model.geom(i).name for i in range(self.model.ngeom)}

        builder = self._object_builders.builder_for(name)
        builder.add_to_spec(
            self.spec,
            self._object_count,
            position,
            rotation,
            scale,
            name,
            movable=graspable,
        )

        if graspable:
            self._register_graspable(name, bodies_before)
        self._object_count += 1

        self._recompile()

        # Map every MuJoCo geom id belonging to the new object to a semantic id
        # so segmentation rendering can recover it. When no semantic id is
        # provided, fall back to the geom's primitive type, mirroring the
        # Habitat simulator's behaviour.
        object_id = ObjectID(self._object_count)
        object_semantic_id = semantic_id
        for i in range(self.model.ngeom):
            geom = self.model.geom(i)
            if geom.name in geom_names_before:
                continue
            geom_semantic_id = (
                semantic_id if semantic_id is not None else SemanticID(geom.type[0])
            )
            self.id_to_semantic_id[ObjectID(geom.id)] = geom_semantic_id
            object_id = ObjectID(geom.id)
            object_semantic_id = geom_semantic_id

        return ObjectInfo(
            object_id=object_id,
            semantic_id=object_semantic_id,
        )

    @property
    def graspable_object_bodies(self) -> list[str]:
        """Body names of objects that can be grasped (free-joint bodies)."""
        return list(self._graspable_object_bodies)

    def _register_graspable(self, name: str, bodies_before: set[str]) -> None:
        """Track the body of a just-added movable object for grasping.

        Raises:
            UnknownObjectType: If the object did not add a graspable body.
        """
        new_bodies = [b for b in self.spec.bodies if b.name not in bodies_before]
        if not new_bodies:
            raise UnknownObjectType(f"Object {name!r} did not add a graspable body.")
        self._graspable_object_bodies.append(new_bodies[0].name)

    @property
    def observations(self) -> Observations:
        obs = Observations()
        for agent in self._agents.values():
            obs[agent.id] = agent.observations
        return obs

    @property
    def states(self) -> ProprioceptiveState:
        states = ProprioceptiveState()
        for agent in self._agents.values():
            states[agent.id] = agent.state
        return states

    @override
    def step(
        self, actions: Sequence[Action]
    ) -> tuple[Observations, ProprioceptiveState]:
        for action in actions:
            agent = self._agents[action.agent_id]
            logger.debug(f"Applying {action} to {agent}")
            try:
                action.act(agent)  # type: ignore[attr-defined]
            except AttributeError as exc:
                # Only catch missing actuate methods, propagate any other errors
                if exc.name and exc.name.startswith("actuate_"):
                    if self._raise_actuate_missing:
                        raise ActuateMethodMissing(
                            agent_class=exc.obj.__class__, method_name=exc.name
                        ) from None
                    msg = f"{exc.obj} does not understand {exc.name}"
                    logger.warning(msg)
                    continue
                raise
        mj_forward(self.model, self.data)
        self._sync_viewer()
        return self.observations, self.states

    def reset(self) -> tuple[Observations, ProprioceptiveState]:
        for agent in self._agents.values():
            agent.reset()
        mj_forward(self.model, self.data)
        self._sync_viewer()
        return self.observations, self.states

    def close(self) -> None:
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.close()
        self._viewer = None
        self._close_renderers()

    def _close_renderers(self) -> None:
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @staticmethod
    def _default_id_mapping() -> dict[ObjectID, SemanticID]:
        """Create the default ID mapping with an entry for the background.

        This is needed because the Habitat version would return 0 for the
        background, and MuJoCo sets the background to -1.

        Returns:
            new mapping dictionary
        """
        return {ObjectID(-1): SemanticID(0)}
