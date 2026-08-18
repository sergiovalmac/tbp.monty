# Copyright 2025-2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.

"""Object builders for MuJoCo simulator.

This module contains builder classes that add objects to MuJoCo scenes:
- PrimitiveObjectBuilder: Geometric primitives (sphere, box, cylinder, etc.)
- DataPathYCBBuilder: YCB objects from a pre-converted data directory
- MJCFObjectBuilder: Objects from MJCF (XML) files
- STLObjectBuilder: Objects from raw ``.stl`` mesh files
- OBJObjectBuilder: Objects from Wavefront ``.obj`` mesh files
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import quaternion as qt
import trimesh
from mujoco import MjsBody, MjSpec, mjtGeom, mjtTexture, mjtTextureRole
from PIL import Image

from tbp.monty.geometry import Rotation
from tbp.monty.math import QuaternionWXYZ, VectorXYZ
from tbp.monty.simulators.mujoco.objects import (
    ObjectMetadata,
    load_object_metadata,
)


class UnknownObjectType(RuntimeError):
    """An unknown object type is requested."""


class MissingObjectModel(RuntimeError):
    """An object type is missing an object model file."""


class MissingObjectTexture(RuntimeError):
    """An object type is missing a texture file."""


class DataPathNotConfigured(RuntimeError):
    """The data_path is not configured and a custom object is requested."""


VALID_MJCF_EXTENSIONS = {".xml", ".mjcf"}

#: Map primitive shape names to MuJoCo geometry type enums.
PRIMITIVE_GEOM_TYPES: dict[str, mjtGeom] = {
    "box": mjtGeom.mjGEOM_BOX,
    "capsule": mjtGeom.mjGEOM_CAPSULE,
    "cylinder": mjtGeom.mjGEOM_CYLINDER,
    "ellipsoid": mjtGeom.mjGEOM_ELLIPSOID,
    "sphere": mjtGeom.mjGEOM_SPHERE,
}


def quaternion_to_list(rotation) -> list[float]:
    """Convert a quaternion to a flat list in wxyz order for MuJoCo.

    Accepts the heterogeneous quaternion representations used throughout the
    codebase and normalises them into the ``[w, x, y, z]`` list that MuJoCo's
    spec API expects.

    Leverages :func:`quaternion.as_float_array` for ``quaternion.quaternion``
    objects (the same helper used by the framework's ``BufferEncoder``).

    Args:
        rotation: Quaternion in any supported format —
            ``quaternion.quaternion``, ``numpy.ndarray``, or 4-tuple/list.

    Returns:
        List of quaternion components ``[w, x, y, z]``.

    Raises:
        ValueError: If the format is not recognised.
    """
    if isinstance(rotation, qt.quaternion):
        return qt.as_float_array(rotation).tolist()
    if isinstance(rotation, np.ndarray):
        return rotation.tolist()
    if isinstance(rotation, (tuple, list)) and len(rotation) == 4:
        return list(rotation)
    raise ValueError(f"Unsupported quaternion format: {type(rotation)}")


# Nominal mass/inertia for movable (free-joint) objects. They are only ever
# kinematically slaved to a gripper (never dynamically simulated), so these
# just need to be positive for the model to compile.
MOVABLE_OBJECT_MASS = 0.05
MOVABLE_OBJECT_INERTIA = 1e-5


class ObjectBuilderBase(ABC):
    """Abstract base class for MuJoCo object builders."""

    @abstractmethod
    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
        name: str | Path,
        **kwargs,
    ) -> None:
        """Add an object to the MuJoCo spec.

        Args:
            spec: MuJoCo spec to add the object to.
            object_count: Monotonically increasing index used to generate a
                unique name for the object in the scene.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Scale factors for x, y, z dimensions.
            name: Object identifier -- a primitive name, YCB name, or MJCF path.
            **kwargs: Builder-specific keyword arguments.
        """

    @abstractmethod
    def is_object(self, name: str | Path) -> bool:
        """Check whether *name* refers to an object this builder can handle.

        Args:
            name: Object name or path to check.

        Returns:
            ``True`` if this builder can handle the given name.
        """

    def _make_movable(self, body) -> None:
        """Turn a body into a movable free-joint body for grasping.

        Adds a free joint and a nominal explicit inertia. Such objects are
        only ever kinematically slaved to a gripper, never dynamically
        simulated, so the inertia values just need to be positive for the
        model to compile.
        """
        body.add_freejoint()
        body.explicitinertial = True
        body.mass = MOVABLE_OBJECT_MASS
        body.inertia = [MOVABLE_OBJECT_INERTIA] * 3


def _habitat_corrected_quat(rotation: QuaternionWXYZ):
    """Rotate a primitive to match Habitat's orientation convention.

    Habitat orients its capsule with the round ends along the vertical axis
    while MuJoCo orients it along Z, so a -90 degree rotation about X is
    applied to primitives for parity with Habitat. Kept for the Habitat ->
    MuJoCo transition; remove once Habitat support is gone.

    Returns:
        The corrected orientation as returned by ``Rotation.as_quat()``.
    """
    correction = Rotation.from_euler("x", -90, degrees=True)
    return (Rotation.from_quat(rotation) * correction).as_quat()


class PrimitiveObjectBuilder(ObjectBuilderBase):
    """Builder for primitive MuJoCo geometric objects."""

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
        name: str | Path,
        *,
        rgba: tuple[float, float, float, float] | None = None,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        assert isinstance(name, str), "Primitive object name must be a string"

        geom_type = PRIMITIVE_GEOM_TYPES.get(name)
        if geom_type is None:
            raise ValueError(
                f"Unknown MuJoCo primitive: {name!r}. "
                f"Valid primitives: {sorted(PRIMITIVE_GEOM_TYPES)}"
            )

        obj_name = f"{name}_{object_count}"
        quat = _habitat_corrected_quat(rotation)
        if movable:
            body = spec.worldbody.add_body(
                name=f"{obj_name}_body", pos=position, quat=quat
            )
            geom = body.add_geom(name=obj_name, type=geom_type, size=scale)
            self._make_movable(body)
        else:
            geom = spec.worldbody.add_geom(
                name=obj_name,
                type=geom_type,
                size=scale,
                pos=position,
                quat=quat,
            )
        if rgba is not None:
            geom.rgba = rgba

    def is_object(self, name: str | Path) -> bool:
        return isinstance(name, str) and name in PRIMITIVE_GEOM_TYPES


# Primitives named the way Habitat-Sim names them, mapped to MuJoCo geom
# types. Kept for compatibility during the Habitat -> MuJoCo transition so
# existing configs (e.g. "cubeSolid") keep working without renaming.
# TODO: remove once Habitat is gone and configs use MuJoCo primitive names.
HABITAT_PRIMITIVE_OBJECTS: dict[str, mjtGeom] = {
    "capsule3DSolid": mjtGeom.mjGEOM_CAPSULE,
    "cubeSolid": mjtGeom.mjGEOM_BOX,
    "cylinderSolid": mjtGeom.mjGEOM_CYLINDER,
    # MuJoCo lacks a cone primitive, so substitute a sphere.
    "coneSolid": mjtGeom.mjGEOM_SPHERE,
}

# Habitat primitives are about ten times smaller than MuJoCo's defaults.
HABITAT_SCALING_FACTOR = (0.1, 0.1, 0.1)


class HabitatPrimitiveObjectBuilder(ObjectBuilderBase):
    """Builder for primitives named the way Habitat-Sim names them.

    Kept for compatibility during the Habitat -> MuJoCo transition so
    existing configs (e.g. ``"cubeSolid"``) keep working without renaming.
    Habitat primitives are about ten times smaller than MuJoCo's defaults,
    and Habitat orients its capsule along the vertical axis while MuJoCo
    orients it along Z, so this applies a fixed scale factor and a -90
    degree rotation about X. This whole builder can be deleted once Habitat
    support is removed.
    """

    def is_object(self, name: str | Path) -> bool:
        return isinstance(name, str) and name in HABITAT_PRIMITIVE_OBJECTS

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
        name: str | Path,
        *,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        geom_type = HABITAT_PRIMITIVE_OBJECTS[name]
        obj_name = f"{name}_{object_count}"
        scaled = (
            scale[0] * HABITAT_SCALING_FACTOR[0],
            scale[1] * HABITAT_SCALING_FACTOR[1],
            scale[2] * HABITAT_SCALING_FACTOR[2],
        )
        quat = _habitat_corrected_quat(rotation)
        if movable:
            body = spec.worldbody.add_body(
                name=f"{obj_name}_body", pos=position, quat=quat
            )
            body.add_geom(name=obj_name, type=geom_type, size=scaled)
            self._make_movable(body)
        else:
            spec.worldbody.add_geom(
                name=obj_name,
                type=geom_type,
                size=scaled,
                pos=position,
                quat=quat,
            )


class MJCFObjectBuilder(ObjectBuilderBase):
    """Builder for adding objects from MJCF XML files."""

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
        name: str | Path,
        **kwargs,  # noqa: ARG002
    ) -> None:
        try:
            temp_spec = MjSpec()
            mjcf_path = Path(name)
            source_dir = mjcf_path.parent
            temp_spec.from_file(str(name))

            obj_name = f"mjcf_{object_count}"

            parent_body = spec.worldbody.add_body()
            parent_body.name = obj_name
            parent_body.pos = position
            parent_body.quat = rotation

            self._copy_assets(spec, temp_spec, obj_name, source_dir)
            self._copy_bodies_recursive(
                source_body=temp_spec.worldbody,
                dest_body=parent_body,
                scale=scale,
                prefix=obj_name,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to add object from MJCF source: {e}") from e

    @staticmethod
    def _copy_bodies_recursive(
        source_body: MjsBody,
        dest_body: MjsBody,
        scale: VectorXYZ,
        prefix: str,
    ) -> None:
        """Recursively copy bodies and their geoms from source to destination.

        Args:
            source_body: Source body to copy from.
            dest_body: Destination body to copy to.
            scale: Scale factors for positions and sizes.
            prefix: Prefix to add to names to avoid conflicts.
        """
        scale_array = np.array(scale)

        src_child = source_body.first_body()
        while src_child:
            dest_child = dest_body.add_body()

            if hasattr(src_child, "name") and src_child.name:
                dest_child.name = f"{prefix}_{src_child.name}"
            if hasattr(src_child, "pos") and src_child.pos is not None:
                dest_child.pos = tuple(np.array(src_child.pos) * scale_array)
            if hasattr(src_child, "quat") and src_child.quat is not None:
                dest_child.quat = src_child.quat

            src_geom = src_child.first_geom()
            while src_geom:
                dest_geom = dest_child.add_geom()
                if hasattr(src_geom, "name") and src_geom.name:
                    dest_geom.name = f"{prefix}_{src_geom.name}"
                if hasattr(src_geom, "type"):
                    dest_geom.type = src_geom.type
                if hasattr(src_geom, "size") and src_geom.size is not None:
                    dest_geom.size = tuple(np.array(src_geom.size) * scale_array)
                if hasattr(src_geom, "pos") and src_geom.pos is not None:
                    dest_geom.pos = tuple(np.array(src_geom.pos) * scale_array)
                if hasattr(src_geom, "quat") and src_geom.quat is not None:
                    dest_geom.quat = src_geom.quat
                if hasattr(src_geom, "rgba") and src_geom.rgba is not None:
                    dest_geom.rgba = src_geom.rgba
                if hasattr(src_geom, "meshname") and src_geom.meshname:
                    dest_geom.meshname = f"{prefix}_{src_geom.meshname}"

                src_geom = src_child.next_geom(src_geom)

            MJCFObjectBuilder._copy_bodies_recursive(
                src_child, dest_child, scale, prefix
            )
            src_child = source_body.next_body(src_child)

    @staticmethod
    def _copy_assets(
        dest_spec: MjSpec,
        source_spec: MjSpec,
        prefix: str,
        source_dir: Path | None = None,
    ) -> None:
        """Copy asset definitions (meshes, textures, materials) from source spec.

        Args:
            dest_spec: Destination spec to add assets to.
            source_spec: Source spec containing assets.
            prefix: Prefix to add to asset names to avoid conflicts.
            source_dir: Directory of source MJCF file for resolving relative
                mesh paths.
        """
        for idx, src_mesh in enumerate(source_spec.mesh):
            dest_mesh = dest_spec.add_mesh()

            if hasattr(src_mesh, "name") and src_mesh.name:
                dest_mesh.name = f"{prefix}_{src_mesh.name}"
            elif hasattr(src_mesh, "file") and src_mesh.file:
                mesh_filename = Path(src_mesh.file).stem
                dest_mesh.name = f"{prefix}_{mesh_filename}"
            else:
                dest_mesh.name = f"{prefix}_mesh_{idx}"

            if hasattr(src_mesh, "file") and src_mesh.file:
                mesh_file = src_mesh.file
                if source_dir is not None:
                    mesh_path = Path(mesh_file)
                    if not mesh_path.is_absolute():
                        meshdir = getattr(source_spec, "meshdir", None)
                        if meshdir:
                            mesh_path = source_dir / meshdir / mesh_path
                        else:
                            mesh_path = source_dir / mesh_path
                        mesh_path = mesh_path.resolve()
                        mesh_file = str(mesh_path)
                dest_mesh.file = mesh_file
            if hasattr(src_mesh, "scale") and src_mesh.scale is not None:
                dest_mesh.scale = src_mesh.scale

    def is_object(self, name: str | Path) -> bool:
        if not isinstance(name, (Path, str)):
            return False
        path_obj = Path(name) if isinstance(name, str) else name
        return path_obj.exists() and path_obj.suffix.lower() in VALID_MJCF_EXTENSIONS


class YCBObjectBuilder(ObjectBuilderBase):
    """Builder for YCB objects stored as pre-converted files.

    Expects each object's files in a directory under ``data_path`` matching
    the object name, containing ``textured.obj``, ``texture_map.png``, and
    ``metadata.json``.
    """

    def __init__(self, ycb_path: Path):
        self.data_path = ycb_path
        self.ycb_path = ycb_path
        self.cache_dir = Path.home() / ".cache" / "tbp" / "mujoco_meshes"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._name_cache: dict[str, str] = {}

    def _resolve_name(self, name: str) -> str | None:
        """Resolve a possibly-short YCB name to an actual mesh directory name.

        YCB mesh directories use prefixed names like ``025_mug``. Experiment
        configs commonly refer to objects by their short name (``mug``). This
        method matches either an exact directory name or one ending in
        ``_<name>``. Habitat performs an equivalent substring lookup via its
        template manager.

        Args:
            name: Short or full YCB object name.

        Returns:
            The matching directory name under ``meshes/``, or ``None`` if no
            match exists.
        """
        if name in self._name_cache:
            return self._name_cache[name]
        meshes_dir = self.ycb_path / "meshes"
        if not meshes_dir.exists():
            return None
        if (meshes_dir / name).exists():
            self._name_cache[name] = name
            return name
        # Match a directory whose name ends with the short name preceded by a
        # ``_`` or ``-`` separator (e.g. ``025_mug`` or ``073-c_lego_duplo``).
        suffixes = (f"_{name}", f"-{name}")
        for child in sorted(meshes_dir.iterdir()):
            if child.is_dir() and child.name.endswith(suffixes):
                self._name_cache[name] = child.name
                return child.name
        return None

    def is_object(self, name: str | Path) -> bool:
        """Check if the given name refers to a YCB object.

        Args:
            name: Object name to check

        Returns:
            True if this is a YCB object, False otherwise
        """
        if not isinstance(name, str):
            return False
        return self._resolve_name(name) is not None

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ | qt.quaternion | np.ndarray,
        scale: VectorXYZ,
        name: str | Path,
        *,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Add a YCB object mesh to the MuJoCo spec.

        When the source GLB contains a texture, this method also creates the
        corresponding MuJoCo texture, material, and assigns the material to the
        mesh geom so the object renders with its original appearance.

        Args:
            spec: MuJoCo spec to add the object to
            object_count: Unique identifier for the object instance
            name: YCB object name (e.g., '002_master_chef_can')
            position: Initial position of the object
            rotation: Initial orientation of the object
            scale: Scale factors for x, y, z dimensions
            movable: Whether the object gets a free joint so it can be grasped.
            **kwargs: Ignored; accepted for interface compatibility.

        Raises:
            FileNotFoundError: If the mesh file cannot be found
        """
        assert isinstance(name, str), "YCB object name must be a string"
        resolved = self._resolve_name(name)
        if resolved is None:
            raise FileNotFoundError(
                f"YCB object {name!r} not found under {self.ycb_path / 'meshes'}"
            )
        mesh_file = self._find_mesh_file(resolved)
        obj_name = f"{name}_{object_count}"
        obj_file, texture_file = self._convert_glb_to_obj(mesh_file, obj_name)

        # Add mesh to spec
        mesh = spec.add_mesh()
        mesh.name = obj_name
        mesh.file = str(obj_file)
        mesh.scale = scale

        # Add texture + material if a texture was extracted
        material_name = None
        if texture_file is not None:
            material_name = self._add_texture_and_material(spec, obj_name, texture_file)

        # Add body for the mesh
        body = spec.worldbody.add_body()
        body.name = f"{obj_name}_body"
        body.pos = position
        body.quat = quaternion_to_list(rotation)

        # Add geom that uses the mesh
        geom = body.add_geom()
        geom.name = obj_name
        geom.type = mjtGeom.mjGEOM_MESH
        geom.meshname = obj_name

        if material_name is not None:
            geom.material = material_name

        if movable:
            self._make_movable(body)

    @staticmethod
    def _add_texture_and_material(
        spec: MjSpec, obj_name: str, texture_file: Path
    ) -> str:
        """Create a MuJoCo texture and material referencing a PNG file.

        MuJoCo does not auto-parse MTL files, so texture and material must be
        created explicitly in the spec.

        Args:
            spec: MuJoCo spec to add assets to
            obj_name: Base name used to derive unique asset names
            texture_file: Absolute path to the PNG texture image

        Returns:
            The name of the created material (to assign to the geom).
        """
        tex_name = f"{obj_name}_tex"
        mat_name = f"{obj_name}_mat"

        # Read image dimensions
        with Image.open(str(texture_file)) as img:
            width, height = img.size

        # Add texture
        tex = spec.add_texture()
        tex.name = tex_name
        tex.type = mjtTexture.mjTEXTURE_2D
        tex.file = str(texture_file)
        tex.width = width
        tex.height = height
        tex.nchannel = 3

        # Add material that references the texture.
        # NOTE: ``mat.textures`` returns a *copy* of the internal list, so
        # item assignment (``mat.textures[i] = …``) silently fails.  We must
        # assign the whole list at once.  Index 1 corresponds to the "2d"
        # texture role (``mjTEXROLE_RGB``) which is what ``<material
        # texture="…"/>`` maps to in MJCF XML.
        mat = spec.add_material()
        mat.name = mat_name
        tex_slots = [""] * 10
        tex_slots[1] = tex_name
        mat.textures = tex_slots
        mat.texrepeat = [1, 1]

        return mat_name

    def _find_mesh_file(self, ycb_name: str) -> Path:
        """Find the mesh file for a YCB object.

        Prefers ``textured.glb.orig`` because it contains standard PNG textures
        that trimesh can decode.  The regular ``textured.glb`` uses Basis
        Universal compressed textures (``image/x-basis``) which trimesh cannot
        read, so textures would be lost.

        Args:
            ycb_name: YCB object name (e.g., '002_master_chef_can')

        Returns:
            Path to the mesh file

        Raises:
            FileNotFoundError: If no suitable mesh file is found
        """
        mesh_dir = self.ycb_path / "meshes" / ycb_name / "google_16k"

        if not mesh_dir.exists():
            raise FileNotFoundError(f"Mesh directory not found: {mesh_dir}")

        # Prefer .glb.orig (has PNG textures that trimesh can decode)
        glb_orig = mesh_dir / "textured.glb.orig"
        if glb_orig.exists():
            return glb_orig

        # Fall back to .glb (Basis Universal textures - no texture support)
        glb_file = mesh_dir / "textured.glb"
        if glb_file.exists():
            return glb_file

        raise FileNotFoundError(f"No mesh file found in {mesh_dir}")

    def _convert_glb_to_obj(
        self, glb_file: Path, obj_name: str
    ) -> tuple[Path, Path | None]:
        """Convert GLB mesh file to OBJ format for MuJoCo.

        When the GLB contains a PNG base-color texture (as in ``.glb.orig``
        files), the texture image is extracted and saved alongside the OBJ so
        that MuJoCo can reference it.

        Args:
            glb_file: Path to the GLB file
            obj_name: Name for the output OBJ file

        Returns:
            Tuple of (obj_path, texture_path).  ``texture_path`` is ``None``
            when the mesh has no extractable texture.
        """
        obj_file = self.cache_dir / f"{obj_name}.obj"
        tex_file = self.cache_dir / f"{obj_name}_texture.png"

        # Skip conversion if OBJ already exists
        if obj_file.exists():
            return obj_file, tex_file if tex_file.exists() else None

        # Load GLB (force file_type='glb' for .glb.orig extension)
        mesh = trimesh.load(str(glb_file), file_type="glb")

        # Handle scene vs single mesh
        if isinstance(mesh, trimesh.Scene):
            mesh = trimesh.util.concatenate(
                [
                    geom
                    for geom in mesh.geometry.values()
                    if isinstance(geom, trimesh.Trimesh)
                ]
            )

        # Export as OBJ (preserves UV coordinates)
        mesh.export(str(obj_file))

        # Extract texture if available
        texture_path = self._extract_texture(mesh, tex_file)

        return obj_file, texture_path

    @staticmethod
    def _extract_texture(mesh: trimesh.Trimesh, output_path: Path) -> Path | None:
        """Extract the base-color texture image from a trimesh object.

        Args:
            mesh: Trimesh with potential texture material
            output_path: Where to save the extracted PNG

        Returns:
            Path to the saved texture, or ``None`` if no texture was found.
        """
        try:
            material = mesh.visual.material
            base_color = getattr(material, "baseColorTexture", None)
            if base_color is None:
                base_color = getattr(material, "image", None)
            if base_color is None:
                return None

            # Convert to RGB (MuJoCo expects 3-channel textures)
            rgb = base_color.convert("RGB")
            rgb.save(str(output_path))
        except Exception:  # noqa: BLE001 - any decode/IO failure means no texture
            return None
        else:
            return output_path


class STLObjectBuilder(ObjectBuilderBase):
    """Builder for objects supplied as raw ``.stl`` mesh files.

    Unlike :class:`YCBObjectBuilder`, STL files carry geometry only -- no UV
    coordinates, materials, or textures -- so the object is rendered with a
    single uniform color.

    An object is handled by this builder when its name is a path ending in
    ``.stl`` that resolves to an existing file, either as given (absolute or
    relative to the current working directory) or relative to ``data_path``.

    STL coordinates are unitless; MuJoCo treats them as metres. Use the
    ``scale`` argument (e.g. ``0.001`` for a millimetre mesh) to convert.
    """

    #: Uniform color applied to the geom, since STL meshes carry no material.
    DEFAULT_RGBA = (0.7, 0.7, 0.7, 1.0)

    def __init__(self, data_path: Path | None = None) -> None:
        self.data_path = Path(data_path) if data_path else None

    def _resolve_path(self, name: str | Path) -> Path | None:
        """Resolve *name* to an existing ``.stl`` file, or ``None``.

        Args:
            name: Object name; handled only when it is a path ending in
                ``.stl``.

        Returns:
            The resolved file path, or ``None`` if *name* is not an existing
            STL file.
        """
        if not isinstance(name, (str, Path)):
            return None
        path = Path(name)
        if path.suffix.lower() != ".stl":
            return None
        if path.is_file():
            return path
        if self.data_path is not None:
            candidate = self.data_path / path
            if candidate.is_file():
                return candidate
        return None

    def is_object(self, name: str | Path) -> bool:
        """Check whether *name* refers to an existing STL file.

        Args:
            name: Object name or path to check.

        Returns:
            ``True`` if *name* resolves to an existing ``.stl`` file.
        """
        return self._resolve_path(name) is not None

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ | qt.quaternion | np.ndarray,
        scale: VectorXYZ,
        name: str | Path,
        *,
        rgba: tuple[float, float, float, float] | None = None,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Add an STL mesh object to the MuJoCo spec.

        Args:
            spec: MuJoCo spec to add the object to.
            object_count: Unique identifier for the object instance.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Scale factors for x, y, z dimensions.
            name: Path to the ``.stl`` file.
            rgba: Optional color override; defaults to :attr:`DEFAULT_RGBA`
                since STL meshes have no material of their own.
            movable: Whether the object gets a free joint so it can be grasped.
            **kwargs: Ignored; accepted for interface compatibility.

        Raises:
            FileNotFoundError: If the STL file cannot be found.
        """
        stl_path = self._resolve_path(name)
        if stl_path is None:
            raise FileNotFoundError(f"STL object {name!r} not found.")
        obj_name = f"{stl_path.stem}_{object_count}"

        # STL files often place the mesh origin away from the geometry center
        # (CAD origin). MuJoCo rotates a mesh about its frame origin, so an
        # off-center origin makes init rotations pivot the object in an arc,
        # which spreads the accumulated points into overlapping/duplicate poses
        # in the learned model. Re-center by mapping the bounding-box center to
        # the body origin via ``refpos`` so all rotations pivot about the
        # geometry center.
        loaded = trimesh.load(str(stl_path), force="mesh")
        bbox_center = loaded.bounding_box.centroid

        mesh = spec.add_mesh()
        mesh.name = obj_name
        mesh.file = str(stl_path.resolve())
        mesh.scale = scale
        mesh.refpos = tuple(float(c) for c in bbox_center)

        body = spec.worldbody.add_body()
        body.name = f"{obj_name}_body"
        body.pos = position
        body.quat = quaternion_to_list(rotation)

        geom = body.add_geom()
        geom.name = obj_name
        geom.type = mjtGeom.mjGEOM_MESH
        geom.meshname = obj_name
        geom.rgba = rgba if rgba is not None else self.DEFAULT_RGBA

        if movable:
            self._make_movable(body)


class OBJObjectBuilder(ObjectBuilderBase):
    """Builder for objects supplied as Wavefront ``.obj`` mesh files.

    OBJ files store geometry (and optional UV coordinates / normals) and usually
    reference a companion ``.mtl`` material file with texture images. MuJoCo
    loads OBJ *geometry* natively but does not parse MTL materials, so -- as with
    :class:`YCBObjectBuilder` -- any texture is extracted here and re-created as
    a MuJoCo texture + material. If no texture is found, the object renders with
    a single uniform color.

    An object is handled by this builder when its name is a path ending in
    ``.obj`` that resolves to an existing file, either as given (absolute or
    relative to the current working directory) or relative to ``data_path``.

    OBJ coordinates are unitless; MuJoCo treats them as metres. Use the
    ``scale`` argument (e.g. ``0.001`` for a millimetre mesh) to convert.
    """

    #: Uniform color used when the OBJ has no extractable texture/material.
    DEFAULT_RGBA = (0.7, 0.7, 0.7, 1.0)

    def __init__(self, data_path: Path | None = None) -> None:
        self.data_path = Path(data_path) if data_path else None
        self.cache_dir = Path.home() / ".cache" / "tbp" / "mujoco_meshes"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, name: str | Path) -> Path | None:
        """Resolve *name* to an existing ``.obj`` file, or ``None``.

        Args:
            name: Object name; handled only when it is a path ending in
                ``.obj``.

        Returns:
            The resolved file path, or ``None`` if *name* is not an existing
            OBJ file.
        """
        if not isinstance(name, (str, Path)):
            return None
        path = Path(name)
        if path.suffix.lower() != ".obj":
            return None
        if path.is_file():
            return path
        if self.data_path is not None:
            candidate = self.data_path / path
            if candidate.is_file():
                return candidate
        return None

    def is_object(self, name: str | Path) -> bool:
        """Check whether *name* refers to an existing OBJ file.

        Args:
            name: Object name or path to check.

        Returns:
            ``True`` if *name* resolves to an existing ``.obj`` file.
        """
        return self._resolve_path(name) is not None

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ | qt.quaternion | np.ndarray,
        scale: VectorXYZ,
        name: str | Path,
        *,
        rgba: tuple[float, float, float, float] | None = None,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Add an OBJ mesh object to the MuJoCo spec.

        Args:
            spec: MuJoCo spec to add the object to.
            object_count: Unique identifier for the object instance.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Scale factors for x, y, z dimensions.
            name: Path to the ``.obj`` file.
            rgba: Optional color override used only when the OBJ has no texture;
                defaults to :attr:`DEFAULT_RGBA`.
            movable: Whether the object gets a free joint so it can be grasped.
            **kwargs: Ignored; accepted for interface compatibility.

        Raises:
            FileNotFoundError: If the OBJ file cannot be found.
        """
        obj_path = self._resolve_path(name)
        if obj_path is None:
            raise FileNotFoundError(f"OBJ object {name!r} not found.")
        obj_name = f"{obj_path.stem}_{object_count}"

        # Load through trimesh to (a) re-export a clean, triangulated OBJ that
        # MuJoCo loads reliably regardless of the source's MTL/face layout, and
        # (b) extract the base-color texture, which MuJoCo cannot read from MTL.
        loaded = trimesh.load(str(obj_path), force="mesh")
        bbox_center = loaded.bounding_box.centroid

        cache_obj = self.cache_dir / f"{obj_name}.obj"
        loaded.export(str(cache_obj))

        texture_file = YCBObjectBuilder._extract_texture(
            loaded, self.cache_dir / f"{obj_name}_texture.png"
        )

        # STL/OBJ files often place the mesh origin away from the geometry
        # center (CAD origin). MuJoCo rotates about the mesh frame origin, so an
        # off-center origin makes init rotations pivot the object in an arc and
        # spreads the learned model into duplicate poses. ``refpos`` maps the
        # bounding-box center to the body origin so rotations pivot about the
        # geometry center.
        mesh = spec.add_mesh()
        mesh.name = obj_name
        mesh.file = str(cache_obj)
        mesh.scale = scale
        mesh.refpos = tuple(float(c) for c in bbox_center)

        material_name = None
        if texture_file is not None:
            material_name = YCBObjectBuilder._add_texture_and_material(
                spec, obj_name, texture_file
            )

        body = spec.worldbody.add_body()
        body.name = f"{obj_name}_body"
        body.pos = position
        body.quat = quaternion_to_list(rotation)

        geom = body.add_geom()
        geom.name = obj_name
        geom.type = mjtGeom.mjGEOM_MESH
        geom.meshname = obj_name
        if material_name is not None:
            geom.material = material_name
        else:
            geom.rgba = rgba if rgba is not None else self.DEFAULT_RGBA

        if movable:
            self._make_movable(body)


ROBOT_PREFIX = "robot:"


class RobotDescriptionBuilder(ObjectBuilderBase):
    """Builder for robots from the ``robot_descriptions`` package.

    Objects whose name starts with ``robot:`` (e.g. ``"robot:ur5e"``) are
    resolved to an MJCF file via the ``robot_descriptions`` package and loaded
    into the spec using ``spec.from_file``, which preserves the full kinematic
    tree (joints, actuators, etc.).
    """

    def is_object(self, name: str | Path) -> bool:
        return isinstance(name, str) and name.startswith(ROBOT_PREFIX)

    def _resolve_mjcf_path(self, name: str) -> Path:
        """Resolve a ``robot:<name>`` string to an MJCF file path.

        Args:
            name: Robot identifier, e.g. ``"robot:ur5e"``.

        Returns:
            Path to the MJCF XML file.

        Raises:
            ValueError: If the robot description module is not found.
        """
        robot_name = name[len(ROBOT_PREFIX) :]
        module_name = f"robot_descriptions.{robot_name}_mj_description"
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            raise ValueError(
                f"Robot description not found for {robot_name!r}. "
                f"Expected module {module_name} from the robot_descriptions "
                f"package."
            ) from e
        return Path(mod.MJCF_PATH)

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,  # noqa: ARG002
        position: VectorXYZ,  # noqa: ARG002
        rotation: QuaternionWXYZ,  # noqa: ARG002
        scale: VectorXYZ,  # noqa: ARG002
        name: str | Path,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Load a robot MJCF into the spec.

        This uses ``spec.from_file`` to load the full robot model, preserving
        its kinematic tree, joints, and actuators.  Unlike other builders, the
        robot replaces the spec contents rather than being appended as a child
        body — call this **before** adding other objects to the scene.

        Position, rotation, and scale are currently ignored because the robot's
        placement comes from its MJCF file.  They can be overridden later via
        the compiled model's ``body`` API.
        """
        mjcf_path = self._resolve_mjcf_path(str(name))
        spec.from_file(str(mjcf_path))

        # Remove keyframes — their qpos sizes are for the original model and
        # become invalid once additional bodies (e.g. agents) are added.
        for key in list(spec.key):
            key.delete()


class CustomObjectBuilder(ObjectBuilderBase):
    """Builder for custom objects loaded from a configured data directory.

    Each object's files live in a directory under ``data_path`` named after the
    object type, containing ``textured.obj``, ``texture_map.png``, and an
    optional ``metadata.json``. Because MuJoCo cannot read the texture
    referenced by the ``.obj`` file directly, the texture is loaded separately
    and bound to the mesh via a material. Mesh and texture assets are added to
    the spec only once per object type.
    """

    def __init__(self, data_path: Path | None = None) -> None:
        self._data_path = data_path
        self._loaded_types: set[str] = set()

    def is_object(self, name: str | Path) -> bool:
        """Check whether *name* resolves to a custom object directory.

        Args:
            name: Object name to check.

        Returns:
            ``True`` if a directory for *name* exists under the data path.
        """
        if self._data_path is None or not isinstance(name, (str, Path)):
            return False
        return (self._data_path / str(name)).is_dir()

    def add_to_spec(
        self,
        spec: MjSpec,
        object_count: int,
        position: VectorXYZ,
        rotation: QuaternionWXYZ,
        scale: VectorXYZ,
        name: str | Path,
        *,
        movable: bool = False,
        **kwargs,  # noqa: ARG002
    ) -> None:
        """Add a custom object loaded from the data path to the scene.

        Args:
            spec: The MuJoCo spec to add the object to.
            object_count: Running object index used to build a unique name.
            position: Initial position of the object.
            rotation: Initial orientation of the object.
            scale: Initial scale; only ``(1.0, 1.0, 1.0)`` is supported.
            name: Object type, determining the directory to load from.
            movable: Custom objects cannot be grasped; must be ``False``.
            **kwargs: Ignored extra keyword arguments.

        Raises:
            UnknownObjectType: If *movable* is requested; custom objects
                cannot be grasped.
            NotImplementedError: If a non-identity scale is requested.
        """
        object_type = str(name)
        if movable:
            raise UnknownObjectType(f"Unknown graspable object: {name}")
        if scale != (1.0, 1.0, 1.0):
            # TODO: In order to support this, we need to update the
            #  object loading code to set the scale on the "mesh" object,
            #  which also means we need to track loaded objects with the
            #  scale included.
            raise NotImplementedError(
                "Custom objects do not currently support "
                "'scale' other than (1.0, 1.0, 1.0)."
            )

        if object_type not in self._loaded_types:
            self._load_custom_object(spec, object_type)

        spec.worldbody.add_geom(
            name=f"{object_type}_{object_count}",
            type=mjtGeom.mjGEOM_MESH,
            meshname=f"{object_type}_mesh",
            material=f"{object_type}_mat",
            pos=position,
            quat=rotation,
        )

    def _load_custom_object(self, spec: MjSpec, object_type: str) -> None:
        """Load a custom object's mesh, texture, and material into the spec.

        This is done only once per custom object type.

        Args:
            spec: The MuJoCo spec to load the assets into.
            object_type: The object type / directory name to load.

        Raises:
            DataPathNotConfigured: If no data path is configured.
            UnknownObjectType: If the object_type directory is missing.
            MissingObjectTexture: If the texture map is missing.
            MissingObjectModel: If the object model is missing.
        """
        if not self._data_path:
            raise DataPathNotConfigured(
                "Cannot load custom objects in simulator, "
                "'data_path' is not configured."
            )
        path = self._data_path / object_type
        texture_path = path / "texture_map.png"
        model_path = path / "textured.obj"

        if not path.exists():
            raise UnknownObjectType(f"Unknown object type: {object_type}")
        if not texture_path.exists():
            raise MissingObjectTexture(
                f"The {object_type} is missing 'texture_map.png'."
            )
        if not model_path.exists():
            raise MissingObjectModel(f"The {object_type} is missing 'textured.obj'.")

        # MuJoCo doesn't seem to be able to load the referenced texture from
        # the 'textured.obj' file directly, so we load the texture separately
        # and create a material for it that we can add to the mesh.
        spec.add_texture(
            name=f"{object_type}_tex",
            type=mjtTexture.mjTEXTURE_2D,
            file=str(texture_path),
        )
        mat = spec.add_material(name=f"{object_type}_mat")
        mat.textures[mjtTextureRole.mjTEXROLE_RGB] = f"{object_type}_tex"

        metadata_path = path / "metadata.json"
        if metadata_path.exists():
            metadata = load_object_metadata(metadata_path, object_type)
        else:
            metadata = ObjectMetadata()

        spec.add_mesh(
            name=f"{object_type}_mesh",
            file=str(model_path),
            refquat=metadata.refquat,
            refpos=metadata.refpos,
        )

        self._loaded_types.add(object_type)


class ObjectBuilderFactory:
    """Selects the object builder that can handle a given object name.

    Builders are constructed lazily on first use so that unused builders are
    never instantiated. The dispatch order mirrors the simulator's historical
    behaviour: MuJoCo primitives, Habitat primitives, STL meshes, OBJ meshes,
    then YCB objects (only available when a data path is configured).
    """

    def __init__(self, data_path: Path | None = None) -> None:
        self._data_path = data_path
        self._builders: list[ObjectBuilderBase] | None = None
        self._custom_builder: CustomObjectBuilder | None = None

    @property
    def builders(self) -> list[ObjectBuilderBase]:
        """The available object builders, constructed on first access."""
        if self._builders is None:
            builders: list[ObjectBuilderBase] = [
                PrimitiveObjectBuilder(),
                HabitatPrimitiveObjectBuilder(),
                STLObjectBuilder(self._data_path),
                OBJObjectBuilder(self._data_path),
            ]
            if self._data_path is not None:
                builders.append(YCBObjectBuilder(self._data_path))
            self._builders = builders
        return self._builders

    def builder_for(self, name: str | Path) -> ObjectBuilderBase:
        """Return the builder that handles *name*.

        Falls back to the custom-object builder (which loads meshes from
        the configured data path) when no specialised builder recognises
        *name*.

        Args:
            name: Object name or path to dispatch.

        Returns:
            The matching specialised builder, or the custom-object builder.
        """
        for builder in self.builders:
            if builder.is_object(name):
                return builder
        return self.custom_builder

    @property
    def custom_builder(self) -> CustomObjectBuilder:
        """The fallback builder for custom objects loaded from disk."""
        if self._custom_builder is None:
            self._custom_builder = CustomObjectBuilder(self._data_path)
        return self._custom_builder

    def reset(self) -> None:
        """Discard cached builders so they are rebuilt against a fresh spec.

        Custom object builders track which mesh/texture assets have been
        added to the spec; that state must be cleared whenever the spec is
        recreated (e.g. by ``remove_all_objects``).
        """
        self._builders = None
        self._custom_builder = None
