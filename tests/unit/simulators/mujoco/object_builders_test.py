# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Tests for the MuJoCo object builders.

Covers the pure-logic surfaces that don't require mesh conversion or
rendering:
- :class:`PrimitiveObjectBuilder` name recognition and spec building.
- :class:`YCBObjectBuilder` short-name resolution against a meshes directory.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from mujoco import MjSpec

from tbp.monty.geometry import Rotation
from tbp.monty.simulators.mujoco.object_builders import (
    CustomObjectBuilder,
    DataPathNotConfigured,
    HabitatPrimitiveObjectBuilder,
    ObjectBuilderFactory,
    OBJObjectBuilder,
    PrimitiveObjectBuilder,
    STLObjectBuilder,
    UnknownObjectType,
    YCBObjectBuilder,
)


class PrimitiveObjectBuilderTest(unittest.TestCase):
    def setUp(self):
        self.builder = PrimitiveObjectBuilder()

    def test_is_object_recognises_primitives(self):
        self.assertTrue(self.builder.is_object("sphere"))
        self.assertTrue(self.builder.is_object("box"))
        self.assertTrue(self.builder.is_object("cylinder"))

    def test_is_object_rejects_non_primitives(self):
        self.assertFalse(self.builder.is_object("mug"))
        self.assertFalse(self.builder.is_object("025_mug"))

    def test_is_object_rejects_non_string(self):
        self.assertFalse(self.builder.is_object(Path("sphere")))

    def test_add_to_spec_adds_named_geom(self):
        spec = MjSpec()
        self.builder.add_to_spec(
            spec,
            object_count=3,
            position=(0.1, 0.2, 0.3),
            rotation=(1.0, 0.0, 0.0, 0.0),
            scale=(0.05, 0.05, 0.05),
            name="sphere",
        )
        geom_names = [g.name for g in spec.worldbody.geoms]
        self.assertIn("sphere_3", geom_names)

    def test_add_to_spec_applies_habitat_orientation_correction(self):
        # Primitives get a -90 degree X correction for Habitat parity.
        spec = MjSpec()
        rotation = (0.9239, 0.3827, 0.0, 0.0)
        self.builder.add_to_spec(
            spec, 0, (0.0, 0.0, 0.0), rotation, (0.05, 0.05, 0.05), "box"
        )
        geom = {g.name: g for g in spec.worldbody.geoms}["box_0"]
        correction = Rotation.from_euler("x", -90, degrees=True)
        expected = (Rotation.from_quat(rotation) * correction).as_quat()
        np.testing.assert_allclose(list(geom.quat), expected, atol=1e-6)

    def test_add_to_spec_movable_creates_free_body(self):
        spec = MjSpec()
        self.builder.add_to_spec(
            spec,
            0,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.02, 0.02, 0.02),
            "box",
            movable=True,
        )
        self.assertIn("box_0_body", [b.name for b in spec.bodies])
        # Non-movable primitives add a bare geom (no wrapping body).
        self.assertNotIn("box_0", [g.name for g in spec.worldbody.geoms])
        model = spec.compile()
        self.assertEqual(model.njnt, 1)
        self.assertEqual(model.jnt_type[0], mujoco.mjtJoint.mjJNT_FREE)

    def test_add_to_spec_unknown_primitive_raises(self):
        spec = MjSpec()
        with self.assertRaises(ValueError):
            self.builder.add_to_spec(
                spec,
                object_count=0,
                position=(0.0, 0.0, 0.0),
                rotation=(1.0, 0.0, 0.0, 0.0),
                scale=(0.05, 0.05, 0.05),
                name="not_a_primitive",
            )


class YCBObjectBuilderResolveNameTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        ycb_path = Path(self._tmp.name)
        meshes = ycb_path / "meshes"
        # YCB-style prefixed directory names.
        for d in ("025_mug", "065-c_cups", "003_cracker_box"):
            (meshes / d).mkdir(parents=True)
        self.builder = YCBObjectBuilder(ycb_path)

    def tearDown(self):
        self._tmp.cleanup()

    def test_resolves_short_name_with_underscore_prefix(self):
        self.assertEqual(self.builder._resolve_name("mug"), "025_mug")

    def test_resolves_short_name_with_dash_prefix(self):
        self.assertEqual(self.builder._resolve_name("cups"), "065-c_cups")

    def test_resolves_exact_directory_name(self):
        self.assertEqual(
            self.builder._resolve_name("003_cracker_box"), "003_cracker_box"
        )

    def test_unknown_name_returns_none(self):
        self.assertIsNone(self.builder._resolve_name("banana"))

    def test_is_object_matches_resolution(self):
        self.assertTrue(self.builder.is_object("mug"))
        self.assertTrue(self.builder.is_object("cups"))
        self.assertFalse(self.builder.is_object("banana"))
        self.assertFalse(self.builder.is_object(Path("mug")))

    def test_resolution_is_cached(self):
        self.assertEqual(self.builder._resolve_name("mug"), "025_mug")
        self.assertIn("mug", self.builder._name_cache)
        self.assertEqual(self.builder._name_cache["mug"], "025_mug")


class YCBObjectBuilderMissingMeshesTest(unittest.TestCase):
    def test_missing_meshes_dir_resolves_to_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            builder = YCBObjectBuilder(Path(tmp))
            self.assertIsNone(builder._resolve_name("mug"))
            self.assertFalse(builder.is_object("mug"))


class STLObjectBuilderTest(unittest.TestCase):
    def _make_stl(self, tmp):
        path = Path(tmp) / "widget.stl"
        trimesh.creation.box(extents=(0.03, 0.02, 0.01)).export(path)
        return path

    def test_is_object_recognises_stl_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_stl(tmp)
            builder = STLObjectBuilder()
            self.assertTrue(builder.is_object(str(path)))
            self.assertFalse(builder.is_object("sphere"))
            self.assertFalse(builder.is_object(str(Path(tmp) / "missing.stl")))

    def test_add_to_spec_adds_body_and_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_stl(tmp)
            spec = MjSpec()
            STLObjectBuilder().add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                str(path),
            )
            self.assertIn("widget_0_body", [b.name for b in spec.bodies])
            model = spec.compile()
            self.assertGreaterEqual(model.ngeom, 1)

    def test_add_to_spec_movable_adds_free_joint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_stl(tmp)
            spec = MjSpec()
            STLObjectBuilder().add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                str(path),
                movable=True,
            )
            model = spec.compile()
            self.assertEqual(model.njnt, 1)
            self.assertEqual(model.jnt_type[0], mujoco.mjtJoint.mjJNT_FREE)


class OBJObjectBuilderTest(unittest.TestCase):
    def _make_obj(self, tmp):
        path = Path(tmp) / "widget.obj"
        trimesh.creation.box(extents=(0.03, 0.02, 0.01)).export(path)
        return path

    def test_is_object_recognises_obj_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_obj(tmp)
            builder = OBJObjectBuilder()
            self.assertTrue(builder.is_object(str(path)))
            self.assertFalse(builder.is_object("box"))

    def test_add_to_spec_adds_body_and_compiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self._make_obj(tmp)
            spec = MjSpec()
            OBJObjectBuilder().add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                str(path),
            )
            self.assertIn("widget_0_body", [b.name for b in spec.bodies])
            model = spec.compile()
            self.assertGreaterEqual(model.ngeom, 1)


class HabitatPrimitiveObjectBuilderTest(unittest.TestCase):
    def setUp(self):
        self.builder = HabitatPrimitiveObjectBuilder()

    def test_is_object_recognises_habitat_names(self):
        self.assertTrue(self.builder.is_object("cubeSolid"))
        self.assertTrue(self.builder.is_object("capsule3DSolid"))
        # MuJoCo primitive names and meshes are not Habitat primitives.
        self.assertFalse(self.builder.is_object("box"))
        self.assertFalse(self.builder.is_object("mug"))

    def test_add_to_spec_applies_habitat_scaling(self):
        spec = MjSpec()
        self.builder.add_to_spec(
            spec,
            0,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            "cubeSolid",
        )
        geoms = {g.name: g for g in spec.worldbody.geoms}
        self.assertIn("cubeSolid_0", geoms)
        # Habitat primitives are scaled down by 0.1.
        np.testing.assert_allclose(list(geoms["cubeSolid_0"].size[:3]), (0.1, 0.1, 0.1))

    def test_add_to_spec_movable_creates_free_body(self):
        spec = MjSpec()
        self.builder.add_to_spec(
            spec,
            0,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            "cubeSolid",
            movable=True,
        )
        self.assertIn("cubeSolid_0_body", [b.name for b in spec.bodies])
        model = spec.compile()
        self.assertEqual(model.njnt, 1)
        self.assertEqual(model.jnt_type[0], mujoco.mjtJoint.mjJNT_FREE)


class ObjectBuilderFactoryTest(unittest.TestCase):
    def test_dispatches_primitive_and_habitat(self):
        factory = ObjectBuilderFactory()
        self.assertIsInstance(factory.builder_for("box"), PrimitiveObjectBuilder)
        self.assertIsInstance(
            factory.builder_for("cubeSolid"), HabitatPrimitiveObjectBuilder
        )

    def test_unknown_name_falls_back_to_custom_builder(self):
        factory = ObjectBuilderFactory()
        self.assertIs(factory.builder_for("mug"), factory.custom_builder)

    def test_ycb_builder_requires_data_path(self):
        # Without a data path there is no YCB builder in the chain.
        no_data = ObjectBuilderFactory()
        self.assertFalse(any(isinstance(b, YCBObjectBuilder) for b in no_data.builders))
        with tempfile.TemporaryDirectory() as tmp:
            with_data = ObjectBuilderFactory(Path(tmp))
            self.assertTrue(
                any(isinstance(b, YCBObjectBuilder) for b in with_data.builders)
            )

    def test_builders_are_cached(self):
        factory = ObjectBuilderFactory()
        self.assertIs(factory.builders, factory.builders)


CUSTOM_OBJECT_DATA_PATH = (
    Path(__file__).parents[2] / "resources" / "test_custom_objects"
)


class CustomObjectBuilderTest(unittest.TestCase):
    def test_is_object_detects_directory(self):
        builder = CustomObjectBuilder(CUSTOM_OBJECT_DATA_PATH)
        self.assertTrue(builder.is_object("valid_object"))
        self.assertFalse(builder.is_object("invalid_object"))

    def test_is_object_false_without_data_path(self):
        self.assertFalse(CustomObjectBuilder().is_object("valid_object"))

    def test_no_data_path_raises(self):
        spec = MjSpec()
        with self.assertRaises(DataPathNotConfigured):
            CustomObjectBuilder().add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                "valid_object",
            )

    def test_missing_object_raises(self):
        spec = MjSpec()
        builder = CustomObjectBuilder(CUSTOM_OBJECT_DATA_PATH)
        with self.assertRaises(UnknownObjectType):
            builder.add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                "invalid_object",
            )

    def test_non_identity_scale_raises(self):
        spec = MjSpec()
        builder = CustomObjectBuilder(CUSTOM_OBJECT_DATA_PATH)
        with self.assertRaises(NotImplementedError):
            builder.add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (2.0, 2.0, 2.0),
                "valid_object",
            )

    def test_movable_raises(self):
        # Custom objects cannot be grasped, so requesting one fails fast
        # without mutating the spec.
        spec = MjSpec()
        builder = CustomObjectBuilder(CUSTOM_OBJECT_DATA_PATH)
        with self.assertRaises(UnknownObjectType):
            builder.add_to_spec(
                spec,
                0,
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                "valid_object",
                movable=True,
            )

    def test_valid_object_loads_assets_once(self):
        spec = MjSpec()
        builder = CustomObjectBuilder(CUSTOM_OBJECT_DATA_PATH)
        builder.add_to_spec(
            spec,
            0,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            "valid_object",
        )
        builder.add_to_spec(
            spec,
            1,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            "valid_object",
        )
        model = spec.compile()
        # Two geoms reference a single shared mesh/texture.
        self.assertEqual(model.nmesh, 1)
        self.assertEqual(model.ntex, 1)


if __name__ == "__main__":
    unittest.main()
