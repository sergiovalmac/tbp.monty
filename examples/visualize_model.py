#!/usr/bin/env python
# Copyright 2026 Thousand Brains Project
# Copyright (c) Microsoft Corporation.
#
# Copyright may exist in Contributors' modifications
# and/or contributions to the work.
#
# Use of this source code is governed by the MIT
# license that can be found in the LICENSE file or at
# https://opensource.org/licenses/MIT.
"""Visualize a trained Monty object model (the internal 3D graph).

Loads a saved ``model.pt`` and renders one object's learned graph with
:func:`tbp.monty.frameworks.utils.plot_utils_dev.plot_graph`.

The ``--model`` argument accepts any of:
  - a path to a ``model.pt`` file,
  - a ``.../pretrained`` directory (containing ``model.pt``),
  - a run directory (containing ``pretrained/`` or numeric epoch folders),
  - a bare run name, resolved under the default results directories.

The optional ``--original`` argument points to the object's original 3D mesh
(``.obj``/``.stl``/...). When given, the learned graph and the original mesh are
plotted side-by-side with synchronized cameras: rotating or zooming one view
applies the same change of pose to the other so they stay aligned.

Two rendering backends are available via ``--backend``:
  - ``matplotlib`` (default): CPU rendering. Dense meshes are decimated to
    ``--max-faces`` triangles for smoother rotation (``--max-faces 0`` = full).
  - ``pyvista``: GPU (VTK/OpenGL) rendering. Handles full-resolution meshes in
    real time; ``--max-faces`` is ignored.

Usage:
    # list available LMs / objects / sensors in a model
    python examples/visualize_model.py \
        --model supervised_pre_training_robot_dist_agent_3 --list

    # plot a specific object's graph
    python examples/visualize_model.py \
        --model supervised_pre_training_robot_dist_agent_3 --object mug

    # full path, with edges + surface, saved to a file
    python examples/visualize_model.py \
        --model ~/tbp/results/.../pretrained/model.pt \
        --object banana --show-edges --show-trisurf --save banana_model.png

    # learned graph next to the original mesh, with synced rotation (GPU viewer)
    python examples/visualize_model.py --backend pyvista \
        --model results/.../pretrained_good_01/rs.mujoco.simulator:ad \
        --original data/mujoco/objects/my_object.obj
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from tbp.monty.frameworks.utils.plot_utils_dev import plot_graph

# Bases under which a bare run name is searched (each may also have /pretrained).
DEFAULT_BASES = [
    Path("~/tbp/results/monty/projects/monty_runs").expanduser(),
    Path("~/tbp/results/monty/pretrained_models").expanduser(),
]


def _find_model_pt(directory: Path) -> Path | None:
    """Return the model.pt to use from a directory, or None if not found.

    Returns:
        Path to the model file, or ``None`` when the directory has none.
    """
    if (directory / "model.pt").is_file():
        return directory / "model.pt"
    if (directory / "pretrained" / "model.pt").is_file():
        return directory / "pretrained" / "model.pt"
    # Fall back to the highest-numbered epoch folder.
    epochs = sorted(
        (c for c in directory.iterdir() if c.is_dir() and c.name.isdigit()),
        key=lambda c: int(c.name),
    )
    for epoch in reversed(epochs):
        if (epoch / "model.pt").is_file():
            return epoch / "model.pt"
    return None


def resolve_model_pt(arg: str) -> Path:
    """Resolve the --model argument to a concrete model.pt path.

    Returns:
        Path to the resolved ``model.pt``.

    Raises:
        FileNotFoundError: If no ``model.pt`` can be found for *arg*.
    """
    path = Path(arg).expanduser()
    if path.is_file():
        return path
    if path.is_dir():
        found = _find_model_pt(path)
        if found is not None:
            return found
    # Treat as a run name searched under the default bases.
    for base in DEFAULT_BASES:
        candidate = base / path
        if candidate.is_dir():
            found = _find_model_pt(candidate)
            if found is not None:
                return found
    raise FileNotFoundError(
        f"Could not find a 'model.pt' for --model={arg!r}. Looked at the path "
        f"directly and under {[str(b) for b in DEFAULT_BASES]}."
    )


def load_graph_memory(model_pt: Path) -> dict:
    """Return {lm_id: {object: {sensor: graph}}} from a saved model.pt."""
    state = torch.load(model_pt, weights_only=False)
    return {lm_id: lm["graph_memory"] for lm_id, lm in state["lm_dict"].items()}


def load_mesh(path: str):
    """Load an original 3D model (.obj/.stl/...) as a single triangular mesh.

    Returns:
        The loaded ``trimesh.Trimesh``.

    Raises:
        SystemExit: If the file contains no triangular mesh.
    """
    import trimesh  # noqa: PLC0415

    mesh = trimesh.load(Path(path).expanduser(), force="mesh")
    if getattr(mesh, "is_empty", False) or len(getattr(mesh, "faces", [])) == 0:
        raise SystemExit(f"No triangular mesh found in {path!r}.")
    return mesh


def _cluster_once(vertices, faces, n: int):
    """One vertex-clustering pass on an ``n`` x ``n`` x ``n`` grid.

    Returns:
        The clustered ``(vertices, faces)`` pair.
    """
    lo = vertices.min(axis=0)
    ext = vertices.max(axis=0) - lo
    ext[ext == 0] = 1e-9
    keys = np.floor((vertices - lo) / (ext / n)).astype(np.int64)
    _, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.ravel()
    counts = np.bincount(inv)
    sums = np.zeros((counts.size, 3))
    np.add.at(sums, inv, vertices)
    new_vertices = sums / counts[:, None]
    new_faces = inv[faces]
    nondegenerate = (
        (new_faces[:, 0] != new_faces[:, 1])
        & (new_faces[:, 1] != new_faces[:, 2])
        & (new_faces[:, 0] != new_faces[:, 2])
    )
    return new_vertices, new_faces[nondegenerate]


def decimate_mesh(vertices, faces, target_faces: int):
    """Reduce a mesh to roughly ``target_faces`` triangles, preserving shape.

    Uses dependency-free vertex clustering: vertices are snapped to a regular
    grid and merged, which keeps the overall surface (no holes) unlike random
    face subsampling. The grid resolution is increased until the face count is
    just under ``target_faces``.

    Args:
        vertices: ``(V, 3)`` array of vertex positions.
        faces: ``(F, 3)`` array of triangle vertex indices.
        target_faces: Desired maximum face count (<= 0 disables decimation).

    Returns:
        ``(vertices, faces)`` of the decimated mesh.
    """
    if target_faces <= 0 or len(faces) <= target_faces:
        return vertices, faces

    best = None
    for n in (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        new_vertices, new_faces = _cluster_once(vertices, faces, n)
        if best is None or len(new_faces) <= target_faces:
            best = (new_vertices, new_faces)
        if len(new_faces) >= target_faces:
            break
    return best


def plot_mesh(
    mesh,
    ax,
    show_edges: bool = False,
    alpha: float = 0.6,
    max_faces: int = 5000,
) -> None:
    """Render a triangular mesh onto an existing matplotlib 3D axes.

    The mesh's x and y axes are swapped to match the display convention used by
    :func:`plot_graph`, so the learned graph and original mesh share the same
    orientation reference.

    Args:
        mesh: A ``trimesh.Trimesh`` (vertices + faces).
        ax: The :class:`Axes3D` to draw on.
        show_edges: Whether to draw triangle edges.
        alpha: Face transparency.
        max_faces: If > 0 and the mesh has more faces, decimate it to about this
            many faces (shape-preserving) for smoother interactive rotation.
            0 renders the mesh at full resolution.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: PLC0415

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    original_faces = len(faces)
    vertices, faces = decimate_mesh(vertices, faces, max_faces)
    if len(faces) != original_faces:
        print(f"Decimated mesh: {original_faces} -> {len(faces)} faces for display")

    # Swap x and y to match plot_graph's (pos[:, 1], pos[:, 0], pos[:, 2]) order.
    tris = vertices[faces][:, :, [1, 0, 2]]
    poly = Poly3DCollection(
        tris,
        alpha=alpha,
        facecolor="tab:blue",
        edgecolor="k" if show_edges else "none",
        linewidths=0.1,
    )
    ax.add_collection3d(poly)

    # Poly3DCollection does not autoscale, so set limits from the mesh bounds.
    pts = tris.reshape(-1, 3)
    mins, maxs = pts.min(axis=0), pts.max(axis=0)
    ax.set_xlim(mins[0], maxs[0])
    ax.set_ylim(mins[1], maxs[1])
    ax.set_zlim(mins[2], maxs[2])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.set_xlabel("x", labelpad=-10)
    ax.set_ylabel("y", labelpad=-15)
    ax.set_zlabel("z", labelpad=-15)


def show_pyvista(graph, mesh, obj_name, mesh_name, show_edges, save) -> None:
    """Render the learned graph and (optional) original mesh with the GPU.

    Uses PyVista/VTK with ``link_views`` so the side-by-side cameras stay in
    sync: rotating or zooming either panel applies the same change of pose to
    the other.

    Args:
        graph: The learned object graph (``pos`` and optional ``edge_index``).
        mesh: A ``trimesh.Trimesh`` to show beside the graph, or None.
        obj_name: Title for the learned-graph panel.
        mesh_name: Title for the original-mesh panel.
        show_edges: Whether to draw graph displacement edges / mesh wireframe.
        save: If given, render off-screen and write a screenshot to this path.
    """
    import pyvista as pv  # noqa: PLC0415

    off_screen = save is not None
    ncols = 2 if mesh is not None else 1
    plotter = pv.Plotter(
        shape=(1, ncols), off_screen=off_screen, window_size=(1200, 600)
    )

    # Learned graph (left). Swap x and y to match plot_graph's convention.
    pos = np.asarray(graph.pos)[:, [1, 0, 2]]
    # Center on the bounding-box center so the shared (linked) camera frames
    # the graph and the mesh together (they live in different coordinate
    # frames but have the same physical scale).
    pos = pos - (pos.min(axis=0) + pos.max(axis=0)) / 2
    plotter.subplot(0, 0)
    plotter.add_text(f"Learned model: {obj_name}", font_size=10)
    plotter.add_points(
        pos,
        scalars=pos[:, 2],
        cmap="viridis",
        render_points_as_spheres=True,
        point_size=8.0,
        show_scalar_bar=False,
    )
    if show_edges and getattr(graph, "edge_index", None) is not None:
        edge_index = np.asarray(graph.edge_index)
        lines = np.column_stack(
            [np.full(edge_index.shape[1], 2), edge_index[0], edge_index[1]]
        ).ravel()
        plotter.add_mesh(pv.PolyData(pos, lines=lines), color="gray", line_width=1)

    # Original mesh (right).
    if mesh is not None:
        verts = np.asarray(mesh.vertices)[:, [1, 0, 2]]
        verts = verts - (verts.min(axis=0) + verts.max(axis=0)) / 2
        tri = np.asarray(mesh.faces)
        faces = np.column_stack([np.full(len(tri), 3), tri]).astype(np.int64).ravel()
        poly = pv.PolyData(verts, faces)
        plotter.subplot(0, 1)
        plotter.add_text(f"Original model: {mesh_name}", font_size=10)
        plotter.add_mesh(
            poly,
            color="lightblue",
            show_edges=show_edges,
            smooth_shading=True,
        )
        plotter.link_views()

    plotter.reset_camera()
    plotter.view_isometric()
    if save:
        plotter.screenshot(str(Path(save).expanduser()))
        print(f"Saved figure to {save}")
        plotter.close()
    else:
        plotter.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        help="model.pt path, a pretrained/run dir, or a run name.",
    )
    parser.add_argument(
        "--original",
        "-g",
        default=None,
        help="Path to the original 3D model (.obj/.stl) to plot side-by-side.",
    )
    parser.add_argument(
        "--backend",
        choices=["matplotlib", "pyvista"],
        default="matplotlib",
        help="Rendering backend (pyvista = GPU/real-time).",
    )
    parser.add_argument(
        "--max-faces",
        type=int,
        default=5000,
        help="matplotlib only: decimate the mesh to about this many faces "
        "(0 = full resolution).",
    )
    parser.add_argument(
        "--object",
        "-o",
        default=None,
        help="Object to plot (default: first available).",
    )
    parser.add_argument(
        "--lm", default=None, help="Learning-module id (default: first available)."
    )
    parser.add_argument(
        "--sensor",
        default=None,
        help="Sensor/input channel (default: first available).",
    )
    parser.add_argument(
        "--rotation",
        type=float,
        default=-80.0,
        help="Azimuth of the 3D view (matplotlib only).",
    )
    parser.add_argument("--show-edges", action="store_true", help="Draw graph edges.")
    parser.add_argument(
        "--show-trisurf",
        action="store_true",
        help="Draw a triangulated surface (matplotlib only).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available LMs/objects/sensors and exit.",
    )
    parser.add_argument(
        "--save",
        default=None,
        help="Save the figure to this path instead of showing it.",
    )
    args = parser.parse_args()

    model_pt = resolve_model_pt(args.model)
    print(f"Loading model: {model_pt}")
    memory = load_graph_memory(model_pt)

    def _pick(value, available, label):
        keys = list(available)
        if value is None:
            return keys[0]
        # Allow integer-like LM ids to match int keys.
        for key in keys:
            if str(key) == str(value):
                return key
        raise SystemExit(f"{label} {value!r} not found. Available: {keys}")

    if args.list:
        for lm_id, objects in memory.items():
            print(f"LM {lm_id}:")
            for obj, sensors in objects.items():
                print(f"    {obj}: {list(sensors.keys())}")
        return

    lm_id = _pick(args.lm, memory.keys(), "LM")
    objects = memory[lm_id]
    obj = _pick(args.object, objects.keys(), "Object")
    sensors = objects[obj]
    sensor = _pick(args.sensor, sensors.keys(), "Sensor")
    graph = sensors[sensor]

    print(f"Plotting LM={lm_id} object={obj!r} sensor={sensor!r}")

    if args.backend == "pyvista":
        mesh = None
        if args.original:
            mesh = load_mesh(args.original)
            print(
                f"Loaded original mesh: {args.original} "
                f"({len(mesh.vertices)} verts, {len(mesh.faces)} faces)"
            )
        show_pyvista(
            graph,
            mesh,
            obj_name=str(obj),
            mesh_name=Path(args.original).name if args.original else "",
            show_edges=args.show_edges,
            save=args.save,
        )
        return

    if args.original:
        import matplotlib.pyplot as plt  # noqa: PLC0415

        fig = plt.figure(figsize=(12, 6))
        ax_learned = fig.add_subplot(1, 2, 1, projection="3d")
        ax_original = fig.add_subplot(1, 2, 2, projection="3d")
        plot_graph(
            graph,
            ax=ax_learned,
            rotation=args.rotation,
            show_edges=args.show_edges,
            show_trisurf=args.show_trisurf,
        )
        ax_learned.set_title(f"Learned model: {obj}")

        mesh = load_mesh(args.original)
        print(
            f"Loaded original mesh: {args.original} "
            f"({len(mesh.vertices)} verts, {len(mesh.faces)} faces)"
        )
        plot_mesh(
            mesh,
            ax=ax_original,
            show_edges=args.show_edges,
            max_faces=args.max_faces,
        )
        ax_original.set_title(f"Original model: {Path(args.original).name}")

        # Share the camera so rotating/zooming either view applies the same
        # change of pose to the other, keeping them in sync.
        ax_original.shareview(ax_learned)
        fig.tight_layout()
    else:
        fig = plot_graph(
            graph,
            rotation=args.rotation,
            show_edges=args.show_edges,
            show_trisurf=args.show_trisurf,
        )

    if args.save:
        out = Path(args.save).expanduser()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Saved figure to {out}")
    else:
        import matplotlib.pyplot as plt  # noqa: PLC0415

        plt.show()


if __name__ == "__main__":
    sys.exit(main())
