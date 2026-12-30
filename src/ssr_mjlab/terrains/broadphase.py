"""Spatially restrict MuJoCo Warp NXN broadphase search on static SSR terrain."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
import gc
from threading import Lock
from unittest.mock import patch

import mujoco_warp as mjwarp
import numpy as np
import warp as wp
from mujoco_warp._src import collision_driver

_CAPTURE_LOCK = Lock()


@contextmanager
def _suspend_gc():
    """Temporarily disable Python GC around CUDA graph capture."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@wp.struct
class _Candidates:
    capacity: int
    count: wp.array[int]
    geoms: wp.array[wp.vec2i]
    ids: wp.array[wp.vec2i]
    worlds: wp.array[int]


@wp.struct
class _Geometry:
    types: wp.array[int]
    aabb: wp.array3d[wp.vec3]
    rbound: wp.array2d[float]
    margin: wp.array2d[float]
    gap: wp.array2d[float]
    pair_margin: wp.array2d[float]
    pair_gap: wp.array2d[float]
    xpos: wp.array2d[wp.vec3]
    xmat: wp.array2d[wp.mat33]


@cache
def _search_kernel(filters):
    pair_passes = collision_driver._broadphase_filter(filters, 1, 1, 1, 1, 1, 1)

    @wp.func
    def emit(
        world: int,
        pair: wp.vec2i,
        ids: wp.vec2i,
        geom: _Geometry,
        out: _Candidates,
    ):
        if ids[1] >= 0 or wp.static(pair_passes)(
            geom.aabb,
            geom.rbound,
            geom.margin,
            geom.gap,
            geom.pair_margin,
            geom.pair_gap,
            geom.xpos,
            geom.xmat,
            pair[0],
            pair[1],
            ids[0],
            world,
        ):
            collision_driver._add_geom_pair(
                out.capacity,
                pair[0],
                pair[1],
                geom.types[pair[0]],
                geom.types[pair[1]],
                world,
                ids,
                out.count,
                out.geoms,
                out.ids,
                out.worlds,
            )

    @wp.kernel(enable_backward=False)
    def search(
        geom: _Geometry,
        out: _Candidates,
        bvh: wp.uint64,
        static_geoms: wp.array[int],
        moving_geoms: wp.array[int],
        pair_order: wp.array2d[wp.int8],
        global_geoms: wp.array[wp.vec2i],
        global_ids: wp.array[wp.vec2i],
        changed: wp.array[bool],
        reuse: bool,
    ):
        world, row = wp.tid()
        if reuse and not changed[world]:
            return
        if row < global_geoms.shape[0]:
            emit(world, global_geoms[row], global_ids[row], geom, out)
            return

        row -= global_geoms.shape[0]
        moving_geom = moving_geoms[row]
        center = geom.xpos[world, moving_geom]
        radius = geom.rbound[0, moving_geom]
        radius += wp.abs(geom.margin[0, moving_geom] + geom.gap[0, moving_geom])
        extent = wp.vec3(radius + 1.0e-3)
        query = wp.bvh_query_aabb(bvh, center - extent, center + extent)
        static_row = int(0)
        while wp.bvh_query_next(query, static_row):
            order = pair_order[row, static_row]
            if order != wp.int8(0):
                static_geom = static_geoms[static_row]
                pair = wp.vec2i(static_geom, moving_geom)
                if order == wp.int8(2):
                    pair = wp.vec2i(moving_geom, static_geom)
                emit(world, pair, wp.vec2i(-1, -1), geom, out)

    return search


@wp.kernel(enable_backward=False)
def _changed_pose(
    before: wp.array2d[float],
    after: wp.array2d[float],
    count: wp.array[int],
    capacity: int,
    changed: wp.array[bool],
):
    world = wp.tid()
    dirty = count[0] > capacity
    for joint in range(before.shape[1]):
        dirty = dirty or before[world, joint] != after[world, joint]
    changed[world] = dirty


@wp.kernel(enable_backward=False)
def _reuse_pairs(
    previous: _Candidates, out: _Candidates, changed: wp.array[bool]
):
    row = wp.tid()
    count = previous.count[0]
    if count <= 0 or count > previous.capacity or row >= count:
        return
    world = previous.worlds[row]
    if world < 0 or world >= changed.shape[0]:
        return
    if not changed[world]:
        target = wp.atomic_add(out.count, 0, 1)
        if target >= out.capacity:
            return
        out.geoms[target] = previous.geoms[row]
        out.ids[target] = previous.ids[row]
        out.worlds[target] = world


class TerrainBroadphase:
    """BVH-accelerated static/moving NXN broadphase for large-scale SSR terrain training."""

    @classmethod
    def install(cls, sim, *, min_pairs: int = 10_000):
        m = sim.wp_model
        fixed_fields = (
            "geom_dataid",
            "geom_aabb",
            "geom_rbound",
            "geom_margin",
            "geom_gap",
            "geom_pos",
            "geom_quat",
            "body_pos",
            "body_quat",
            "pair_margin",
            "pair_gap",
        )
        if (
            not sim.use_cuda_graph
            or not sim.wp_device.is_cuda
            or m.opt.broadphase != mjwarp.BroadphaseType.NXN
            or not m.opt.broadphase_filter & mjwarp.BroadphaseFilter.SPHERE
            or m.opt.enableflags & mjwarp.EnableBit.SLEEP
            or sim.mj_model.nmocap
            or not m.opt.run_collision_detection
            or sim.wp_data.naconmax == 0
            or m.nxn_geom_pair_filtered.shape[0] < min_pairs
            or any(getattr(m, name).shape[0] != 1 for name in fixed_fields)
        ):
            return None
        with wp.ScopedDevice(sim.wp_device):
            broadphase = cls(sim)
            broadphase._capture_graphs()
        return broadphase

    def __init__(self, sim):
        self.sim = sim
        m, native = sim.wp_model, sim.mj_model
        pairs = m.nxn_geom_pair_filtered.numpy()
        ids = m.nxn_pairid_filtered.numpy()
        static = native.body_weldid[native.geom_bodyid] == 0
        radii = native.geom_rbound
        left_static = static[pairs[:, 0]]
        local = (left_static != static[pairs[:, 1]]) & (radii[pairs] > 0).all(axis=1)
        local &= (ids == -1).all(axis=1)
        static_side = (~left_static[local]).astype(int)
        local_pairs = pairs[local]
        rows = np.arange(len(local_pairs))
        fixed, fixed_rows = np.unique(
            local_pairs[rows, static_side], return_inverse=True
        )
        moving, moving_rows = np.unique(
            local_pairs[rows, 1 - static_side], return_inverse=True
        )
        pair_order = np.zeros((len(moving), len(fixed)), dtype=np.int8)
        pair_order[moving_rows, fixed_rows] = 1 + static_side
        centers = sim.mj_data.geom_xpos[fixed]
        extent = (
            radii[fixed]
            + np.abs(native.geom_margin[fixed] + native.geom_gap[fixed])
            + 1.0e-3
        )
        self._bounds_lo = wp.array(centers - extent[:, None], dtype=wp.vec3)
        self._bounds_hi = wp.array(centers + extent[:, None], dtype=wp.vec3)
        self._bvh = wp.Bvh(self._bounds_lo, self._bounds_hi)
        self._fixed = wp.array(fixed, dtype=int)
        self._moving = wp.array(moving, dtype=int)
        self._pair_order = wp.array(pair_order, dtype=wp.int8)
        self._global_pairs = wp.array(pairs[~local], dtype=wp.vec2i)
        self._global_ids = wp.array(ids[~local], dtype=wp.vec2i)
        self._search = _search_kernel(int(m.opt.broadphase_filter))
        self._previous_count = wp.zeros(1, dtype=int)
        self._previous_pose = wp.zeros_like(sim.wp_data.qpos)
        naconmax = int(sim.wp_data.naconmax)
        self._previous_geoms = wp.zeros(naconmax, dtype=wp.vec2i)
        self._previous_ids = wp.zeros(naconmax, dtype=wp.vec2i)
        self._previous_worlds = wp.zeros(naconmax, dtype=int)
        self._previous = _Candidates()
        self._previous.capacity = naconmax
        self._previous.count = self._previous_count
        self._previous.geoms = self._previous_geoms
        self._previous.ids = self._previous_ids
        self._previous.worlds = self._previous_worlds
        self._has_saved = False
        self._changed = wp.empty(sim.num_envs, dtype=bool)

    def _broadphase(self, m, d, ctx, _awake_prev, *, save=False, reuse=False):
        geom = _Geometry()
        geom.types = m.geom_type
        geom.aabb = m.geom_aabb
        geom.rbound = m.geom_rbound
        geom.margin = m.geom_margin
        geom.gap = m.geom_gap
        geom.pair_margin = m.pair_margin
        geom.pair_gap = m.pair_gap
        geom.xpos = d.geom_xpos
        geom.xmat = d.geom_xmat
        out = _Candidates()
        out.capacity = d.naconmax
        out.count = d.ncollision
        out.geoms = ctx.collision_pair
        out.ids = ctx.collision_pairid
        out.worlds = ctx.collision_worldid
        if reuse:
            wp.launch(
                _changed_pose,
                dim=d.nworld,
                inputs=[
                    self._previous_pose,
                    d.qpos,
                    self._previous_count,
                    d.naconmax,
                ],
                outputs=[self._changed],
            )
            wp.launch(
                _reuse_pairs,
                dim=d.naconmax,
                inputs=[self._previous, out, self._changed],
            )
        wp.launch(
            self._search,
            dim=(d.nworld, len(self._moving) + len(self._global_pairs)),
            inputs=[
                geom,
                out,
                self._bvh.id,
                self._fixed,
                self._moving,
                self._pair_order,
                self._global_pairs,
                self._global_ids,
                self._changed,
                reuse,
            ],
        )
        if save:
            wp.copy(self._previous_count, d.ncollision)
            wp.copy(self._previous_pose, d.qpos)
            wp.copy(self._previous_geoms, ctx.collision_pair)
            wp.copy(self._previous_ids, ctx.collision_pairid)
            wp.copy(self._previous_worlds, ctx.collision_worldid)

    def _capture_graphs(self):
        sim = self.sim
        with _CAPTURE_LOCK:
            original = collision_driver.nxn_broadphase

            def capture(operation, *, save=False, reuse=False):
                def search(model, data, context, awake_prev):
                    if model is sim.wp_model and data is sim.wp_data:
                        self._broadphase(
                            model, data, context, awake_prev, save=save, reuse=reuse
                        )
                    else:
                        original(model, data, context, awake_prev)

                with patch.object(collision_driver, "nxn_broadphase", search):
                    with _suspend_gc(), wp.ScopedCapture() as capture_graph:
                        operation(sim.wp_model, sim.wp_data)
                return capture_graph.graph

            step_graph = capture(mjwarp.step)
            forward_graph = capture(mjwarp.forward, save=True)
            self._reset_forward_graph = capture(mjwarp.forward, reuse=True)
            with _suspend_gc(), wp.ScopedCapture() as kin_capture:
                mjwarp.kinematics(sim.wp_model, sim.wp_data)
                mjwarp.com_pos(sim.wp_model, sim.wp_data)
                mjwarp.com_vel(sim.wp_model, sim.wp_data)
            self._kinematics_graph = kin_capture.graph
            sim.step_graph = step_graph
            sim.forward_graph = forward_graph
        self._saved_forward_graph = sim.forward_graph

    def forward_kinematics(self) -> None:
        """Refresh xpos/xquat/site_xpos/site_xmat/subtree_com/cvel without running collision or solver."""
        sim = self.sim
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and self._kinematics_graph is not None:
                wp.capture_launch(self._kinematics_graph)
            else:
                mjwarp.kinematics(sim.wp_model, sim.wp_data)
                mjwarp.com_pos(sim.wp_model, sim.wp_data)
                mjwarp.com_vel(sim.wp_model, sim.wp_data)
        sim._notify_data_changed()

    def forward_full(self):
        self.sim.forward()
        self._has_saved = True

    def forward_after_reset(self):
        sim = self.sim
        if (
            not self._has_saved
            or not sim.use_cuda_graph
            or sim.forward_graph is not self._saved_forward_graph
        ):
            sim.forward()
            self._has_saved = True
            return
        with wp.ScopedDevice(sim.wp_device):
            wp.capture_launch(self._reset_forward_graph)
        sim._notify_data_changed()
