"""PyRoKi upper-body + Inspire FTP hand IK with collision avoidance, continuity, and Viser viewer."""

from pathlib import Path
import jax
import jax.numpy as jnp
import jaxlie
import jaxls
import numpy as np
import pyroki as pk
import viser
from pyroki.collision import Box, HalfSpace, RobotCollision
from viser.extras import ViserUrdf
import yourdfpy

TARGET_LINKS = ("right_wrist_link", "left_wrist_link", "mid360_link")
# Keep the open hands above the table and baskets in the MuJoCo scene.
NEUTRAL_JOINTS = (
    ("left_shoulder_pitch_joint", -0.55),
    ("right_shoulder_pitch_joint", -0.55),
    ("left_shoulder_roll_joint", 0.25),
    ("right_shoulder_roll_joint", -0.25),
    ("left_elbow_joint", 0.35),
    ("right_elbow_joint", 0.35),
)
_INSPIRE_TAGS = ("_thumb_", "_index_", "_middle_", "_ring_", "_little_")


def is_inspire_joint(name: str) -> bool:
    """Return True if joint name belongs to an Inspire FTP hand."""
    return any(tag in name for tag in _INSPIRE_TAGS)


class InspireHandIK:
    """Jump-free 6-DOF PyRoKi fingertip IK solver for one Inspire FTP hand."""

    def __init__(self, urdf_path: Path, side: str, max_step_rad: float = 0.25):
        self.side = side
        self.max_step_rad = max_step_rad
        urdf = yourdfpy.URDF.load(str(urdf_path))
        robot = pk.Robot.from_urdf(urdf)
        self.actuated_names = list(robot.joints.actuated_names)
        self.lower = np.asarray(robot.joints.lower_limits, dtype=np.float64)
        self.upper = np.asarray(robot.joints.upper_limits, dtype=np.float64)
        self.prev_cfg = np.zeros(robot.joints.num_actuated_joints, dtype=np.float64)

        tip_links = (
            f"{side}_thumb_force_sensor_4",
            f"{side}_index_force_sensor_3",
            f"{side}_middle_force_sensor_3",
            f"{side}_ring_force_sensor_3",
            f"{side}_little_force_sensor_3",
        )
        tip_idx = jnp.array([robot.links.names.index(n) for n in tip_links], dtype=jnp.int32)
        self.default_tips = np.asarray(
            robot.forward_kinematics(jnp.zeros(robot.joints.num_actuated_joints))[tip_idx, 4:]
        )

        # Seed inside joint-limit interior so fingers do not stall on the 0.0 lower limit.
        q_mid = jnp.array(0.5 * (self.lower + self.upper), dtype=jnp.float32)
        wxyz_dummy = jnp.tile(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (5, 1))
        robot_batched = jax.tree.map(lambda x: x[None], robot)

        @jax.jit
        def _solve_hand(tip_pos: jax.Array, prev_cfg: jax.Array) -> jax.Array:
            JointVar = robot.joint_var_cls
            target_pose = jaxlie.SE3.from_rotation_and_translation(
                jaxlie.SO3(wxyz_dummy), tip_pos
            )
            batch_axes = target_pose.get_batch_axes()
            factors = [
                pk.costs.pose_cost_analytic_jac(
                    robot_batched,
                    JointVar(jnp.full(batch_axes, 0)),
                    target_pose,
                    tip_idx,
                    pos_weight=50.0,
                    ori_weight=0.0,
                ),
                pk.costs.limit_cost(robot, JointVar(0), weight=100.0),
                pk.costs.rest_cost(JointVar(0), rest_pose=prev_cfg, weight=0.1),
            ]
            sol = (
                jaxls.LeastSquaresProblem(factors, [JointVar(0)])
                .analyze()
                .solve(
                    verbose=False,
                    linear_solver="dense_cholesky",
                    trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                    initial_vals=jaxls.VarValues.make([JointVar(0).with_value(q_mid)]),
                )
            )
            return sol[JointVar(0)]

        self._solve_jax = _solve_hand
        cfg0 = self._solve_jax(
            jnp.array(self.default_tips, dtype=jnp.float32),
            jnp.zeros(robot.joints.num_actuated_joints, dtype=jnp.float32),
        )
        cfg0.block_until_ready()

    def reset(self) -> None:
        self.prev_cfg.fill(0.0)

    def solve(self, tip_positions: np.ndarray | None, trigger: float = 0.0) -> dict[str, float]:
        """Solve driven finger joints from (5, 3) fingertip positions or [0, 1] controller trigger."""
        if tip_positions is None:
            t = float(np.clip(trigger, 0.0, 1.0))
            cfg = self.lower + t * (self.upper - self.lower)
        else:
            cfg = np.asarray(
                self._solve_jax(
                    jnp.asarray(tip_positions, dtype=jnp.float32),
                    jnp.asarray(self.prev_cfg, dtype=jnp.float32),
                ),
                dtype=np.float64,
            )

        delta = np.clip(cfg - self.prev_cfg, -self.max_step_rad, self.max_step_rad)
        cfg = np.clip(self.prev_cfg + delta, self.lower, self.upper)
        self.prev_cfg = cfg
        return dict(zip(self.actuated_names, cfg.tolist()))


class UpperBodyIK:
    """Collision-aware, jump-free PyRoKi IK solver for G1 + Inspire FTP hands + Viser web UI."""

    def __init__(
        self,
        urdf_path: Path,
        left_hand_urdf: Path | None = None,
        right_hand_urdf: Path | None = None,
        viser_port: int = 8080,
        max_step_rad: float = 0.12,
    ):
        self.urdf = yourdfpy.URDF.load(str(urdf_path))
        self.robot = pk.Robot.from_urdf(self.urdf)
        self.max_step_rad = max_step_rad
        self.actuated_names = list(self.robot.joints.actuated_names)
        self.num_joints = self.robot.joints.num_actuated_joints

        left_path = left_hand_urdf or urdf_path.parent / "FTP_left_hand_test.urdf"
        right_path = right_hand_urdf or urdf_path.parent / "FTP_right_hand_test.urdf"
        self.left_hand_ik = InspireHandIK(left_path, "left")
        self.right_hand_ik = InspireHandIK(right_path, "right")

        self._mimic_specs = [
            (jname, joint.mimic.joint, float(joint.mimic.multiplier), float(joint.mimic.offset))
            for jname, joint in self.urdf.joint_map.items()
            if joint.mimic is not None and joint.mimic.joint in self.actuated_names
        ]

        # Open-arm neutral posture so self-collision ignores only structural overlaps.
        self.q_neutral = np.zeros(self.num_joints, dtype=np.float64)
        for name, val in NEUTRAL_JOINTS:
            self.q_neutral[self.actuated_names.index(name)] = val
        self.prev_cfg = self.q_neutral.copy()

        # Filter structural overlaps, force_sensor links, and intra-hand finger pairs.
        rc0 = RobotCollision.from_urdf(self.urdf)
        neutral_dists = rc0.compute_self_collision_distance(self.robot, jnp.array(self.q_neutral))
        link_names = rc0.link_names

        def _side(link: str) -> str:
            return "left" if link.startswith("left_") else ("right" if link.startswith("right_") else "")

        def _is_hand_part(link: str) -> bool:
            return is_inspire_joint(link) or "_base_link" in link or "force_sensor" in link

        ignore_pairs = []
        for k, d in enumerate(neutral_dists):
            li, lj = link_names[int(rc0.active_idx_i[k])], link_names[int(rc0.active_idx_j[k])]
            same_hand = bool(_side(li)) and _side(li) == _side(lj) and _is_hand_part(li) and _is_hand_part(lj)
            if float(d) < 0.015 or same_hand or "force_sensor" in li or "force_sensor" in lj:
                ignore_pairs.append((li, lj))

        self.robot_coll = RobotCollision.from_urdf(self.urdf, user_ignore_pairs=tuple(ignore_pairs))
        self.world_coll = (
            HalfSpace.from_point_and_normal(np.array([0.0, 0.0, -0.793]), np.array([0.0, 0.0, 1.0])),
            Box.from_extent(np.array([1.0, 1.0, 0.1]), position=np.array([0.6, 0.0, -0.093])),
        )

        # Lock legs + fingers in body IK (legs are fixed base; fingers come from InspireHandIK).
        self.upper_mask = np.array(
            [
                not (
                    n.startswith(("left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"))
                    or is_inspire_joint(n)
                )
                for n in self.actuated_names
            ],
            dtype=bool,
        )
        self._prev_w_jax = jnp.array(np.where(self.upper_mask, 3.0, 100.0))
        self._nom_w_jax = jnp.array(np.where(self.upper_mask, 0.15, 100.0))
        self._q_neutral_jax = jnp.array(self.q_neutral)
        self._target_idx_jax = jnp.array(
            [self.robot.links.names.index(n) for n in TARGET_LINKS], dtype=jnp.int32
        )

        fk0 = np.asarray(self.robot.forward_kinematics(self._q_neutral_jax)[self._target_idx_jax])
        self.default_targets = (
            (fk0[0, 4:].copy(), fk0[0, :4].copy()),
            (fk0[1, 4:].copy(), fk0[1, :4].copy()),
            (fk0[2, 4:].copy(), fk0[2, :4].copy()),
        )

        self._build_jit_solver()
        self._setup_viser(viser_port)

    def _build_jit_solver(self) -> None:
        robot = self.robot
        robot_coll = self.robot_coll
        world_coll = self.world_coll
        target_idx = self._target_idx_jax
        prev_w = self._prev_w_jax
        nom_w = self._nom_w_jax
        q_neutral = self._q_neutral_jax
        robot_batched = jax.tree.map(lambda x: x[None], robot)

        @jax.jit
        def _solve_and_dist(target_wxyz: jax.Array, target_pos: jax.Array, prev_cfg: jax.Array):
            JointVar = robot.joint_var_cls
            target_pose = jaxlie.SE3.from_rotation_and_translation(
                jaxlie.SO3(target_wxyz), target_pos
            )
            batch_axes = target_pose.get_batch_axes()
            factors = [
                pk.costs.pose_cost_analytic_jac(
                    robot_batched,
                    JointVar(jnp.full(batch_axes, 0)),
                    target_pose,
                    target_idx,
                    pos_weight=50.0,
                    ori_weight=10.0,
                ),
                pk.costs.limit_cost(robot, JointVar(0), weight=100.0),
                pk.costs.rest_cost(JointVar(0), rest_pose=prev_cfg, weight=prev_w),
                pk.costs.rest_cost(JointVar(0), rest_pose=q_neutral, weight=nom_w),
                pk.costs.self_collision_cost(robot, robot_coll, JointVar(0), margin=0.025, weight=200.0),
            ]
            for obs in world_coll:
                factors.append(
                    pk.costs.world_collision_cost(robot, robot_coll, JointVar(0), obs, margin=0.025, weight=200.0)
                )
            sol = (
                jaxls.LeastSquaresProblem(factors, [JointVar(0)])
                .analyze()
                .solve(
                    verbose=False,
                    linear_solver="dense_cholesky",
                    trust_region=jaxls.TrustRegionConfig(lambda_initial=10.0),
                    initial_vals=jaxls.VarValues.make([JointVar(0).with_value(prev_cfg)]),
                )
            )
            cfg = sol[JointVar(0)]
            min_dist = jnp.min(robot_coll.compute_self_collision_distance(robot, cfg))
            return cfg, min_dist

        self._solve_jax = _solve_and_dist
        (rp, rw), (lp, lw), (hp, hw) = self.default_targets
        cfg, _ = self._solve_jax(
            jnp.array([rw, lw, hw]), jnp.array([rp, lp, hp]), self._q_neutral_jax
        )
        cfg.block_until_ready()

    def _setup_viser(self, port: int) -> None:
        self.server = viser.ViserServer(host="0.0.0.0", port=port)
        self.server.scene.add_grid("/ground", position=(0.0, 0.0, -0.793), width=3.0, height=3.0)
        self.server.scene.add_box(
            "/table", dimensions=(1.0, 1.0, 0.1), position=(0.6, 0.0, -0.093), color=(140, 95, 45)
        )
        self.urdf_vis = ViserUrdf(self.server, self.urdf, root_node_name="/g1")
        self.urdf_vis.update_cfg(self.q_neutral)
        self._frame_handles = [
            self.server.scene.add_frame(f"/target/{n}", axes_length=0.12, axes_radius=0.005)
            for n in TARGET_LINKS
        ]
        self._gui_ms = self.server.gui.add_number("IK Solve (ms)", initial_value=0.0, disabled=True)
        self._gui_coll = self.server.gui.add_number("Min Self-Coll (m)", initial_value=0.0, disabled=True)
        reset_btn = self.server.gui.add_button("Reset Neutral")
        self._reset_requested = False

        @reset_btn.on_click
        def _(_):
            self._reset_requested = True

    def solve(
        self,
        right_pose: tuple[np.ndarray, np.ndarray],
        left_pose: tuple[np.ndarray, np.ndarray],
        head_pose: tuple[np.ndarray, np.ndarray],
        left_tips: np.ndarray | None = None,
        right_tips: np.ndarray | None = None,
        left_trigger: float = 0.0,
        right_trigger: float = 0.0,
    ) -> tuple[dict[str, float], float]:
        """Solve collision-free, jump-free body + Inspire hand IK and update Viser."""
        if self._reset_requested:
            self.prev_cfg = self.q_neutral.copy()
            self.left_hand_ik.reset()
            self.right_hand_ik.reset()
            self._reset_requested = False

        (rp, rw), (lp, lw), (hp, hw) = right_pose, left_pose, head_pose
        cfg_jax, min_dist_jax = self._solve_jax(
            jnp.array([rw, lw, hw], dtype=jnp.float32),
            jnp.array([rp, lp, hp], dtype=jnp.float32),
            jnp.array(self.prev_cfg, dtype=jnp.float32),
        )
        cfg = np.asarray(cfg_jax, dtype=np.float64).copy()

        delta = np.clip(cfg - self.prev_cfg, -self.max_step_rad, self.max_step_rad)
        cfg[self.upper_mask] = self.prev_cfg[self.upper_mask] + delta[self.upper_mask]
        cfg[~self.upper_mask] = self.q_neutral[~self.upper_mask]

        hand_targets = {}
        hand_targets.update(self.left_hand_ik.solve(left_tips, left_trigger))
        hand_targets.update(self.right_hand_ik.solve(right_tips, right_trigger))
        for jname, jval in hand_targets.items():
            if jname in self.actuated_names:
                cfg[self.actuated_names.index(jname)] = jval

        self.prev_cfg = cfg
        self.urdf_vis.update_cfg(cfg)
        for handle, (pos, wxyz) in zip(self._frame_handles, (right_pose, left_pose, head_pose)):
            handle.position = pos
            handle.wxyz = wxyz

        min_dist = float(min_dist_jax)
        self._gui_coll.value = round(min_dist, 4)

        out = dict(zip(self.actuated_names, cfg.tolist()))
        for jname, master, mult, off in self._mimic_specs:
            out[jname] = out[master] * mult + off
        return out, min_dist
