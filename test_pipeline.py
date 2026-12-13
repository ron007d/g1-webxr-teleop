"""Self-check for Inspire FTP math, collision-free/jump-free body + hand IK, and MuJoCo stereo PD."""

import copy
from pathlib import Path
import mujoco
import numpy as np

from ik_solver import NEUTRAL_JOINTS, UpperBodyIK
from joint_pd import JointPD
from main import EYE_RESOLUTIONS, make_stereo_renderer, render_stereo_frame
from math_utils import compute_pelvis_targets, fast_mat_inv, fingertips_in_wrist, yup_to_zup
from webxr_webrtc import SharedTeleopState

PKG_DIR = Path(__file__).resolve().parent


def test_math() -> None:
    mat = np.eye(4)
    mat[:3, 3] = [0.2, 1.4, -0.3]
    zup = yup_to_zup(mat)
    assert np.allclose(zup @ fast_mat_inv(zup), np.eye(4), atol=1e-9)

    (rp, rw), (lp, lw), (hp, hw) = compute_pelvis_targets(
        np.eye(4), np.eye(4), np.eye(4), left_is_hand=True, right_is_hand=True
    )
    assert rp.shape == (3,) and rw.shape == (4,)
    assert lp.shape == (3,) and lw.shape == (4,)
    assert np.allclose(hp, [-0.00368, 3e-5, 0.46018])

    # WebXR index tip -0.18 m along -Z_yup (forward): +X_zup on right, -Y_zup in left Inspire wrist.
    hand = np.tile(np.eye(4), (25, 1, 1))
    hand[9, :3, 3] = [0.0, 0.0, -0.18]
    left_tips = fingertips_in_wrist(hand, "left")
    right_tips = fingertips_in_wrist(hand, "right")
    assert np.allclose(left_tips[1], [0.0, -0.18, 0.0], atol=1e-9)
    assert np.allclose(right_tips[1], [0.18, 0.0, 0.0], atol=1e-9)


def test_ik_collision_and_continuity() -> None:
    ik = UpperBodyIK(PKG_DIR / "models" / "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf", viser_port=18080)
    (rp, rw), (lp, lw), (hp, hw) = ik.default_targets

    # Move all left fingers toward flexed inner-palm pose; move arms suddenly toward torso center.
    prev_upper = ik.prev_cfg[ik.upper_mask].copy()
    closed_left_tips = np.array(
        [
            [-0.030, -0.104, 0.028],
            [-0.032, -0.044, 0.030],
            [-0.032, -0.041, 0.010],
            [-0.032, -0.044, -0.008],
            [-0.033, -0.051, -0.028],
        ],
        dtype=np.float64,
    )
    solved, min_dist = ik.solve(
        (np.array([0.05, 0.0, 0.2]), rw),
        (np.array([0.05, 0.0, 0.2]), lw),
        (hp, hw),
        left_tips=closed_left_tips,
        right_tips=None,
        left_trigger=0.0,
        right_trigger=0.8,
    )

    assert len(solved) == 53, f"Expected 53 joints (29 body + 24 finger), got {len(solved)}"
    assert all(np.isfinite(v) for v in solved.values())
    upper_now = np.array([solved[n] for n, m in zip(ik.actuated_names, ik.upper_mask) if m])
    assert np.max(np.abs(upper_now - prev_upper)) <= ik.max_step_rad + 1e-6
    assert min_dist > -0.02, f"Severe self-collision: {min_dist}"

    # Mimic + finger IK checks.
    assert solved["left_index_1_joint"] > 0.1
    assert np.isclose(solved["left_index_2_joint"], 1.0843 * solved["left_index_1_joint"], atol=1e-6)
    assert np.isclose(solved["left_thumb_3_joint"], 0.8024 * solved["left_thumb_2_joint"], atol=1e-6)
    assert 0.0 < solved["right_index_1_joint"] <= ik.right_hand_ik.max_step_rad + 1e-6
    ik.server.stop()


def test_mujoco_stereo_pd() -> None:
    model = mujoco.MjModel.from_xml_path(str(PKG_DIR / "models" / "scene_29_dof_inspire_hand_FTP.xml"))
    data = mujoco.MjData(model)
    assert model.nu == 53
    for name, val in NEUTRAL_JOINTS:
        data.joint(name).qpos[0] = val
    controller = JointPD(model, data, kp=None, kd=None)
    neutral = data.qpos[controller.qpos_adr]
    joints = (
        "waist_pitch_joint", "left_shoulder_pitch_joint", "right_elbow_joint",
        "left_wrist_yaw_joint", "right_index_1_joint", "right_index_2_joint",
    )
    indices = [controller.names.index(name) for name in joints]
    delta = np.array([-0.10, -0.18, 0.16, 0.18, 0.60, 1.0843 * 0.60])
    target = neutral.copy()
    target[indices] += delta
    for _ in range(100):
        controller.step(neutral)

    response = []
    for _ in range(250):
        controller.step(target)
        assert np.all(data.ctrl >= controller.ctrl_min) and np.all(data.ctrl <= controller.ctrl_max)
        response.append((data.qpos[controller.qpos_adr[indices]] - neutral[indices]) / delta)
    response = np.array(response)
    assert np.all(np.isfinite(data.qpos))
    assert np.all(response[:int(0.16 / model.opt.timestep)].max(axis=0) >= 0.9)
    assert np.all(response.max(axis=0) < 1.08)
    assert np.allclose(response[-1], 1.0, atol=0.03)

    mujoco.mj_forward(model, data)
    eye_ids = [model.camera(name).id for name in ("left_eye", "right_eye")]
    for preset, packed_width, height in (("480p", 1280, 480), ("720p", 1920, 720), ("1080p", 2880, 1080)):
        eye_size = EYE_RESOLUTIONS[preset]
        assert eye_size == (packed_width // 2, height)
        state = SharedTeleopState(*eye_size)
        expected_shape = (height, packed_width, 3)
        assert state.get_stereo_frame().shape == expected_shape

        geom_counts = []
        for optimized in (False, True):
            render_model = copy.copy(model)
            with make_stereo_renderer(render_model, *eye_size, optimized=optimized) as renderer:
                render_data = mujoco.MjData(render_model)
                render_data.qpos[:] = data.qpos
                mujoco.mj_forward(render_model, render_data)
                stereo = render_stereo_frame(renderer, render_data)
                geom_counts.append(renderer.scene.ngeom)
                if optimized:
                    assert np.allclose([eye.pos for eye in renderer.scene.camera], data.cam_xpos[eye_ids])
            assert stereo.shape == expected_shape and stereo.dtype == np.uint8
            assert np.any(stereo[:, :eye_size[0]] != stereo[:, eye_size[0]:])
            state.set_stereo_frame(stereo)
            assert state.get_stereo_frame().shape == expected_shape
        assert geom_counts[1] < geom_counts[0]


if __name__ == "__main__":
    test_math()
    print("test_math PASS")
    test_ik_collision_and_continuity()
    print("test_ik_collision_and_continuity PASS")
    test_mujoco_stereo_pd()
    print("test_mujoco_stereo_pd PASS")
