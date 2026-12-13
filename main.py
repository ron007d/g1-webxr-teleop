"""Standalone Mac-ready G1 WebXR -> PyRoKi IK -> MuJoCo PD teleoperation runner."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from pathlib import Path
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from ik_solver import UpperBodyIK
from joint_pd import JointPD
from math_utils import compute_pelvis_targets, fingertips_in_wrist
from webxr_webrtc import SharedTeleopState, detect_lan_ip, ensure_self_signed_cert, start_webxr_and_webrtc

PKG_DIR = Path(__file__).resolve().parent
EYE_RESOLUTIONS = {"480p": (640, 480), "720p": (960, 720), "1080p": (1440, 1080)}


def configure_optimized_stereo(model: mujoco.MjModel) -> None:
    """Prepare the render model for MuJoCo's side-by-side output."""
    def mesh_key(i: int) -> tuple:
        return (
            model.geom_bodyid[i], model.geom_dataid[i], model.geom_pos[i].tobytes(),
            model.geom_quat[i].tobytes(), model.geom_matid[i], model.geom_rgba[i].tobytes(),
        )

    mesh_ids = np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_MESH)
    visual_meshes = {mesh_key(i) for i in mesh_ids if model.geom_group[i] == 1}
    for i in mesh_ids:
        if model.geom_group[i] == 0 and mesh_key(i) in visual_meshes:
            # MuJoCo's default scene options hide group 3.
            model.geom_group[i] = 3

    # The two parallel eye cameras share a body and projection.
    left, right = model.camera("left_eye"), model.camera("right_eye")
    left.ipd[0] = np.linalg.norm(left.pos - right.pos)
    left.pos[:] = (left.pos + right.pos) / 2.0


def make_stereo_renderer(
    model: mujoco.MjModel, eye_width: int, eye_height: int, *, optimized: bool
) -> mujoco.Renderer:
    render_width = eye_width * (2 if optimized else 1)
    model.vis.global_.offwidth = render_width
    model.vis.global_.offheight = eye_height
    if optimized:
        configure_optimized_stereo(model)
    renderer = mujoco.Renderer(model, height=eye_height, width=render_width)
    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
    if optimized:
        renderer.scene.stereo = mujoco.mjtStereo.mjSTEREO_SIDEBYSIDE
    return renderer


def render_stereo_frame(renderer: mujoco.Renderer, data: mujoco.MjData) -> np.ndarray:
    renderer.update_scene(data, camera="left_eye")
    frame = renderer.render()
    if renderer.scene.stereo == mujoco.mjtStereo.mjSTEREO_SIDEBYSIDE:
        return frame
    renderer.update_scene(data, camera="right_eye")
    return np.concatenate((frame, renderer.render()), axis=1)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="No-ROS WebXR + PyRoKi + MuJoCo stereo teleop")
    parser.add_argument("--host-ip", default=detect_lan_ip(), help="LAN IP/hostname for WebXR & WebRTC URLs")
    parser.add_argument("--vuer-port", type=int, default=8012)
    parser.add_argument("--webrtc-port", type=int, default=9090)
    parser.add_argument("--viser-port", type=int, default=8080)
    parser.add_argument("--fps", type=int, help="Stereo stream target FPS (30 by default, 60 with --optimized)")
    parser.add_argument("--resolution", choices=EYE_RESOLUTIONS, default="480p", help="Image height per eye (default 480p)")
    parser.add_argument("--optimized", action="store_true", help="Use native MuJoCo stereo and skip duplicate mesh draws")
    parser.add_argument("--kp", type=float, help="Override the tuned proportional gains for body/arm joints")
    parser.add_argument("--kd", type=float, help="Override the tuned derivative gains for body/arm joints")
    parser.add_argument("--headless", action="store_true", help="Run without MuJoCo GUI window (no mjpython needed)")
    parser.add_argument("--no-hands", action="store_true", help="Disable WebXR Hands tracking component")
    args = parser.parse_args()
    if args.fps is None:
        args.fps = 60 if args.optimized else 30
    if args.fps <= 0:
        parser.error("--fps must be positive")
    eye_size = EYE_RESOLUTIONS[args.resolution]

    cert_path = PKG_DIR / "cert.pem"
    key_path = PKG_DIR / "key.pem"
    ensure_self_signed_cert(cert_path, key_path, args.host_ip)

    urdf_path = PKG_DIR / "models" / "g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf"
    mjcf_path = PKG_DIR / "models" / "scene_29_dof_inspire_hand_FTP.xml"

    print("[1/3] Loading PyRoKi IK + collision model + Viser...")
    ik = UpperBodyIK(urdf_path, viser_port=args.viser_port)

    print("[2/3] Loading MuJoCo stereo scene...")
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    neutral = dict(zip(ik.actuated_names, ik.q_neutral))
    for joint_id in model.actuator_trnid[:, 0]:
        joint = data.joint(joint_id)
        joint.qpos[0] = neutral.get(joint.name, 0.0)
    controller = JointPD(model, data, args.kp, args.kd)
    name_to_ctrl = {name: i for i, name in enumerate(controller.names)}
    q_target = data.qpos[controller.qpos_adr]

    target_lock = threading.Lock()
    state = SharedTeleopState(*eye_size)
    stop_event = threading.Event()

    def _ik_worker() -> None:
        ik_dt = 1.0 / 60.0
        while not stop_event.is_set():
            t0 = time.perf_counter()
            (
                has_targets,
                head_yup,
                left_yup,
                right_yup,
                l_hand,
                r_hand,
                l_joints,
                r_joints,
                l_trig,
                r_trig,
            ) = state.read_targets()
            if has_targets:
                right_pose, left_pose, head_pose = compute_pelvis_targets(
                    head_yup, left_yup, right_yup, left_is_hand=l_hand, right_is_hand=r_hand
                )
            else:
                right_pose, left_pose, head_pose = ik.default_targets

            left_tips = fingertips_in_wrist(l_joints, "left") if (l_hand and l_joints is not None) else None
            right_tips = fingertips_in_wrist(r_joints, "right") if (r_hand and r_joints is not None) else None
            solved, _ = ik.solve(
                right_pose,
                left_pose,
                head_pose,
                left_tips=left_tips,
                right_tips=right_tips,
                left_trigger=l_trig,
                right_trigger=r_trig,
            )
            ik._gui_ms.value = round((time.perf_counter() - t0) * 1000.0, 2)
            with target_lock:
                for jname, jval in solved.items():
                    if jname in name_to_ctrl:
                        q_target[name_to_ctrl[jname]] = jval

            elapsed = time.perf_counter() - t0
            if elapsed < ik_dt:
                time.sleep(ik_dt - elapsed)

    render_model = copy.copy(model)
    render_qpos = data.qpos.copy()

    def _render_worker() -> None:
        # Keep the OpenGL context and scene state on the rendering thread.
        with make_stereo_renderer(render_model, *eye_size, optimized=args.optimized) as renderer:
            render_data = mujoco.MjData(render_model)
            while not stop_event.is_set():
                frame_start = time.perf_counter()
                render_data.qpos[:] = render_qpos
                mujoco.mj_kinematics(render_model, render_data)
                mujoco.mj_camlight(render_model, render_data)
                state.set_stereo_frame(render_stereo_frame(renderer, render_data))
                stop_event.wait(max(0.0, frame_start + 1.0 / args.fps - time.perf_counter()))

    print("[3/3] Starting Vuer WebXR + WebRTC + IK threads...")
    threading.Thread(target=_ik_worker, daemon=True).start()
    start_webxr_and_webrtc(
        state=state,
        host_ip=args.host_ip,
        vuer_port=args.vuer_port,
        webrtc_port=args.webrtc_port,
        cert_path=cert_path,
        key_path=key_path,
        enable_hands=not args.no_hands,
        fps=args.fps,
    )

    print(
        f"\nReady:\n"
        f"  WebXR Headset URL : https://{args.host_ip}:{args.vuer_port}?ws=wss://{args.host_ip}:{args.vuer_port}\n"
        f"  PyRoKi Viser UI   : http://localhost:{args.viser_port}\n"
        f"  WebRTC Offer URL  : https://{args.host_ip}:{args.webrtc_port}/offer\n"
    )

    sim_dt = model.opt.timestep
    viewer = None if args.headless else mujoco.viewer.launch_passive(model, data)

    with ThreadPoolExecutor(max_workers=1) as executor:
        render_task = executor.submit(_render_worker)
        try:
            next_step = next_sync = time.perf_counter()
            while viewer is None or viewer.is_running():
                if render_task.done():
                    render_task.result()

                now = time.perf_counter()
                # Catch up after short stalls, bounding the work after a long pause.
                next_step = max(next_step, now - 0.05)
                while next_step <= now:
                    with target_lock:
                        desired = q_target.copy()
                    controller.step(desired)
                    next_step += sim_dt
                render_qpos = data.qpos.copy()

                if viewer is not None and now >= next_sync:
                    viewer.sync()
                    next_sync = now + 1.0 / 60.0

                sleep_dt = next_step - time.perf_counter()
                if sleep_dt > 0:
                    time.sleep(sleep_dt)
        except KeyboardInterrupt:
            pass
        finally:
            stop_event.set()
            if viewer is not None:
                viewer.close()


if __name__ == "__main__":
    main()
