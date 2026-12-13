# G1 WebXR Teleop

Standalone teleoperation of a fixed-base Unitree G1 with Inspire FTP tactile hands (53 actuators, stereo `left_eye`/`right_eye` cameras). An operator's VR headset, hand tracking, and motion controllers drive a full-body IK solver in real time; the result is simulated with per-joint PD control and streamed back to the headset as stereo video. No ROS dependencies.

## How it works

```text
VR headset / browser            Mac
┌──────────────────────┐   WSS  ┌───────────────────────────────┐
│  WebXR client        │───────▶│ Vuer server        (:8012)    │
│  (Vuer + WebXR)      │        │  head / hand / controller pose│
└──────────┬───────────┘        └──────────────┬────────────────┘
           │                                   ▼
           │                    ┌───────────────────────────────┐
           │                    │ Transform + IK (PyRoKi + JAX) │
           │                    │  · Y-up → Z-up, pelvis frame  │
           │                    │  · collision + limit aware    │
           │                    │  · jump-free rate limiting    │
           │                    │  · fingertip IK + mimic       │
           │                    └──────────────┬────────────────┘
           │                                   ▼ joint targets
           │                    ┌───────────────────────────────┐
           │                    │ MuJoCo PD simulation          │
           │                    │  gravity comp + torque limits │
           │                    └──────┬───────────────┬────────┘
           │                           │               │
           │        ┌──────────────────▼───┐   ┌───────▼───────────────┐
           └────────│ Viser preview (:8080)│   │ Stereo render → WebRTC│
                    │  IK visualization    │   │ H.264 / VP8  (:9090)  │
                    └──────────────────────┘   └───────────────────────┘
```

The pipeline runs as four concurrent threads (main process plus `mjpython` for the optional GUI):

1. **WebXR ingestion** — the operator opens a Vuer/WebXR page served over TLS. The server receives headset pose (`CAMERA_MOVE`), 25-joint hand skeletons (`HAND_MOVE`), and motion controllers with trigger values (`CONTROLLER_MOVE`). All incoming transforms are validated for finiteness and rank before use.

2. **Transform layer** (`math_utils.py`) — converts Three.js/WebXR Y-up poses into robot Z-up coordinates and re-expresses head-relative targets in the pelvis frame. Hand skeletons map to Inspire palm axes (`HAND2INSPIRE`); controllers map to the G1 wrist handshake pose.

3. **Inverse kinematics** (`ik_solver.py`) — PyRoKi (JAX-based) solves the upper body toward three targets (`right_wrist_link`, `left_wrist_link`, `mid360_link`) with:
   - self-collision and floor/table avoidance (structural overlaps at neutral are filtered, not collided),
   - jump-free continuity — each solve is seeded with the previous configuration and clamped to a per-step angular limit, so targets never cause discontinuous jumps,
   - per-hand 6-DOF fingertip IK driving all 24 finger joints, plus URDF mimic-joint expansion to the full 53-actuator command vector.

4. **Simulation and streaming** — a MuJoCo model with 53 motors runs PD control at the model timestep (`joint_pd.py`): per-axis gains derived from each joint's effective inertia at startup, feed-forward gravity/bias compensation, and actuator torque limits. Separately, a dedicated render thread draws both eye cameras (one pass with native side-by-side stereo in `--optimized` mode) into a shared buffer that WebRTC peers pull at the target FPS.

## Network services

| Port | Service | Transport | Purpose |
| --- | --- | --- | --- |
| 8012 | Vuer WebXR client | HTTPS + WSS (self-signed) | Headset UI, pose + hand streaming |
| 8080 | Viser | HTTP | IK visualization, joint metrics, reset button |
| 9090 | WebRTC | HTTPS | Stereo robot-camera preview (also embedded in the headset UI) |

A self-signed TLS certificate with localhost and LAN-IP SANs is generated automatically on first run (`.pem` files are gitignored).

## Setup

Python 3.12:

```bash
conda create -n teleop_mac python=3.12 -y
conda activate teleop_mac
pip install -r requirements.txt
```

## Run

With the MuJoCo viewer window (macOS requires `mjpython` for the passive viewer):

```bash
mjpython main.py
```

Headless (WebRTC + Viser still run):

```bash
python main.py --headless
```

Optimized stereo (single side-by-side render pass, duplicate meshes skipped, targets 60 FPS):

```bash
mjpython main.py --optimized
```

Then open:

- **VR headset / browser**: the `https://<lan-ip>:8012?ws=wss://<lan-ip>:8012` URL printed at startup (accept the self-signed certificate warning)
- **Viser IK Web UI**: `http://localhost:8080`
- **Stereo WebRTC preview**: `https://<lan-ip>:9090`

## Options

| Flag | Default | Description |
| --- | --- | --- |
| `--host-ip` | auto-detected LAN IP | Host for the WebXR/WebRTC URLs |
| `--vuer-port` / `--webrtc-port` / `--viser-port` | 8012 / 9090 / 8080 | Service ports |
| `--fps` | 30 (60 with `--optimized`) | Stereo stream target FPS |
| `--resolution` | `480p` | Per-eye height: `480p`, `720p`, `1080p` |
| `--optimized` | off | Native side-by-side stereo, single render pass |
| `--kp` / `--kd` | tuned values | Override body/arm PD gains |
| `--headless` | off | No MuJoCo GUI window |
| `--no-hands` | off | Disable WebXR hand tracking |

### Resolution presets

Each eye keeps a 4:3 aspect ratio. H.264 caps at 480p stereo because aiortc's encoder advertises level 3.1; higher presets switch to VP8.

| Preset | Per eye | Side by side | Codec |
| --- | --- | --- | --- |
| `480p` (default) | 640×480 | 1280×480 | H.264 |
| `720p` | 960×720 | 1920×720 | VP8 |
| `1080p` | 1440×1080 | 2880×1080 | VP8 |

```bash
mjpython main.py --optimized --resolution 720p
mjpython main.py --optimized --resolution 1080p
```

## Tests

`test_pipeline.py` covers the transform math, collision-aware/jump-free IK (53-joint output, continuity bound, mimic ratios), and the MuJoCo stereo render + PD response:

```bash
python test_pipeline.py
```

## Scope and limitations

- **Simulation only** — commands drive the MuJoCo model; there is no hardware interface to a real G1 in this repo.
- **Fixed base** — legs are locked; the IK solves the upper body only.
- **Trusted LAN** — services bind `0.0.0.0` with self-signed TLS and no authentication. Run on a network you control.
