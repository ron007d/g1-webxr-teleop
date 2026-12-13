"""Vuer WebXR server + aiortc stereo WebRTC video streamer (no ROS)."""

import asyncio
from datetime import datetime, timedelta, timezone
from fractions import Fraction
import ipaddress
import json
from pathlib import Path
import socket
import ssl
import threading
import time

from aiohttp import web
import aiohttp_cors
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCRtpSender, RTCSessionDescription
from av import VideoFrame
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
import numpy as np
from vuer import Vuer, VuerSession
from vuer.events import ClientEvent
from vuer.schemas import Hands, MotionControllers, Scene, WebRTCStereoVideoPlane

from math_utils import valid_transform


def detect_lan_ip() -> str:
    """Best-effort local LAN IPv4 without external HTTP calls."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.settimeout(0.2)
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def ensure_self_signed_cert(cert_path: Path, key_path: Path, host_ip: str) -> None:
    """Create a local self-signed TLS cert/key with localhost + LAN IP SANs if absent."""
    if cert_path.is_file() and key_path.is_file():
        return

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    san_entries: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        ip_obj = ipaddress.ip_address(host_ip)
        if str(ip_obj) != "127.0.0.1":
            san_entries.append(x509.IPAddress(ip_obj))
    except ValueError:
        san_entries.append(x509.DNSName(host_ip))

    now = datetime.now(timezone.utc)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, host_ip)])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))


class SharedTeleopState:
    """Thread-safe container shared between WebXR/WebRTC, IK, and MuJoCo threads."""

    def __init__(self, eye_width: int = 640, eye_height: int = 480) -> None:
        self._lock = threading.Lock()
        self.eye_width = eye_width
        self.eye_height = eye_height
        self.head_yup = np.eye(4, dtype=np.float64)
        self.left_yup = np.eye(4, dtype=np.float64)
        self.right_yup = np.eye(4, dtype=np.float64)
        self.left_hand_joints: np.ndarray | None = None
        self.right_hand_joints: np.ndarray | None = None
        self.left_is_hand = False
        self.right_is_hand = False
        self.has_targets = False
        self.left_trigger = 0.0
        self.right_trigger = 0.0
        self.stereo_rgb = np.zeros((eye_height, 2 * eye_width, 3), dtype=np.uint8)

    def update_head(self, mat: np.ndarray) -> None:
        if not valid_transform(mat):
            return
        with self._lock:
            self.head_yup = mat

    def update_controllers(
        self, left_mat: np.ndarray, right_mat: np.ndarray, left_trig: float, right_trig: float
    ) -> None:
        with self._lock:
            if valid_transform(left_mat):
                self.left_yup = left_mat
                self.left_is_hand = False
                self.left_hand_joints = None
                self.has_targets = True
            if valid_transform(right_mat):
                self.right_yup = right_mat
                self.right_is_hand = False
                self.right_hand_joints = None
                self.has_targets = True
            self.left_trigger = float(np.clip(left_trig, 0.0, 1.0))
            self.right_trigger = float(np.clip(right_trig, 0.0, 1.0))

    def update_hands(
        self, left_joints: np.ndarray | None, right_joints: np.ndarray | None
    ) -> None:
        with self._lock:
            if left_joints is not None and valid_transform(left_joints[0]) and np.all(np.isfinite(left_joints)):
                self.left_yup = left_joints[0]
                self.left_hand_joints = left_joints.copy()
                self.left_is_hand = True
                self.has_targets = True
            if right_joints is not None and valid_transform(right_joints[0]) and np.all(np.isfinite(right_joints)):
                self.right_yup = right_joints[0]
                self.right_hand_joints = right_joints.copy()
                self.right_is_hand = True
                self.has_targets = True

    def read_targets(
        self,
    ) -> tuple[
        bool,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        bool,
        bool,
        np.ndarray | None,
        np.ndarray | None,
        float,
        float,
    ]:
        with self._lock:
            return (
                self.has_targets,
                self.head_yup.copy(),
                self.left_yup.copy(),
                self.right_yup.copy(),
                self.left_is_hand,
                self.right_is_hand,
                None if self.left_hand_joints is None else self.left_hand_joints.copy(),
                None if self.right_hand_joints is None else self.right_hand_joints.copy(),
                self.left_trigger,
                self.right_trigger,
            )

    def set_stereo_frame(self, rgb: np.ndarray) -> None:
        with self._lock:
            self.stereo_rgb = rgb

    def get_stereo_frame(self) -> np.ndarray:
        with self._lock:
            frame = self.stereo_rgb
        return frame.copy()


class StereoVideoTrack(MediaStreamTrack):
    """WebRTC video track reading latest stereo RGB frame from MuJoCo."""

    kind = "video"

    def __init__(self, state: SharedTeleopState, fps: int = 30):
        super().__init__()
        self.state = state
        self.fps = fps
        self.start_time = time.time()

    async def recv(self) -> VideoFrame:
        await asyncio.sleep(1.0 / self.fps)
        frame = self.state.get_stereo_frame()
        av_frame = VideoFrame.from_ndarray(frame, format="rgb24")
        av_frame.pts = int((time.time() - self.start_time) * 1000)
        av_frame.time_base = Fraction(1, 1000)
        return av_frame


_WEBRTC_VIEW_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>G1 Stereo WebRTC</title>
<style>
  body{margin:0;background:#111;color:#eee;font:14px/1.4 system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;padding:12px;gap:8px}
  video{width:100%;max-width:1280px;background:#000;border:1px solid #333;border-radius:6px}
  .bar{display:flex;align-items:center;gap:12px}
  button{padding:6px 12px;cursor:pointer}
</style>
</head>
<body>
<div class="bar">
  <span id="status">Connecting...</span>
  <button onclick="connect()">Reconnect</button>
</div>
<video id="v" autoplay playsinline muted></video>
<script>
let pc = null;
const statusEl = document.getElementById("status");
const videoEl = document.getElementById("v");

async function connect() {
  if (pc) { pc.close(); pc = null; }
  statusEl.textContent = "Negotiating...";
  try {
    pc = new RTCPeerConnection();
    pc.ontrack = (e) => { if (e.track.kind === "video") videoEl.srcObject = e.streams[0]; };
    pc.onconnectionstatechange = () => { if (pc) statusEl.textContent = "WebRTC: " + pc.connectionState; };
    pc.addTransceiver("video", { direction: "recvonly" });
    await pc.setLocalDescription(await pc.createOffer());
    if (pc.iceGatheringState !== "complete") {
      await new Promise((res) => {
        const onGather = () => {
          if (!pc || pc.iceGatheringState === "complete") {
            if (pc) pc.removeEventListener("icegatheringstatechange", onGather);
            res();
          }
        };
        pc.addEventListener("icegatheringstatechange", onGather);
        setTimeout(() => {
          if (pc) pc.removeEventListener("icegatheringstatechange", onGather);
          res();
        }, 1500);
      });
    }
    const r = await fetch("/offer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type }),
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    await pc.setRemoteDescription(await r.json());
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  }
}
window.addEventListener("beforeunload", () => { if (pc) pc.close(); });
connect();
</script>
</body>
</html>
"""


def _set_video_codec(pc: RTCPeerConnection, sender: RTCRtpSender, mime_type: str) -> None:
    codecs = [
        c for c in RTCRtpSender.getCapabilities("video").codecs if c.mimeType == mime_type
    ]
    if not codecs:
        return
    transceiver = next(t for t in pc.getTransceivers() if t.sender == sender)
    transceiver.setCodecPreferences(codecs)


def start_webxr_and_webrtc(
    state: SharedTeleopState,
    host_ip: str,
    vuer_port: int,
    webrtc_port: int,
    cert_path: Path,
    key_path: Path,
    enable_hands: bool = True,
    fps: int = 30,
) -> threading.Thread:
    """Launch Vuer WebXR server + aiortc WebRTC server in one daemon asyncio thread."""

    def _run() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        pcs: set[RTCPeerConnection] = set()

        async def handle_offer(request: web.Request) -> web.Response:
            params = await request.json()
            offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])
            pc = RTCPeerConnection()
            pcs.add(pc)

            @pc.on("connectionstatechange")
            async def _on_state() -> None:
                if pc.connectionState in ("failed", "closed", "disconnected"):
                    pcs.discard(pc)
                    await pc.close()

            sender = pc.addTrack(StereoVideoTrack(state, fps=fps))
            # aiortc's H.264 encoder advertises Level 3.1, which the HD stereo frames exceed.
            codec = "video/VP8" if state.eye_height > 480 else "video/H264"
            _set_video_codec(pc, sender, codec)
            await pc.setRemoteDescription(offer)
            answer = await pc.createAnswer()
            await pc.setLocalDescription(answer)
            return web.Response(
                content_type="application/json",
                text=json.dumps({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}),
            )

        async def handle_view(_request: web.Request) -> web.Response:
            return web.Response(content_type="text/html", text=_WEBRTC_VIEW_HTML)

        async def _start_webrtc() -> None:
            rtc_app = web.Application()
            cors = aiohttp_cors.setup(
                rtc_app,
                defaults={
                    "*": aiohttp_cors.ResourceOptions(
                        allow_credentials=True,
                        expose_headers="*",
                        allow_headers="*",
                        allow_methods="*",
                    )
                },
            )
            cors.add(rtc_app.router.add_get("/", handle_view))
            cors.add(rtc_app.router.add_get("/offer", handle_view))
            cors.add(rtc_app.router.add_post("/offer", handle_offer))
            ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ssl_ctx.load_cert_chain(str(cert_path), str(key_path))
            runner = web.AppRunner(rtc_app)
            await runner.setup()
            site = web.TCPSite(runner, "0.0.0.0", webrtc_port, ssl_context=ssl_ctx)
            await site.start()

        loop.run_until_complete(_start_webrtc())

        vuer_app = Vuer(
            host="0.0.0.0",
            port=vuer_port,
            queries=dict(reconnect=True, collapseMenu=True, ws=f"wss://{host_ip}:{vuer_port}"),
            cert=str(cert_path),
            key=str(key_path),
        )

        @vuer_app.add_handler("CAMERA_MOVE")
        async def _on_camera(event: ClientEvent, _session: VuerSession) -> None:
            mat = np.asarray(event.value["camera"]["matrix"], dtype=np.float64).reshape((4, 4), order="F")
            state.update_head(mat)

        @vuer_app.add_handler("CONTROLLER_MOVE")
        async def _on_controller(event: ClientEvent, _session: VuerSession) -> None:
            val = event.value
            if "left" not in val or "right" not in val:
                return
            left = np.asarray(val["left"], dtype=np.float64).reshape((4, 4), order="F")
            right = np.asarray(val["right"], dtype=np.float64).reshape((4, 4), order="F")
            l_trig = float(val.get("leftState", {}).get("triggerValue", 0.0))
            r_trig = float(val.get("rightState", {}).get("triggerValue", 0.0))
            state.update_controllers(left, right, l_trig, r_trig)

        @vuer_app.add_handler("HAND_MOVE")
        async def _on_hands(event: ClientEvent, _session: VuerSession) -> None:
            val = event.value
            left = None
            right = None
            try:
                if val.get("left") is not None:
                    left = np.asarray(val["left"], dtype=np.float64).reshape(25, 4, 4).transpose(0, 2, 1)
            except (TypeError, ValueError):
                left = None
            try:
                if val.get("right") is not None:
                    right = np.asarray(val["right"], dtype=np.float64).reshape(25, 4, 4).transpose(0, 2, 1)
            except (TypeError, ValueError):
                right = None
            state.update_hands(left, right)

        @vuer_app.spawn
        async def _session(sess: VuerSession) -> None:
            sess.set @ Scene(up=[0, 1, 0], collapseMenu=True)
            sess.upsert @ MotionControllers(stream=True, key="motion-controller")
            if enable_hands:
                sess.upsert(Hands(stream=True, key="hands"), to="bgChildren")
            sess.upsert(
                [
                    WebRTCStereoVideoPlane(
                        src=f"https://{host_ip}:{webrtc_port}/offer",
                        aspect=state.eye_width / state.eye_height,
                        height=1,
                        distanceToCamera=1,
                        key="stereo-feed",
                    )
                ],
                to="bgChildren",
            )
            while True:
                await asyncio.sleep(1.0)

        vuer_app.run()

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread
