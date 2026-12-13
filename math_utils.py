"""WebXR Y-up to robot Z-up transform utilities (no ROS dependencies)."""

import numpy as np
from scipy.spatial.transform import Rotation

# WebXR / Three.js Y-up (+X right, +Y up, +Z back) -> ROS/MuJoCo Z-up (+X forward, +Y left, +Z up)
GRD_YUP2GRD_ZUP = np.array(
    [
        [0.0, 0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# WebXR hand wrist axes -> Unitree/Inspire hand palm axes
HAND2INSPIRE = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# Wrist rotations from upright controller frame (R=I) to G1 FTP *_wrist_link handshake pose.
_LEFT_CTRL_TO_WRIST = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_RIGHT_CTRL_TO_WRIST = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

# WebXR 25-joint tip indices: thumb, index, middle, ring, pinky.
TIP_INDICES = (4, 9, 14, 19, 24)

# Fixed mid360_link anchor in pelvis frame (matches g1_teleop_webxr*.py)
MID360_IN_PELVIS_POS = np.array([-0.00368, 3e-5, 0.46018], dtype=np.float64)


def fast_mat_inv(mat: np.ndarray) -> np.ndarray:
    """Invert a rigid 4x4 SE(3) homogeneous transform."""
    ret = np.eye(4, dtype=np.float64)
    rot_t = mat[:3, :3].T
    ret[:3, :3] = rot_t
    ret[:3, 3] = -rot_t @ mat[:3, 3]
    return ret


def yup_to_zup(mat_yup: np.ndarray) -> np.ndarray:
    """Convert a 4x4 pose matrix from Three.js Y-up to Z-up."""
    return GRD_YUP2GRD_ZUP @ mat_yup @ fast_mat_inv(GRD_YUP2GRD_ZUP)


def valid_transform(mat: np.ndarray) -> bool:
    """Return True if mat is a finite 4x4 transform with non-singular rotation."""
    return (
        mat.shape == (4, 4)
        and np.all(np.isfinite(mat))
        and abs(float(np.linalg.det(mat[:3, :3]))) > 1e-6
    )


def mat_to_pos_wxyz(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract (position[3], quaternion_wxyz[4]) from a 4x4 transform."""
    pos = mat[:3, 3].copy()
    xyzw = Rotation.from_matrix(mat[:3, :3]).as_quat()
    wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float64)
    return pos, wxyz


def compute_pelvis_targets(
    head_yup: np.ndarray,
    left_yup: np.ndarray,
    right_yup: np.ndarray,
    left_is_hand: bool = False,
    right_is_hand: bool = False,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Map WebXR head + left/right poses into pelvis-frame *_wrist_link IK targets."""
    head_zup = yup_to_zup(head_yup)
    left_zup = yup_to_zup(left_yup)
    right_zup = yup_to_zup(right_yup)

    head_inv = fast_mat_inv(head_zup)
    left_rel = head_inv @ left_zup
    right_rel = head_inv @ right_zup
    # Matches hand_control_learning_4.py: left WebXR wrist uses hand2inspire; right aligns natively.
    if left_is_hand:
        left_rel = left_rel @ HAND2INSPIRE
    else:
        left_rel = left_rel @ _LEFT_CTRL_TO_WRIST
    if not right_is_hand:
        right_rel = right_rel @ _RIGHT_CTRL_TO_WRIST

    t_pelvis_head = np.eye(4, dtype=np.float64)
    t_pelvis_head[:3, :3] = head_zup[:3, :3]
    t_pelvis_head[:3, 3] = MID360_IN_PELVIS_POS

    t_pelvis_left = t_pelvis_head @ left_rel
    t_pelvis_right = t_pelvis_head @ right_rel

    return (
        mat_to_pos_wxyz(t_pelvis_right),
        mat_to_pos_wxyz(t_pelvis_left),
        mat_to_pos_wxyz(t_pelvis_head),
    )


def fingertips_in_wrist(hand_joints_yup: np.ndarray, side: str) -> np.ndarray:
    """Convert 25-joint WebXR hand array to (5, 3) fingertip targets in Inspire wrist frame."""
    wrist_inv = fast_mat_inv(yup_to_zup(hand_joints_yup[0]))
    tips = np.empty((len(TIP_INDICES), 3), dtype=np.float64)
    for k, idx in enumerate(TIP_INDICES):
        p_zup = (wrist_inv @ yup_to_zup(hand_joints_yup[idx]))[:3, 3]
        tips[k] = HAND2INSPIRE[:3, :3].T @ p_zup if side == "left" else p_zup
    return tips
