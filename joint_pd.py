"""Torque-limited joint PD for the fixed-base G1 and Inspire hands."""

import mujoco
import numpy as np

from ik_solver import is_inspire_joint


class JointPD:
    def __init__(
        self, model: mujoco.MjModel, data: mujoco.MjData, kp: float | None, kd: float | None
    ) -> None:
        self.model = model
        self.data = data
        joint_ids = model.actuator_trnid[:, 0]
        self.names = [model.joint(jid).name for jid in joint_ids]
        self.qpos_adr = model.jnt_qposadr[joint_ids]
        self.qvel_adr = model.jnt_dofadr[joint_ids]
        self.ctrl_min, self.ctrl_max = model.actuator_ctrlrange.T

        # Use the inertia of each axis at the startup pose, including its motor armature.
        mujoco.mj_forward(model, data)
        axis = np.zeros(model.nv)
        mass_column = np.empty(model.nv)
        inertia = np.empty(model.nu)
        for i, dof in enumerate(self.qvel_adr):
            axis[dof] = 1.0
            mujoco.mj_mulM(model, data, mass_column, axis)
            inertia[i] = mass_column[dof]
            axis[dof] = 0.0

        fingers = np.array([is_inspire_joint(name) for name in self.names])
        omega = np.where(fingers, 38.0, 36.0)
        self.kp = inertia * omega**2
        self.kd = 2.0 * 0.9 * inertia * omega
        if kp is not None:
            self.kp[~fingers] = kp
        if kd is not None:
            self.kd[~fingers] = kd

    def step(self, target: np.ndarray) -> None:
        data = self.data
        mujoco.mj_step1(self.model, data)
        error = target - data.qpos[self.qpos_adr]
        torque = self.kp * error - self.kd * data.qvel[self.qvel_adr]
        torque += data.qfrc_bias[self.qvel_adr]
        np.clip(torque, self.ctrl_min, self.ctrl_max, out=data.ctrl)
        mujoco.mj_step2(self.model, data)
