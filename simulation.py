"""MuJoCo simulation utilities for the vertical 2-DOF planar robotic arm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from controller import PDController

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "planar_2dof_arm.xml"
BASE_HEIGHT = 1.0
LINK1_LENGTH = 0.5
LINK2_LENGTH = 0.4


@dataclass
class JointInfo:
    """Structured summary of the model's joints."""

    num_joints: int
    joint_names: list[str]
    joint_limits: dict[str, tuple[float, float]]


@dataclass
class SimulationResult:
    """Recorded state and outcome of a PD tracking simulation."""

    use_gravity_comp: bool
    converged: bool
    converge_time: float | None
    converge_step: int | None
    elapsed_time: float
    steps: int
    final_q: np.ndarray
    final_qd: np.ndarray
    final_error: np.ndarray
    final_error_norm: float
    final_max_abs_error: float
    final_ee_position: np.ndarray
    time_history: np.ndarray
    q_history: np.ndarray
    qd_history: np.ndarray
    torque_history: np.ndarray
    ee_history: np.ndarray


def load_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> mujoco.MjModel:
    """Load the MuJoCo model from XML."""
    return mujoco.MjModel.from_xml_path(str(model_path))


def get_joint_info(model: mujoco.MjModel, verbose: bool = True) -> JointInfo:
    """Print and return the model's joint count, joint names, and joint limits."""
    num_joints = int(model.njnt)
    joint_names: list[str] = []
    joint_limits: dict[str, tuple[float, float]] = {}

    for jnt_id in range(num_joints):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
        if not name:
            name = f"joint_{jnt_id}"
        joint_names.append(name)

        if bool(model.jnt_limited[jnt_id]):
            low, high = float(model.jnt_range[jnt_id, 0]), float(model.jnt_range[jnt_id, 1])
        else:
            low, high = float("-inf"), float("inf")
        joint_limits[name] = (low, high)

    info = JointInfo(
        num_joints=num_joints,
        joint_names=joint_names,
        joint_limits=joint_limits,
    )

    if verbose:
        print("=" * 64)
        print("模型关节信息 (Model Joint Info)")
        print("=" * 64)
        print(f"关节数量 (num_joints): {info.num_joints}")
        print(f"关节名称 (joint_names): {info.joint_names}")
        print("关节限位 (joint_limits):")
        for name, (low, high) in info.joint_limits.items():
            print(
                f"  - {name}: [{low:.6f}, {high:.6f}] rad "
                f"([{np.degrees(low):.2f}°, {np.degrees(high):.2f}°])"
            )

    return info


def analytical_forward_kinematics(
    q: Sequence[float],
    l1: float = LINK1_LENGTH,
    l2: float = LINK2_LENGTH,
    base_height: float = BASE_HEIGHT,
) -> np.ndarray:
    """Analytical forward kinematics for the vertical planar 2-DOF arm (X-Z plane)."""
    q1, q2 = float(q[0]), float(q[1])
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    y = 0.0
    z = base_height + l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    return np.array([x, y, z], dtype=float)


def run_pd_simulation(
    model: mujoco.MjModel,
    q_target: Sequence[float] = (0.5, -0.3),
    q_init: Sequence[float] = (0.0, 0.0),
    timestep: float = 0.001,
    error_threshold: float = 0.01,
    max_duration: float = 5.0,
    controller: PDController | None = None,
    ee_site_name: str = "end_effector",
    stop_on_converge: bool = True,
) -> SimulationResult:
    """Run closed-loop PD control until error < error_threshold or time > max_duration.

    When stop_on_converge is False, continues running until max_duration so steady-state
    holding behavior can be compared while still recording the first convergence time.
    """
    model.opt.timestep = timestep
    data = mujoco.MjData(model)

    q_target_arr = np.asarray(q_target, dtype=float)
    q_init_arr = np.asarray(q_init, dtype=float)
    if q_target_arr.shape != (model.nq,) or q_init_arr.shape != (model.nq,):
        raise ValueError(
            f"Expected joint vectors of length {model.nq}, "
            f"got q_init={q_init_arr.shape}, q_target={q_target_arr.shape}"
        )

    if controller is None:
        controller = PDController()

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, ee_site_name)
    if ee_site_id < 0:
        raise ValueError(f"End-effector site '{ee_site_name}' not found in model.")

    data.qpos[:] = q_init_arr
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    max_steps = int(round(max_duration / timestep))

    time_list: list[float] = [float(data.time)]
    q_list: list[np.ndarray] = [data.qpos.copy()]
    qd_list: list[np.ndarray] = [data.qvel.copy()]
    torque_list: list[np.ndarray] = [np.zeros(model.nu, dtype=float)]
    ee_list: list[np.ndarray] = [data.site_xpos[ee_site_id].copy()]

    converged = False
    converge_time: float | None = None
    converge_step: int | None = None
    step = 0

    for step in range(1, max_steps + 1):
        tau = controller.compute(
            data.qpos,
            data.qvel,
            q_target_arr,
            bias_torque=data.qfrc_bias,
        )
        data.ctrl[:] = tau
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        time_list.append(float(data.time))
        q_list.append(data.qpos.copy())
        qd_list.append(data.qvel.copy())
        torque_list.append(tau.copy())
        ee_list.append(data.site_xpos[ee_site_id].copy())

        err = q_target_arr - data.qpos
        err_norm = float(np.linalg.norm(err))
        if not converged and err_norm < error_threshold:
            converged = True
            converge_time = float(data.time)
            converge_step = step
            if stop_on_converge:
                break

    final_q = data.qpos.copy()
    final_qd = data.qvel.copy()
    final_error = q_target_arr - final_q
    final_error_norm = float(np.linalg.norm(final_error))
    final_max_abs_error = float(np.max(np.abs(final_error)))
    final_ee_position = data.site_xpos[ee_site_id].copy()

    return SimulationResult(
        use_gravity_comp=controller.use_gravity_comp,
        converged=converged,
        converge_time=converge_time,
        converge_step=converge_step,
        elapsed_time=float(data.time),
        steps=step,
        final_q=final_q,
        final_qd=final_qd,
        final_error=final_error,
        final_error_norm=final_error_norm,
        final_max_abs_error=final_max_abs_error,
        final_ee_position=final_ee_position,
        time_history=np.asarray(time_list, dtype=float),
        q_history=np.asarray(q_list, dtype=float),
        qd_history=np.asarray(qd_list, dtype=float),
        torque_history=np.asarray(torque_list, dtype=float),
        ee_history=np.asarray(ee_list, dtype=float),
    )
