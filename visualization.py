"""Visualization helpers: comparison plots, offscreen GIF rendering, and 3D viewer."""

from __future__ import annotations

import time
from pathlib import Path

import mujoco
import numpy as np

from controller import PDController
from simulation import SimulationResult, analytical_forward_kinematics

DEFAULT_CAMERA = {
    "lookat": [0.42, 0.0, 0.88],
    "distance": 2.2,
    "elevation": -14.0,
    "azimuth": 90.0,
}


def _configure_camera(cam: mujoco.MjvCamera) -> None:
    """Apply consistent side-front framing for the vertical X-Z planar arm."""
    cam.lookat[:] = DEFAULT_CAMERA["lookat"]
    cam.distance = DEFAULT_CAMERA["distance"]
    cam.elevation = DEFAULT_CAMERA["elevation"]
    cam.azimuth = DEFAULT_CAMERA["azimuth"]


def plot_comparison(
    res_comp: SimulationResult,
    res_pure: SimulationResult,
    q_target: np.ndarray,
    output_path: Path,
) -> None:
    """Save side-by-side comparison of PD + Gravity Compensation vs Pure PD."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # 1. Joint angle tracking comparison
    ax = axes[0]
    ax.plot(res_comp.time_history, res_comp.q_history[:, 0], color="C0", lw=2.0, label="PD+G: q1")
    ax.plot(res_comp.time_history, res_comp.q_history[:, 1], color="C1", lw=2.0, label="PD+G: q2")
    ax.plot(
        res_pure.time_history,
        res_pure.q_history[:, 0],
        color="C0",
        lw=1.6,
        linestyle="--",
        alpha=0.75,
        label="Pure PD: q1 (gravity sag)",
    )
    ax.plot(
        res_pure.time_history,
        res_pure.q_history[:, 1],
        color="C1",
        lw=1.6,
        linestyle="--",
        alpha=0.75,
        label="Pure PD: q2 (gravity sag)",
    )
    ax.axhline(q_target[0], color="C0", linestyle=":", alpha=0.55)
    ax.axhline(q_target[1], color="C1", linestyle=":", alpha=0.55)
    if res_comp.converge_time is not None:
        ax.axvline(
            res_comp.converge_time,
            color="gray",
            linestyle=":",
            alpha=0.8,
            label=f"PD+G <0.01 @ {res_comp.converge_time:.3f}s",
        )
    ax.set_title("Joint Angle Tracking (Vertical X-Z Plane)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")

    # 2. Tracking error norm comparison
    ax = axes[1]
    err_comp = np.linalg.norm(q_target - res_comp.q_history, axis=1)
    err_pure = np.linalg.norm(q_target - res_pure.q_history, axis=1)
    ax.plot(res_comp.time_history, err_comp, color="C2", lw=2.0, label="PD + Gravity Comp")
    ax.plot(
        res_pure.time_history,
        err_pure,
        color="C3",
        lw=1.8,
        linestyle="--",
        label=f"Pure PD (steady err={res_pure.final_error_norm:.3f} rad)",
    )
    ax.axhline(0.01, color="black", linestyle="--", alpha=0.65, label="threshold = 0.01 rad")
    if res_comp.converge_time is not None:
        ax.axvline(res_comp.converge_time, color="gray", linestyle=":", alpha=0.8)
    ax.set_title("Joint Error Norm ||q_target - q||_2")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. End-effector vertical X-Z Cartesian path comparison
    ax = axes[2]
    ee_target = analytical_forward_kinematics(q_target)
    ax.plot(
        res_comp.ee_history[:, 0],
        res_comp.ee_history[:, 2],
        color="C2",
        lw=2.0,
        label="PD + Gravity Comp",
    )
    ax.plot(
        res_pure.ee_history[:, 0],
        res_pure.ee_history[:, 2],
        color="C3",
        lw=1.8,
        linestyle="--",
        label="Pure PD (gravity sag)",
    )
    ax.scatter(
        res_comp.ee_history[0, 0],
        res_comp.ee_history[0, 2],
        color="gray",
        s=45,
        zorder=5,
        label="Start (q=[0, 0])",
    )
    ax.scatter(
        ee_target[0],
        ee_target[2],
        color="black",
        marker="*",
        s=110,
        zorder=6,
        label="Target EE",
    )
    ax.scatter(
        res_pure.final_ee_position[0],
        res_pure.final_ee_position[2],
        color="C3",
        s=50,
        zorder=5,
        label="Pure PD Final",
    )
    ax.set_title("End-Effector Path in Vertical X-Z Plane")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Z (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\n纯 PD 与 PD+重力补偿对比曲线已保存至: {output_path}")


def save_demo_gif(
    model: mujoco.MjModel,
    result: SimulationResult,
    q_target: np.ndarray,
    output_path: Path,
    fps: int = 30,
) -> None:
    """Render an offscreen 3D animation GIF of the vertical arm trajectory."""
    from PIL import Image, ImageDraw

    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    _configure_camera(cam)

    total_frames = len(result.time_history)
    dt = float(result.time_history[1] - result.time_history[0]) if total_frames > 1 else 0.001
    stride = max(1, int(round((1.0 / fps) / dt)))
    indices = list(range(0, total_frames, stride))
    if indices[-1] != total_frames - 1:
        indices.append(total_frames - 1)

    frames: list[Image.Image] = []
    durations: list[int] = []
    frame_ms = int(round(1000 / fps))
    mode_tag = "PD + Gravity Comp" if result.use_gravity_comp else "Pure PD (No Grav Comp)"

    with mujoco.Renderer(model, height=440, width=640) as renderer:
        for idx in indices:
            data.qpos[:] = result.q_history[idx]
            data.qvel[:] = result.qd_history[idx]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=cam)
            img = Image.fromarray(renderer.render())

            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([(10, 10), (285, 110)], fill=(20, 24, 30, 200))

            t_now = result.time_history[idx]
            q_now = result.q_history[idx]
            err_now = float(np.linalg.norm(q_target - q_now))
            ee_now = result.ee_history[idx]
            status = "CONVERGED" if err_now < 0.01 else "TRACKING"

            lines = [
                f"Mode: {mode_tag}  (g = -9.81)",
                f"t = {t_now:.3f} s   [{status}]",
                f"q = [{q_now[0]:+.3f}, {q_now[1]:+.3f}] rad",
                f"||q_target - q|| = {err_now:.5f} rad",
                f"EE = ({ee_now[0]:.3f}, {ee_now[1]:.3f}, {ee_now[2]:.3f}) m",
            ]
            y_pos = 16
            for line in lines:
                draw.text((18, y_pos), line, fill=(245, 248, 252, 255))
                y_pos += 18

            frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
            durations.append(frame_ms)

    if durations:
        durations[0] = 500
        durations[-1] = 1600

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        output_path,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"3D 仿真动图已保存至: {output_path}")


def launch_viewer(
    model: mujoco.MjModel,
    q_target: np.ndarray,
    controller: PDController,
    timestep: float,
    error_threshold: float,
    max_duration: float,
    stop_on_converge: bool = True,
) -> None:
    """Interactive MuJoCo 3D viewer with Replay (R) and Gravity-Comp toggle (G)."""
    import mujoco.viewer

    model.opt.timestep = timestep
    data = mujoco.MjData(model)

    state = {
        "replay": True,
        "use_gravity_comp": controller.use_gravity_comp,
    }

    def reset_arm() -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def key_callback(keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            state["replay"] = True
        elif keycode in (ord("G"), ord("g")):
            state["use_gravity_comp"] = not state["use_gravity_comp"]
            controller.use_gravity_comp = state["use_gravity_comp"]
            mode_str = "PD + 重力补偿" if state["use_gravity_comp"] else "纯 PD（无重力补偿）"
            print(f"\n[Viewer] 已切换控制模式 -> {mode_str}，重新开始演示...")
            state["replay"] = True

    reset_arm()
    mode_str = "PD + 重力补偿" if controller.use_gravity_comp else "纯 PD（无重力补偿）"
    print(
        f"\n已打开 MuJoCo 3D 窗口（当前模式：{mode_str}）："
        "按 R 键重播，按 G 键切换纯 PD / 重力补偿对比，手动关闭窗口退出。"
    )

    frame_dt = 1.0 / 60.0
    substeps = max(1, int(round(frame_dt / timestep)))
    pre_start_hold = 0.5

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            _configure_camera(viewer.cam)

        running_sim = False
        hold_until = 0.0
        logged_converge = False

        while viewer.is_running():
            frame_start = time.perf_counter()

            if state["replay"]:
                state["replay"] = False
                logged_converge = False
                with viewer.lock():
                    reset_arm()
                running_sim = True
                hold_until = frame_start + pre_start_hold

            if running_sim and frame_start >= hold_until:
                with viewer.lock():
                    for _ in range(substeps):
                        if data.time >= max_duration:
                            running_sim = False
                            err_end = float(np.linalg.norm(q_target - data.qpos))
                            print(
                                f"[Viewer] 到达最大仿真时间 {data.time:.3f} s 停止，"
                                f"最终误差 {err_end:.6f} rad"
                            )
                            break
                        data.ctrl[:] = controller.compute(
                            data.qpos,
                            data.qvel,
                            q_target,
                            bias_torque=data.qfrc_bias,
                        )
                        mujoco.mj_step(model, data)
                        mujoco.mj_forward(model, data)
                        err_now = float(np.linalg.norm(q_target - data.qpos))
                        if not logged_converge and err_now < error_threshold:
                            logged_converge = True
                            print(
                                f"[Viewer] t = {data.time:.3f} s 已收敛停止"
                                f"（误差 {err_now:.6f} rad < {error_threshold} rad）。"
                            )
                            if stop_on_converge:
                                running_sim = False
                                break

            viewer.sync()

            sleep_time = frame_dt - (time.perf_counter() - frame_start)
            if sleep_time > 0:
                time.sleep(sleep_time)
