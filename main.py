"""Main entry point for the 2-DOF planar robotic arm MuJoCo simulation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from controller import PDController
from simulation import (
    DEFAULT_MODEL_PATH,
    analytical_forward_kinematics,
    get_joint_info,
    load_model,
    run_pd_simulation,
)


def plot_results(result, q_target: np.ndarray, output_path: Path) -> None:
    """Save joint tracking and end-effector trajectory plots."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Joint angle tracking
    ax = axes[0]
    ax.plot(result.time_history, result.q_history[:, 0], label="joint1 (q1)")
    ax.plot(result.time_history, result.q_history[:, 1], label="joint2 (q2)")
    ax.axhline(q_target[0], color="C0", linestyle="--", alpha=0.6, label=f"target q1={q_target[0]:.2f}")
    ax.axhline(q_target[1], color="C1", linestyle="--", alpha=0.6, label=f"target q2={q_target[1]:.2f}")
    if result.converge_time is not None and result.elapsed_time > result.converge_time + 0.05:
        ax.axvline(
            result.converge_time,
            color="gray",
            linestyle=":",
            alpha=0.8,
            label=f"err<0.01 @ {result.converge_time:.3f}s",
        )
    ax.set_title("Joint Angle Tracking")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Tracking error norm
    ax = axes[1]
    err_norm = np.linalg.norm(q_target - result.q_history, axis=1)
    ax.plot(result.time_history, err_norm, color="C2", label="||q_target - q||_2")
    ax.axhline(0.01, color="red", linestyle="--", alpha=0.7, label="threshold = 0.01 rad")
    if result.converge_time is not None and result.elapsed_time > result.converge_time + 0.05:
        ax.axvline(
            result.converge_time,
            color="gray",
            linestyle=":",
            alpha=0.8,
            label=f"converged ({result.converge_time:.3f}s)",
        )
    ax.set_title("Joint Error Norm")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # 3. End-effector XY path
    ax = axes[2]
    ax.plot(result.ee_history[:, 0], result.ee_history[:, 1], color="C3", label="EE trajectory")
    ax.scatter(result.ee_history[0, 0], result.ee_history[0, 1], color="green", s=50, zorder=5, label="Start")
    ax.scatter(
        result.final_ee_position[0],
        result.final_ee_position[1],
        color="red",
        s=60,
        zorder=5,
        label="Final",
    )
    ax.set_title("End-Effector Cartesian Path (X-Y)")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"\n仿真曲线已保存至: {output_path}")


def save_demo_gif(
    model: mujoco.MjModel,
    result,
    q_target: np.ndarray,
    output_path: Path,
    fps: int | None = None,
) -> None:
    """Render an offscreen 3D animation GIF of the recorded arm trajectory."""
    from PIL import Image, ImageDraw

    if fps is None:
        fps = 20 if result.elapsed_time > 2.0 else 30

    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, 0.15, 0.0]
    cam.distance = 1.55
    cam.elevation = -55.0
    cam.azimuth = 90.0

    total_frames = len(result.time_history)
    dt = float(result.time_history[1] - result.time_history[0]) if total_frames > 1 else 0.001
    stride = max(1, int(round((1.0 / fps) / dt)))
    indices = list(range(0, total_frames, stride))
    if indices[-1] != total_frames - 1:
        indices.append(total_frames - 1)

    frames: list[Image.Image] = []
    durations: list[int] = []
    frame_ms = int(round(1000 / fps))

    with mujoco.Renderer(model, height=420, width=640) as renderer:
        for idx in indices:
            data.qpos[:] = result.q_history[idx]
            data.qvel[:] = result.qd_history[idx]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            img = Image.fromarray(rgb)

            draw = ImageDraw.Draw(img, "RGBA")
            draw.rectangle([(10, 10), (265, 92)], fill=(20, 24, 30, 195))

            t_now = result.time_history[idx]
            q_now = result.q_history[idx]
            err_now = float(np.linalg.norm(q_target - q_now))
            ee_now = result.ee_history[idx]
            if err_now < 0.01:
                status = "STEADY HOLD" if result.elapsed_time > 1.5 else "CONVERGED"
            else:
                status = "TRACKING"

            lines = [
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

    # Hold first and final frame slightly longer for smoother looping
    if durations:
        durations[0] = 500
        durations[-1] = 1500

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
    stop_on_converge: bool = False,
) -> None:
    """Replay the PD control in MuJoCo's interactive viewer until closed by user.

    Runs the full 5 s duration by default in viewer mode so steady-state holding
    after convergence can be observed clearly.
    """
    import mujoco.viewer

    model.opt.timestep = timestep
    data = mujoco.MjData(model)

    state = {"replay": True}

    def reset_arm() -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[:] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)

    def key_callback(keycode: int) -> None:
        if keycode in (ord("R"), ord("r")):
            state["replay"] = True

    reset_arm()
    print("\n已打开 MuJoCo 3D 窗口（将跑满 5.0 s 展示收敛与稳态保持）：按 R 键重播，手动关闭窗口退出。")

    frame_dt = 1.0 / 60.0
    substeps = max(1, int(round(frame_dt / timestep)))
    pre_start_hold = 0.6

    with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = [0.45, 0.15, 0.0]
            viewer.cam.distance = 2.0
            viewer.cam.elevation = -55.0
            viewer.cam.azimuth = 90.0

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
                            print(
                                f"[Viewer] 已运行满 {data.time:.3f} s 稳态保持结束，"
                                f"当前误差 {float(np.linalg.norm(q_target - data.qpos)):.6f} rad"
                            )
                            break
                        data.ctrl[:] = controller.compute(data.qpos, data.qvel, q_target)
                        mujoco.mj_step(model, data)
                        err_now = float(np.linalg.norm(q_target - data.qpos))
                        if not logged_converge and err_now < error_threshold:
                            logged_converge = True
                            print(
                                f"[Viewer] t = {data.time:.3f} s 已达标（误差 {err_now:.6f} rad < {error_threshold} rad），"
                                + ("停止推进。" if stop_on_converge else "继续稳态保持至 5.0 s...")
                            )
                            if stop_on_converge:
                                running_sim = False
                                break
                    mujoco.mj_forward(model, data)

            viewer.sync()

            sleep_time = frame_dt - (time.perf_counter() - frame_start)
            if sleep_time > 0:
                time.sleep(sleep_time)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2-DOF Planar Arm MuJoCo PD Control Simulation")
    parser.add_argument(
        "--target",
        type=float,
        nargs=2,
        default=[0.5, -0.3],
        metavar=("Q1", "Q2"),
        help="Target joint angles in radians (default: 0.5 -0.3)",
    )
    parser.add_argument(
        "--kp",
        type=float,
        nargs=2,
        default=[40.0, 18.0],
        metavar=("KP1", "KP2"),
        help="Proportional gains (default: 40.0 18.0)",
    )
    parser.add_argument(
        "--kd",
        type=float,
        nargs=2,
        default=[10.0, 2.8],
        metavar=("KD1", "KD2"),
        help="Derivative gains (default: 10.0 2.8)",
    )
    parser.add_argument(
        "--full-duration",
        action="store_true",
        help="Continue simulating the full 5.0 s after convergence to inspect steady-state holding",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save simulation trajectory plot to outputs/trajectory.png",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Render offscreen 3D simulation animation to outputs/arm_demo.gif",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive MuJoCo 3D viewer after headless simulation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    q_target = np.asarray(args.target, dtype=float)
    timestep = 0.001
    error_threshold = 0.01
    max_duration = 5.0

    # Load model & Task (1): print and return joint info
    model = load_model(DEFAULT_MODEL_PATH)
    joint_info = get_joint_info(model, verbose=True)

    # Task (2): PD controller simulation
    controller = PDController(kp=args.kp, kd=args.kd)
    result = run_pd_simulation(
        model=model,
        q_target=q_target,
        q_init=(0.0, 0.0),
        timestep=timestep,
        error_threshold=error_threshold,
        max_duration=max_duration,
        controller=controller,
        stop_on_converge=not args.full_duration,
    )

    print("\n" + "=" * 60)
    print("PD 控制仿真结果 (PD Control Simulation Result)")
    print("=" * 60)
    print(f"目标关节角度 q_target : {np.array2string(q_target, precision=4)} rad")
    print(f"PD 参数               : Kp={args.kp}, Kd={args.kd}")
    print(f"仿真步长 dt           : {timestep * 1000:.1f} ms")
    print(f"运行模式              : {'跑满 5.0 s 稳态演示' if args.full_duration else '误差 < 0.01 rad 或 > 5.0 s 停止'}")
    print(f"收敛状态              : {'已收敛 (Converged)' if result.converged else '达到最大仿真时间 (Timeout)'}")
    if result.converge_time is not None:
        print(f"首次达标时间 / 步数   : {result.converge_time:.3f} s ({result.converge_step} steps)")
    print(f"仿真总耗时 / 步数     : {result.elapsed_time:.3f} s ({result.steps} steps)")
    print(f"最终关节角度 q_final  : {np.array2string(result.final_q, precision=6)} rad")
    print(f"最终关节速度 qd_final : {np.array2string(result.final_qd, precision=6)} rad/s")
    print(f"最终关节误差 e_final  : {np.array2string(result.final_error, precision=6)} rad")
    print(f"误差 L2 范数          : {result.final_error_norm:.6f} rad (阈值 < {error_threshold} rad)")
    print(f"最大单关节绝对误差    : {result.final_max_abs_error:.6f} rad")

    # Task (3): End-effector Cartesian coordinates at the end of simulation
    ee_fk = analytical_forward_kinematics(result.final_q)
    print("\n" + "=" * 60)
    print("末端执行器最终笛卡尔坐标 (Final End-Effector Cartesian Position)")
    print("=" * 60)
    print(
        f"MuJoCo 仿真坐标 (x, y, z): "
        f"({result.final_ee_position[0]:.6f}, "
        f"{result.final_ee_position[1]:.6f}, "
        f"{result.final_ee_position[2]:.6f}) m"
    )
    print(
        f"解析正运动学校验 (x, y, z): "
        f"({ee_fk[0]:.6f}, {ee_fk[1]:.6f}, {ee_fk[2]:.6f}) m"
    )

    if args.plot:
        out_path = Path(__file__).resolve().parent / "outputs" / "trajectory.png"
        plot_results(result, q_target, out_path)

    if args.gif:
        gif_path = Path(__file__).resolve().parent / "outputs" / "arm_demo.gif"
        save_demo_gif(model, result, q_target, gif_path)

    if args.viewer:
        launch_viewer(model, q_target, controller, timestep, error_threshold, max_duration)

    # Keep joint_info explicitly referenced for clarity
    _ = joint_info


if __name__ == "__main__":
    main()
