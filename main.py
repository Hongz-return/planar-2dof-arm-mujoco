"""Main entry point for the vertical 2-DOF planar robotic arm MuJoCo simulation."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from controller import PDController
from simulation import (
    DEFAULT_MODEL_PATH,
    SimulationResult,
    analytical_forward_kinematics,
    get_joint_info,
    load_model,
    run_pd_simulation,
)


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
    cam.lookat[:] = [0.42, 0.0, 0.88]
    cam.distance = 2.2
    cam.elevation = -14.0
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
    mode_tag = "PD + Gravity Comp" if result.use_gravity_comp else "Pure PD (No Grav Comp)"

    with mujoco.Renderer(model, height=440, width=640) as renderer:
        for idx in indices:
            data.qpos[:] = result.q_history[idx]
            data.qvel[:] = result.qd_history[idx]
            mujoco.mj_forward(model, data)

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            img = Image.fromarray(rgb)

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
    """Interactive MuJoCo 3D viewer with live Replay (R) and Gravity-Comp toggle (G)."""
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
            viewer.cam.lookat[:] = [0.42, 0.0, 0.88]
            viewer.cam.distance = 2.2
            viewer.cam.elevation = -14.0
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


def print_result_summary(
    title: str,
    result: SimulationResult,
    q_target: np.ndarray,
    kp: list[float],
    kd: list[float],
    timestep: float,
    error_threshold: float,
) -> None:
    """Print formatted simulation metrics and end-effector coordinates."""
    mode_name = "PD + 重力补偿 (qfrc_bias)" if result.use_gravity_comp else "纯 PD (无重力补偿)"
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)
    print(f"控制方式              : {mode_name}")
    print(f"目标关节角度 q_target : {np.array2string(q_target, precision=4)} rad")
    print(f"PD 参数               : Kp={kp}, Kd={kd}")
    print(f"仿真步长 dt           : {timestep * 1000:.1f} ms")
    print(f"收敛状态              : {'已收敛 (Converged)' if result.converged else '未收敛 - 达到 5.0 s 上限 (Gravity Sag)'}")
    if result.converge_time is not None:
        print(f"首次达标时间 / 步数   : {result.converge_time:.3f} s ({result.converge_step} steps)")
    print(f"仿真总耗时 / 步数     : {result.elapsed_time:.3f} s ({result.steps} steps)")
    print(f"最终关节角度 q_final  : {np.array2string(result.final_q, precision=6)} rad")
    print(f"最终关节速度 qd_final : {np.array2string(result.final_qd, precision=6)} rad/s")
    print(f"最终关节误差 e_final  : {np.array2string(result.final_error, precision=6)} rad")
    print(f"误差 L2 范数          : {result.final_error_norm:.6f} rad (阈值 < {error_threshold} rad)")
    print(f"最大单关节绝对误差    : {result.final_max_abs_error:.6f} rad")

    ee_fk = analytical_forward_kinematics(result.final_q)
    print(
        f"末端笛卡尔坐标 (MuJoCo): "
        f"({result.final_ee_position[0]:.6f}, "
        f"{result.final_ee_position[1]:.6f}, "
        f"{result.final_ee_position[2]:.6f}) m"
    )
    print(
        f"解析正运动学校验 (FK)  : "
        f"({ee_fk[0]:.6f}, {ee_fk[1]:.6f}, {ee_fk[2]:.6f}) m"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vertical 2-DOF Planar Arm MuJoCo PD Control Simulation"
    )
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
        "--no-gravity-comp",
        action="store_true",
        help="Disable gravity compensation to run pure PD control under gravity",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run pure PD under gravity and print a side-by-side comparison",
    )
    parser.add_argument(
        "--full-duration",
        action="store_true",
        help="Run the full 5.0 s instead of stopping early at error < 0.01 rad",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save Pure PD vs PD+Gravity-Comp comparison plot to outputs/trajectory.png",
    )
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Render offscreen 3D animation to outputs/arm_demo.gif",
    )
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Launch interactive MuJoCo 3D viewer (R: replay, G: toggle gravity comp)",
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

    # Task (2) & (3): Run primary simulation (default: PD + Gravity Comp, stop at < 0.01 rad or 5 s)
    use_gravity_comp = not args.no_gravity_comp
    controller = PDController(kp=args.kp, kd=args.kd, use_gravity_comp=use_gravity_comp)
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

    print_result_summary(
        title="PD 控制仿真结果 (Primary Simulation Result)",
        result=result,
        q_target=q_target,
        kp=args.kp,
        kd=args.kd,
        timestep=timestep,
        error_threshold=error_threshold,
    )

    # Side-by-side comparison: PD + Gravity Comp vs Pure PD under gravity
    if args.compare or args.plot:
        res_comp_5s = run_pd_simulation(
            model=model,
            q_target=q_target,
            q_init=(0.0, 0.0),
            timestep=timestep,
            error_threshold=error_threshold,
            max_duration=max_duration,
            controller=PDController(kp=args.kp, kd=args.kd, use_gravity_comp=True),
            stop_on_converge=False,
        )
        res_pure_5s = run_pd_simulation(
            model=model,
            q_target=q_target,
            q_init=(0.0, 0.0),
            timestep=timestep,
            error_threshold=error_threshold,
            max_duration=max_duration,
            controller=PDController(kp=args.kp, kd=args.kd, use_gravity_comp=False),
            stop_on_converge=False,
        )
        print_result_summary(
            title="对比实验：竖直平面纯 PD 控制 (Comparison: Pure PD Without Gravity Comp)",
            result=res_pure_5s,
            q_target=q_target,
            kp=args.kp,
            kd=args.kd,
            timestep=timestep,
            error_threshold=error_threshold,
        )

        if args.plot:
            out_path = Path(__file__).resolve().parent / "outputs" / "trajectory.png"
            plot_comparison(res_comp_5s, res_pure_5s, q_target, out_path)

    if args.gif:
        gif_path = Path(__file__).resolve().parent / "outputs" / "arm_demo.gif"
        save_demo_gif(model, result, q_target, gif_path)

    if args.viewer:
        launch_viewer(
            model=model,
            q_target=q_target,
            controller=controller,
            timestep=timestep,
            error_threshold=error_threshold,
            max_duration=max_duration,
            stop_on_converge=not args.full_duration,
        )

    _ = joint_info


if __name__ == "__main__":
    main()
