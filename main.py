"""CLI entry point for the vertical 2-DOF planar robotic arm MuJoCo simulation."""

from __future__ import annotations

import argparse
from pathlib import Path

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
from visualization import launch_viewer, plot_comparison, save_demo_gif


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
    status = "已收敛 (Converged)" if result.converged else "未收敛 - 达到 5.0 s 上限 (Gravity Sag)"

    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)
    print(f"控制方式              : {mode_name}")
    print(f"目标关节角度 q_target : {np.array2string(q_target, precision=4)} rad")
    print(f"PD 参数               : Kp={kp}, Kd={kd}")
    print(f"仿真步长 dt           : {timestep * 1000:.1f} ms")
    print(f"收敛状态              : {status}")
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
        help="Disable gravity compensation to run pure PD under gravity",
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

    # Requirement (1): Load model, print and return joint count, names, and limits
    model = load_model(DEFAULT_MODEL_PATH)
    joint_info = get_joint_info(model, verbose=True)

    # Requirement (2) & (3): Run 1 ms PD simulation and record final end-effector position
    controller = PDController(
        kp=args.kp,
        kd=args.kd,
        use_gravity_comp=not args.no_gravity_comp,
    )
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

    # Optional comparison experiment: PD + Gravity Comp vs Pure PD over 0..5 s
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
