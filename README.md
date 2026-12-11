# 2-DOF Planar Robotic Arm Simulation (MuJoCo)

基于 **MuJoCo** 实现的 2 自由度平面机械臂仿真项目，采用自定义 MJCF XML 模型与关节空间 PD 控制器，完整实现模型信息提取、闭环位置跟踪控制、末端笛卡尔坐标记录校验以及 5 秒稳态保持演示。

## 效果展示

### 3D 运动仿真（`0.848 s` 达标收敛，持续稳态保持至 `5.0 s`）

![3D 仿真动图](outputs/arm_demo.gif)

### 关节角跟踪、误差收敛与末端轨迹曲线（含 `5.0 s` 稳态保持）

![仿真曲线](outputs/trajectory.png)

## 需求完成情况

| 要求 | 实现方式 | 实测结果 |
| --- | --- | --- |
| 1. 打印并返回关节数量、名称、限位 | `simulation.get_joint_info(model)` 打印并返回 `JointInfo` | 2 个关节：`joint1` `[-3.141593, 3.141593] rad`、`joint2` `[-2.617994, 2.617994] rad` |
| 2. PD 控制器，1 ms 步长，误差 < 0.01 rad 或 > 5 s 停止 | `controller.PDController` + `simulation.run_pd_simulation()` | 默认模式：`dt = 1.0 ms`，`0.848 s`（848 步）收敛停止，L2 误差 `0.009986 rad`；`--full-duration` 稳态演示模式：跑满 `5.0 s`，稳态误差 `< 1e-11 rad` |
| 3. 记录并输出仿真结束时末端笛卡尔坐标 | 全程记录 `ee_history`，结束时输出 `final_ee_position` 并做解析正运动学校验 | `0.848 s` 收敛时刻：`(0.833102, 0.314145, 0.000000) m`；`5.0 s` 稳态时刻：`(0.830818, 0.319181, 0.000000) m`，均与解析 FK 完全一致 |

## 快速运行

```bash
# 安装依赖
pip install -r requirements.txt

# 1. 默认模式：严格按题意在误差 < 0.01 rad 或超过 5 s 时停止
python main.py

# 2. 稳态演示模式：跑满 5.0 s 并生成轨迹曲线图 + 3D 动图
python main.py --full-duration --plot --gif

# 3. 启动 MuJoCo 3D 交互窗口（默认跑满 5.0 s 展示收敛与稳态保持，按 R 键重播，关闭窗口退出）
python main.py --viewer

# 4. 运行单元测试（覆盖关节信息、提前收敛、5 s 超时兜底、5 s 稳态保持）
python -m unittest discover -s tests -v
```

## 实测终端输出

### 默认模式（`python main.py`）

```text
============================================================
模型关节信息 (Model Joint Info)
============================================================
关节数量 (num_joints): 2
关节名称 (joint_names): ['joint1', 'joint2']
关节限位 (joint_limits):
  - joint1: [-3.141593, 3.141593] rad ([-180.00°, 180.00°])
  - joint2: [-2.617994, 2.617994] rad ([-150.00°, 150.00°])

============================================================
PD 控制仿真结果 (PD Control Simulation Result)
============================================================
目标关节角度 q_target : [ 0.5 -0.3] rad
PD 参数               : Kp=[40.0, 18.0], Kd=[10.0, 2.8]
仿真步长 dt           : 1.0 ms
运行模式              : 误差 < 0.01 rad 或 > 5.0 s 停止
收敛状态              : 已收敛 (Converged)
首次达标时间 / 步数   : 0.848 s (848 steps)
仿真总耗时 / 步数     : 0.848 s (848 steps)
最终关节角度 q_final  : [ 0.491487 -0.294781] rad
最终关节速度 qd_final : [ 0.044519 -0.024983] rad/s
最终关节误差 e_final  : [ 0.008513 -0.005219] rad
误差 L2 范数          : 0.009986 rad (阈值 < 0.01 rad)
最大单关节绝对误差    : 0.008513 rad

============================================================
末端执行器最终笛卡尔坐标 (Final End-Effector Cartesian Position)
============================================================
MuJoCo 仿真坐标 (x, y, z): (0.833102, 0.314145, 0.000000) m
解析正运动学校验 (x, y, z): (0.833102, 0.314145, 0.000000) m
```

### 5 秒稳态演示模式（`python main.py --full-duration`）

```text
运行模式              : 跑满 5.0 s 稳态演示
收敛状态              : 已收敛 (Converged)
首次达标时间 / 步数   : 0.848 s (848 steps)
仿真总耗时 / 步数     : 5.000 s (5000 steps)
最终关节角度 q_final  : [ 0.5 -0.3] rad
误差 L2 范数          : 0.000000 rad (阈值 < 0.01 rad)
MuJoCo 仿真坐标 (x, y, z): (0.830818, 0.319181, 0.000000) m
解析正运动学校验 (x, y, z): (0.830818, 0.319181, 0.000000) m
```

## 项目结构

```text
planar_2dof_arm/
├── models/
│   └── planar_2dof_arm.xml   # 2 自由度平面机械臂 MJCF 模型 (L1=0.5m, L2=0.4m)
├── outputs/
│   ├── arm_demo.gif          # 离屏渲染生成的 5 s 3D 运动与稳态保持动图
│   └── trajectory.png        # 5 s 关节角度跟踪、误差收敛与末端 XY 轨迹图
├── tests/
│   └── test_simulation.py    # 单元测试（4 项用例）
├── controller.py             # 关节空间 PD 控制器
├── simulation.py             # 模型加载、关节信息提取、1 ms 闭环仿真与解析 FK 校验
├── main.py                   # 命令行入口（支持 --full-duration / --plot / --gif / --viewer）
├── requirements.txt          # Python 依赖
├── .gitignore
└── README.md
```

## 设计说明

- **运动平面与模型**：机械臂在水平 X-Y 平面内运动（关节轴均为 Z 轴），重力垂直于运动平面，因此纯关节空间 PD 控制无重力静差；连杆长度 $L_1 = 0.5\text{ m}$、$L_2 = 0.4\text{ m}$，积分器采用 4 阶 Runge-Kutta（RK4），仿真步长固定为 `1 ms`。
- **PD 参数整定**：按两连杆等效惯量配比选取 $K_p = [40.0, 18.0]$、$K_d = [10.0, 2.8]$，实现近似临界阻尼的无超调平滑收敛。
- **正运动学校验**：每步积分后调用 `mj_kinematics` 同步刷新 `site_xpos`，并在仿真结束后使用解析公式 $x = L_1\cos q_1 + L_2\cos(q_1+q_2),\ y = L_1\sin q_1 + L_2\sin(q_1+q_2)$ 与 MuJoCo 坐标交叉验证。
