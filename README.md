# 2-DOF Planar Robotic Arm Simulation (MuJoCo)

基于 **MuJoCo** 构建的**竖直平面（X-Z 平面）受重力 2 自由度机械臂**仿真项目，实现模型关节信息提取、1 ms 步长 PD + 重力补偿控制、末端笛卡尔坐标记录校验，以及纯 PD 重力下垂静差对比实验。

---

## 一览：任务要求与实测结果

| 题目要求 | 核心实现 | 实测结果 |
| --- | --- | --- |
| **(1) 打印并返回关节数量、名称、限位** | `simulation.get_joint_info(model)` | 2 个关节：`joint1` `[-3.141593, 3.141593] rad`、`joint2` `[-2.617994, 2.617994] rad` |
| **(2) PD 控制器，`q_target=[0.5, -0.3]`，`dt=1 ms`，误差 `< 0.01 rad` 或 `> 5 s` 停止** | `controller.PDController` + `simulation.run_pd_simulation()` | **PD + 重力补偿**：`0.848 s`（848 步）收敛即停，L2 误差 `0.009975 rad`（单关节最大 `0.008528 rad`）<br>**纯 PD（对比）**：受重力下垂产生 `0.215412 rad` 稳态静差，于 `5.000 s` 超时停止 |
| **(3) 记录并输出仿真结束时末端笛卡尔坐标** | 全程记录 `ee_history`，结束输出 `final_ee_position` 并做解析 FK 校验 | **MuJoCo 仿真**：`(0.833111, 0.000000, 1.314115) m`<br>**解析 FK 校验**：`(0.833111, 0.000000, 1.314115) m`（完全一致） |

---

## 效果展示

### 1. 3D 运动仿真（重力场 `g = -9.81 m/s²`，`0.848 s` 达标停止）

![3D 仿真动图](outputs/arm_demo.gif)

### 2. 纯 PD vs PD + 重力补偿对比曲线

![纯 PD 与 PD+重力补偿对比曲线](outputs/trajectory.png)

> **看图导览**：**实线**为 PD + 重力补偿（`PD+G`），**虚线**为纯 PD（`Pure PD`），**灰色竖线**为 `0.848 s` 达标时刻。
> - **左图（关节角）**：实线平滑贴合目标 `0.5 / -0.3 rad`；虚线因自重下垂卡在 `0.30 / -0.39 rad`。
> - **中图（总误差）**：绿色实线在 `0.848 s` 穿过 `0.01 rad` 阈值线并归零；红色虚线停滞在 `0.215 rad` 无法达标。
> - **右图（末端轨迹）**：绿色实线从灰点精准抬升至目标黑五角星；红色虚线停在红点，比目标低约 `20 cm`。

---

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行默认仿真（打印关节信息、0.848 s 收敛结果与末端坐标）
python main.py

# 运行纯 PD vs 重力补偿对比，并重新生成曲线图与 3D 动图
python main.py --compare --plot --gif

# 打开 3D 交互窗口（按 R 重播，按 G 实时切换纯 PD / 重力补偿）
python main.py --viewer

# 运行全部 4 项单元测试
python -m unittest discover -s tests -v
```

<details>
<summary>点击展开完整终端实测输出（<code>python main.py --compare</code>）</summary>

```text
================================================================
模型关节信息 (Model Joint Info)
================================================================
关节数量 (num_joints): 2
关节名称 (joint_names): ['joint1', 'joint2']
关节限位 (joint_limits):
  - joint1: [-3.141593, 3.141593] rad ([-180.00°, 180.00°])
  - joint2: [-2.617994, 2.617994] rad ([-150.00°, 150.00°])

================================================================
PD 控制仿真结果 (Primary Simulation Result)
================================================================
控制方式              : PD + 重力补偿 (qfrc_bias)
目标关节角度 q_target : [ 0.5 -0.3] rad
PD 参数               : Kp=[40.0, 18.0], Kd=[10.0, 2.8]
仿真步长 dt           : 1.0 ms
收敛状态              : 已收敛 (Converged)
首次达标时间 / 步数   : 0.848 s (848 steps)
仿真总耗时 / 步数     : 0.848 s (848 steps)
最终关节角度 q_final  : [ 0.491472 -0.294825] rad
最终关节速度 qd_final : [ 0.044674 -0.024615] rad/s
最终关节误差 e_final  : [ 0.008528 -0.005175] rad
误差 L2 范数          : 0.009975 rad (阈值 < 0.01 rad)
最大单关节绝对误差    : 0.008528 rad
末端笛卡尔坐标 (MuJoCo): (0.833111, 0.000000, 1.314115) m
解析正运动学校验 (FK)  : (0.833111, 0.000000, 1.314115) m

================================================================
对比实验：竖直平面纯 PD 控制 (Comparison: Pure PD Without Gravity Comp)
================================================================
控制方式              : 纯 PD (无重力补偿)
目标关节角度 q_target : [ 0.5 -0.3] rad
PD 参数               : Kp=[40.0, 18.0], Kd=[10.0, 2.8]
仿真步长 dt           : 1.0 ms
收敛状态              : 未收敛 - 达到 5.0 s 上限 (Gravity Sag)
仿真总耗时 / 步数     : 5.000 s (5000 steps)
最终关节角度 q_final  : [ 0.30289  -0.386893] rad
最终关节误差 e_final  : [0.19711  0.086893] rad
误差 L2 范数          : 0.215412 rad (阈值 < 0.01 rad)
末端笛卡尔坐标 (MuJoCo): (0.875829, 0.000000, 1.115579) m
解析正运动学校验 (FK)  : (0.875829, 0.000000, 1.115579) m
```

</details>

---

## 仓库结构与模块职责

| 文件 / 目录 | 职责说明 |
| --- | --- |
| `models/planar_2dof_arm.xml` | 竖直 X-Z 平面 2 自由度机械臂 MJCF 模型（$L_1=0.5\text{ m}, m_1=1.0\text{ kg}$；$L_2=0.4\text{ m}, m_2=0.8\text{ kg}$；基座高 $1.0\text{ m}$；RK4 积分器，`dt=1 ms`） |
| `controller.py` | 关节空间 `PDController`，支持开关重力/偏置力补偿 |
| `simulation.py` | 模型加载、关节信息提取 `get_joint_info`、1 ms 闭环仿真 `run_pd_simulation` 与解析正运动学 `analytical_forward_kinematics` |
| `visualization.py` | 对比曲线绘制、离屏 3D GIF 渲染与交互式 MuJoCo 窗口 |
| `main.py` | 简洁命令行入口，串联全部任务与可选对比/可视化参数 |
| `tests/test_simulation.py` | 4 项单元测试（关节信息、PD+G 收敛与 FK 校验、纯 PD 重力静差超时、5 s 稳态保持） |
| `outputs/` | 预生成的 3D 动图 `arm_demo.gif` 与对比曲线 `trajectory.png` |

---

## 核心控制与物理说明

- **重力静差与动力学补偿**：竖直平面内连杆自重对第一关节产生约 $7.9\text{ N}\cdot\text{m}$ 重力矩。纯 PD 在中等刚度 $K_p=[40, 18], K_d=[10, 2.8]$ 下存在约 $0.215\text{ rad}$ 静差；叠加 MuJoCo 逆动力学偏置项 `data.qfrc_bias` 构成经典 **PD + Gravity Compensation** 控制律 $\tau = K_p(q_{\text{target}} - q) - K_d\dot{q} + C(q,\dot{q})\dot{q} + g(q)$，即可在温和增益下无超调、零静差收敛。
- **正运动学校验**：每步调用 `mj_forward` 刷新 `site_xpos` 与 `qfrc_bias`，仿真结束时使用解析公式 $x = L_1\cos q_1 + L_2\cos(q_1+q_2),\ y = 0,\ z = z_0 + L_1\sin q_1 + L_2\sin(q_1+q_2)$ 与 MuJoCo 坐标交叉验证。
