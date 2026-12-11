# 2-DOF Planar Robotic Arm Simulation (MuJoCo)

基于 **MuJoCo** 实现的**竖直平面（X-Z 平面）受重力 2 自由度平面机械臂**仿真项目，采用自定义 MJCF XML 模型与关节空间 **PD + 重力补偿**控制器，并附带**纯 PD 与 PD+重力补偿对比实验**，直观展示重力引起的稳态静差成因与动力学前馈补偿效果。

## 效果展示

### 3D 运动仿真（竖直平面重力场 `g = -9.81 m/s²`，PD + 重力补偿在 `0.848 s` 收敛）

![3D 仿真动图](outputs/arm_demo.gif)

### 纯 PD（重力下垂静差）vs PD + 重力补偿（无静差收敛）对比曲线

![对比曲线](outputs/trajectory.png)

## 需求完成情况与对比数据

| 要求 / 对比项 | 实现方式 | 实测结果 |
| --- | --- | --- |
| 1. 打印并返回关节数量、名称、限位 | `simulation.get_joint_info(model)` 打印并返回 `JointInfo` | 2 个关节：`joint1` `[-3.141593, 3.141593] rad`、`joint2` `[-2.617994, 2.617994] rad` |
| 2. PD 控制（默认 PD + 重力补偿） | `controller.PDController(use_gravity_comp=True)`，`dt = 1.0 ms` | `0.848 s`（848 步）收敛停止，无超调，L2 误差 `0.009975 rad < 0.01 rad`（单关节最大误差 `0.008528 rad`） |
| 2（对比）. 竖直平面纯 PD（无重力补偿） | `controller.PDController(use_gravity_comp=False)`，相同增益 `Kp=[40, 18], Kd=[10, 2.8]` | 受连杆重力矩下垂，稳态停在 `[0.302890, -0.386893] rad`，L2 误差 `0.215412 rad`，触发 `5.0 s` 超时停止 |
| 3. 记录并输出仿真结束时末端笛卡尔坐标 | 全程记录 `ee_history`，结束输出 `final_ee_position` 并做解析 FK 校验 | PD+G 结束坐标 `(0.833111, 0.000000, 1.314115) m`；纯 PD 结束坐标 `(0.875829, 0.000000, 1.115579) m`（下垂约 20 cm），均与解析 FK 完全一致 |

## 快速运行

```bash
# 安装依赖
pip install -r requirements.txt

# 1. 默认仿真（PD + 重力补偿，误差 < 0.01 rad 或 > 5 s 停止）
python main.py

# 2. 打印 PD + 重力补偿 vs 纯 PD 对比，并生成对比曲线图与 3D 动图
python main.py --compare --plot --gif

# 3. 单独运行竖直平面纯 PD（观察重力静差与 5 s 超时保护）
python main.py --no-gravity-comp

# 4. 启动 MuJoCo 3D 交互窗口（按 R 重播，按 G 实时切换纯 PD / 重力补偿对比）
python main.py --viewer

# 5. 运行单元测试（4 项用例全覆盖）
python -m unittest discover -s tests -v
```

## 实测终端输出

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

## 项目结构

```text
planar_2dof_arm/
├── models/
│   └── planar_2dof_arm.xml   # 竖直 X-Z 平面 2 自由度机械臂 MJCF 模型 (L1=0.5m, L2=0.4m, 基座高 1.0m)
├── outputs/
│   ├── arm_demo.gif          # 离屏渲染生成的竖直平面 3D 运动动图
│   └── trajectory.png        # 纯 PD vs PD+重力补偿 3 联对比曲线图
├── tests/
│   └── test_simulation.py    # 单元测试（关节信息、PD+G 收敛与 FK 校验、纯 PD 重力静差超时、5s 稳态保持）
├── controller.py             # 关节空间 PD 控制器（支持可选重力/偏置力补偿）
├── simulation.py             # 模型加载、关节信息提取、1 ms 闭环仿真与竖直平面解析 FK 校验
├── main.py                   # 命令行入口（支持 --compare / --no-gravity-comp / --plot / --gif / --viewer）
├── requirements.txt          # Python 依赖
├── .gitignore
└── README.md
```

## 控制与物理设计说明

- **竖直平面受重力动力学**：机械臂基座安装于高度 $z_0 = 1.0\text{ m}$ 处，两根连杆（$L_1 = 0.5\text{ m}, m_1 = 1.0\text{ kg}$；$L_2 = 0.4\text{ m}, m_2 = 0.8\text{ kg}$）绕 `-Y` 轴在竖直 X-Z 平面旋转（正角度向上抬升），重力 $g = -9.81\text{ m/s}^2$ 直接作用于关节，积分器采用 RK4，步长 `1 ms`。
- **重力静差与动力学补偿**：在目标姿态附近，自重对第一关节产生约 $7.9\text{ N}\cdot\text{m}$ 重力矩。纯 PD 在中等刚度 $K_p = [40, 18]$ 下平衡时存在约 $0.215\text{ rad}$ 的稳态静差；叠加 MuJoCo 逆动力学偏置项 `data.qfrc_bias`（重力 + 科氏/离心力）构成经典 **PD + Gravity Compensation** 控制律 $\tau = K_p(q_{\text{target}} - q) - K_d\dot{q} + C(q,\dot{q})\dot{q} + g(q)$，即可在相同温和增益下无超调、零静差收敛。
- **正运动学校验**：每步调用 `mj_forward` 同步更新 `site_xpos` 与 `qfrc_bias`，结束时用竖直平面解析正运动学 $x = L_1\cos q_1 + L_2\cos(q_1+q_2),\ y = 0,\ z = z_0 + L_1\sin q_1 + L_2\sin(q_1+q_2)$ 与 MuJoCo 仿真坐标交叉校验。
