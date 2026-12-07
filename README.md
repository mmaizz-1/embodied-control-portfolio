# Full-Stack Embodied Intelligence & Compliant Control Portfolio

> **Research Group**: Mechanical Automation & Intelligent Control (Wheeled-Legged Quadrupeds | Collaborative Arms | Dexterous Hands)
> **Verification Standard**: 100% locally reproduced in MuJoCo / PyTorch / SciPy with zero fabricated metrics.

## Verified Algorithm & Control Benchmarks

| Date | Track | Experiment | Verdict | Key Quantitative Result | Source Code |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-08 | `mpc_arm_compliance` | **全栈耦合验证：四轮足 2.6-4.3 Hz 颠簸下仿生 VOR 主动感知头部 + 基座前馈移动接触 MPC** | `VERIFIED` | VOR Gaze RMS: 0.1248 deg (-97.84% vs Fixed 5.7777 deg), Force RMSE: 2.8765 N (-90.5% vs Blind 30.291 N, Fixed-Head MPC 3.2985 N), Contact Loss: 1.76%, Solve: 0.4207 ms | [`benchmarks/mpc_arm_compliance/exp08_vor_head_mobile_contact_mpc.py`](benchmarks/mpc_arm_compliance/exp08_vor_head_mobile_contact_mpc.py) |
| 2026-12-07 | `mpc_arm_compliance` | **构型依赖曲柄机构操作（CoRL 2026 复现与升级）：滚动局部约束分解阻抗 MPC vs 静态包络 CDIC vs 各向同性阻抗** | `VERIFIED` | Rolling CDIC-MPC ICF: 1.7927 Ns (0.1x of Iso 17.9569 Ns, vs CoRL26 Static-Env 1.0x), 95th-Pct Force: 1.9717 N (vs Iso 9.8243 N), Sweep: 79.82 deg (99.5%), Solve: 0.1982 ms | [`benchmarks/mpc_arm_compliance/exp07_constraint_decomposed_mpc_articulated.py`](benchmarks/mpc_arm_compliance/exp07_constraint_decomposed_mpc_articulated.py) |
| 2026-12-07 | `zeroshot_ik_force` | **跨 12 种随机 5/6/7-DOF 空间构型机械臂：Zero-Shot 旋量微分 IK + 惯量一致零空间力柔顺 vs 刚性伪逆关节 PD（肘部 20 N 外推抗扰）** | `VERIFIED` | 12 Unseen 5-7DoF Arms Zero-Shot EE RMSE: 6.345 mm (vs Rigid 86.952 mm), Elbow Compliant Yield: 52.8 mm (vs Rigid 103.62 mm), Peak Torque: 32.991 Nm (vs 55.0 Nm), Solve: 0.3379 ms | [`benchmarks/zeroshot_ik_force/exp06_zeroshot_ik_nullspace_compliance.py`](benchmarks/zeroshot_ik_force/exp06_zeroshot_ik_nullspace_compliance.py) |
| 2026-12-07 | `dexhand_ppo_force` | **3 指 6-DOF 灵巧手易碎纸杯（<9 N 红线）抗 +300g 动态加米冲击：非对称摩擦锥触觉切向力 PPO vs 恒力轻握/紧握** | `VERIFIED` | Safe Retention: 100.0% (0% Crush, 0% Drop across unseen mu=0.38..0.72; Peak Fn: 6.478 N < 9N, Slip: 16.0 mm) vs Gentle (100.0% Drop) & Firm (100.0% Crush), Infer: 0.3543 ms | [`benchmarks/dexhand_ppo_force/exp05_dexhand_shear_ppo_fragile_grasp.py`](benchmarks/dexhand_ppo_force/exp05_dexhand_shear_ppo_fragile_grasp.py) |
| 2026-12-07 | `mpc_arm_compliance` | **3-DOF 协作臂未知高刚度（~25 kN/m）提前碰撞：PACIC 无反射率依赖前瞻虚拟阻尼 + 能量罐 MPC vs 无接近觉 MPC** | `VERIFIED` | Peak Force: 12.5106 N (Overshoot 4.25%, Gray3-30%: 12.5107 N / 4.26%) vs No-Proximity 59.5693 N (Overshoot 396.41%), Steady RMSE: 0.0022 N, Solve: 0.8386 ms | [`benchmarks/mpc_arm_compliance/exp04_pacic_preemptive_mpc_contact.py`](benchmarks/mpc_arm_compliance/exp04_pacic_preemptive_mpc_contact.py) |
| 2026-12-07 | `wheeled_legged_stiffness` | **16-kg 四轮足矢状面越障：各向异性刚度椭球调制策略 vs 固定高增益关节 PD 策略（8 cm 减速带冲击与 COT 对照）** | `VERIFIED` | Pitch Acc RMS: 5.0919 rad/s^2 (-67.3% vs Fixed-PD 15.5735), Max Pitch: 7.188 deg (vs 14.187 deg), COT_mech: 0.2059 (vs 0.2375), Solve: 0.1885 ms | [`benchmarks/wheeled_legged_stiffness/exp03_wheeled_legged_stiffness_ellipsoid.py`](benchmarks/wheeled_legged_stiffness/exp03_wheeled_legged_stiffness_ellipsoid.py) |
| 2026-12-07 | `mpc_arm_compliance` | **3-DOF 协作臂软着陆柔顺力控：能量罐动能限幅 + S 曲线过渡实时 MPC + Zero-Shot DLS（解决 Exp01 接触冲击异常）** | `VERIFIED` | Steady RMSE: 0.0006 N, Peak Force: 12.8059 N (Overshoot: 6.72% vs Exp01 207.18%), Solve: 0.8444 ms | [`benchmarks/mpc_arm_compliance/exp02_energy_damped_soft_landing_mpc.py`](benchmarks/mpc_arm_compliance/exp02_energy_damped_soft_landing_mpc.py) |
| 2026-12-07 | `mpc_arm_compliance` | **3-DOF 协作臂接触力跟踪：在线刚度辨识实时解析 MPC + Zero-Shot DLS 零空间柔顺 vs 定增益阻抗控制** | `ANOMALY_ESCALATED` | Steady RMSE: 0.0019 N (vs Fixed-Imp 4.9302 N), Impact Overshoot: 207.18% (vs Fixed-Imp 562.84%), MPC Solve: 0.8267 ms | [`benchmarks/mpc_arm_compliance/exp01_mpc_vs_pd_compliant_contact.py`](benchmarks/mpc_arm_compliance/exp01_mpc_vs_pd_compliant_contact.py) |

## Architecture Coverage
- `benchmarks/mpc_arm_compliance/`: Predictive variable-impedance & contact-force MPC for collaborative manipulators.
- `benchmarks/wheeled_legged_stiffness/`: Whole-body stiffness ellipsoid modulation & RL locomotion policy benchmarks.
- `benchmarks/dexhand_ppo_force/`: Contact-rich multi-fingered force tracking & slip-suppression RL policies.
- `benchmarks/zeroshot_ik_force/`: Singularity-robust zero-shot differential IK with null-space compliance.
