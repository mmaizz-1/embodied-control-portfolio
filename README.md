# Full-Stack Embodied Intelligence & Compliant Control Portfolio

> **Research Group**: Mechanical Automation & Intelligent Control (Wheeled-Legged Quadrupeds | Collaborative Arms | Dexterous Hands)
> **Verification Standard**: 100% locally reproduced in MuJoCo / PyTorch / SciPy with zero fabricated metrics.

## Verified Algorithm & Control Benchmarks

| Date | Track | Experiment | Verdict | Key Quantitative Result | Source Code |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-07 | `mpc_arm_compliance` | **3-DOF 协作臂软着陆柔顺力控：能量罐动能限幅 + S 曲线过渡实时 MPC + Zero-Shot DLS（解决 Exp01 接触冲击异常）** | `VERIFIED` | Steady RMSE: 0.0006 N, Peak Force: 12.8059 N (Overshoot: 6.72% vs Exp01 207.18%), Solve: 0.8444 ms | [`benchmarks/mpc_arm_compliance/exp02_energy_damped_soft_landing_mpc.py`](benchmarks/mpc_arm_compliance/exp02_energy_damped_soft_landing_mpc.py) |
| 2026-12-07 | `mpc_arm_compliance` | **3-DOF 协作臂接触力跟踪：在线刚度辨识实时解析 MPC + Zero-Shot DLS 零空间柔顺 vs 定增益阻抗控制** | `ANOMALY_ESCALATED` | Steady RMSE: 0.0019 N (vs Fixed-Imp 4.9302 N), Impact Overshoot: 207.18% (vs Fixed-Imp 562.84%), MPC Solve: 0.8267 ms | [`benchmarks/mpc_arm_compliance/exp01_mpc_vs_pd_compliant_contact.py`](benchmarks/mpc_arm_compliance/exp01_mpc_vs_pd_compliant_contact.py) |

## Architecture Coverage
- `benchmarks/mpc_arm_compliance/`: Predictive variable-impedance & contact-force MPC for collaborative manipulators.
- `benchmarks/wheeled_legged_stiffness/`: Whole-body stiffness ellipsoid modulation & RL locomotion policy benchmarks.
- `benchmarks/dexhand_ppo_force/`: Contact-rich multi-fingered force tracking & slip-suppression RL policies.
- `benchmarks/zeroshot_ik_force/`: Singularity-robust zero-shot differential IK with null-space compliance.
