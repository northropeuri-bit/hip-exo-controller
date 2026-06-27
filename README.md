# hip-exo-controller

面向多地形工况的髋关节绳驱外骨骼物理可解释控制策略。

---

## 项目概要

将 Divekar et al. (2024) *Science Robotics* 的膝关节能量成形控制框架迁移至**单向绳驱髋关节外骨骼**。
控制器由虚拟弹簧、正阻尼和重力补偿三类物理可解释的力矩基函数组成，
通过步态相位 sigmoid 混合实现 stance/swing 平滑切换，引入坡度信号实现 5 种地形自适应。

- **关节**：髋关节（绳驱单向，仅屈髋辅助）
- **地形**：平地行走 / 上坡 / 下坡 / 上楼梯 / 下楼梯
- **数据**：Molinaro et al. (2024)，5 名受试者，275 个步态周期
- **优化**：差分进化，10 参数
- **结果**：Total Loss = 0.000867，L_pos 仅占 2%

---

## 仓库结构

```
hip-exo-controller/
├── README.md
├── SKILL.md                        ← 人-AI 协作规则积累
├── controller/
│   └── controller_v1.py            ← V1 最终控制器实现
├── optimization/
│   └── optimize.py                 ← 差分进化参数优化脚本
├── results/
│   └── v1_optimal_params.json      ← 最优参数 + Loss
├── figures/                        ← 中英双版图
├── report/
│   └── midterm_report_cn.md        ← 中期汇报报告
└── lessons/
    ├── 01_collaboration_pattern.md ← 双模型分工协作模式
    ├── 02_optimization_pipeline.md ← 物理控制器优化流程
    ├── 03_figure_formatting.md     ← 学术图表格式规范
    └── 04_project_organization.md  ← 项目组织与文件管理
```

---

## 关键技术点

### 控制器公式

```
τ_stance = k_s_eff·(θ_eq_s_eff − θ) + b_s·ω + c_g_s·sin(θ)
τ_swing  = k_sw·(θ_eq_sw − θ) + b_sw·ω + c_g_sw·sin(θ)

α(φ) = 1/(1 + exp(30·(φ − 0.6)))
τ_raw = α·τ_stance + (1−α)·τ_swing
τ_exo = min(τ_raw, 0)    ← 绳驱单向约束
```

### 坡度自适应

```
k_s_eff = k_s + k_s,slope · δ_slope
θ_eq_s_eff = θ_eq_s + Δθ · δ_slope
```

### 最优参数

| 参数 | 值 | 含义 |
|------|-----|------|
| k_s | 0.470 | 支撑相弹簧刚度 |
| θ_eq^s | -0.100 | 支撑相平衡角 |
| k_sw | 0.089 | 摆动相弹簧刚度 |
| θ_eq^sw | -0.600 | 摆动相平衡角 |
| c_g^stance | 0.297 | 支撑相重力补偿 |
| k_s,slope | -0.782 | 坡度刚度调制 |

---

## 参考文献

1. Divekar NV et al. A versatile knee exoskeleton mitigates quadriceps fatigue. *Science Robotics*. 2024.
2. Molinaro DD et al. Estimating human joint moments unifies exoskeleton control. *Science Robotics*. 2024.

---

## 许可

本项目代码和文档仅供学术研究参考。
