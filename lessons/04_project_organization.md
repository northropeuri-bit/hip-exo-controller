# 经验 4：项目组织与文件管理

## 目录结构

```
project/
├── cc/                    ← CC（Claude Code）全部产出
│   ├── 01_xxx.md          ← 编号 + 描述性文件名
│   ├── 05_opt_results.json
│   ├── 08_v2_optimization/ ← 每轮迭代独立子文件夹
│   │   ├── 08_v2_optimize.py
│   │   ├── 08_v2_results.json
│   │   └── 08_v2_for_pro.md
│   └── 13_final_figures/
├── pro/                   ← Pro（Claude Pro）全部产出
│   ├── 02_hip_torque_basis_functions_design.md
│   └── 12_midterm_report.md
├── 最终提交_xxx/           ← 干净交付包（只放最终版，无迭代文件）
├── .claude/SKILL.md       ← 项目规则积累
└── 03_dataset/            ← 原始数据（只读）
```

---

## 命名规范

### 文件编号

- 按产生顺序编号：`01_`、`02_`、`03_`...
- Pro 和 CC 各用自己的编号体系，不混
- 编号反映工作流顺序，不是最终版本号

### 中英双版

- 英文版不加后缀：`05_torque_comparison.png`
- 中文版加 `_cn`：`05_torque_comparison_cn.png`
- md 文档同理

### 版本迭代

- 每轮优化独立文件夹：`08_v2_optimization/`、`09_v3_optimization/`...
- 文件夹内包含：代码 + 结果 JSON + 图 + 说明文档
- 不做原地覆盖，保留完整迭代记录

---

## 提交文件夹

导师/外部交付用，区别于工作目录：

```
最终提交_xxx/
├── 中期汇报报告.md         ← 最终版，含图引用
├── 图1_xxx.png             ← 全中文命名
├── 图2_xxx.png
├── 数据_xxx.json
├── 源代码_xxx.py
└── README_文件说明.md      ← 打开先看这个
```

规则：
- 所有文件名用中文（除非不得不用英文）
- 只放最终版，不放迭代版本
- 图放在 md 同目录下，用相对路径引用
- 附带 README 说明文件列表和打开方式

---

## JSON 结果文件

键名用英文（方便解析），值用 SI 单位：

```json
{
  "params": {"k_s": 0.47, "theta_eq_s": -0.10, ...},
  "loss": 0.000867,
  "match": 0.000849,
  "pos": 0.000037,
  "per_task_loss": {"LG": {...}, "RA": {...}, ...},
  "n_cycles": 275,
  "opt": {"success": false, "iterations": 80, "func_evals": 17322, "time_s": 324.0}
}
```

注意不同版本的 JSON 键名要一致，否则跨版本对比脚本会崩溃（今天 V1 用 `loss_match`，V2/V3 用 `match`，导致对比表打印时报 KeyError）。

---

## 反模式

- ❌ 所有文件堆在根目录，几十个 md 和 png 混在一起
- ❌ 迭代版本用同一个文件名覆盖，丢失历史
- ❌ CC 和 Pro 产出混放，不知道哪个是谁做的
- ❌ JSON 键名跨版本不一致
- ❌ 中文图片名、英文图片名、代码混放一团
