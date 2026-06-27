"""
05 — Hip Exoskeleton Controller Parameter Optimization
======================================================
Implements the energy-shaping controller from Pro doc 04,
trains 10 parameters via differential evolution on 5 subjects × 5 tasks.
"""
import pandas as pd
import numpy as np
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt
import matplotlib
import os, re, json, time, warnings
warnings.filterwarnings('ignore')

matplotlib.rcParams['font.size'] = 10
matplotlib.rcParams['axes.unicode_minus'] = False

BASE = r'C:\Users\32344\Desktop\biomechanics\03_dataset'
SUBJECTS = ['AB10', 'AB15', 'AB20', 'AB25', 'AB30']
TASKS = ['LG', 'RA', 'RD', 'SA', 'SD']
N_POINTS = 100

# ============================================================
# 0. Task labels & colors
# ============================================================
TASK_LABELS_EN = {'LG':'Level Ground','RA':'Ramp Ascent','RD':'Ramp Descent',
                  'SA':'Stair Ascent','SD':'Stair Descent'}
TASK_LABELS_CN = {'LG':'平地行走','RA':'上坡','RD':'下坡','SA':'上楼梯','SD':'下楼梯'}
TASK_COLORS = {'LG':'#2196F3','RA':'#FF9800','RD':'#4CAF50','SA':'#F44336','SD':'#9C27B0'}

# ============================================================
# 1. Trial selection & δ_slope extraction from filename
# ============================================================
TRIAL_MAP = {
    'LG': {s: 'LG_C0p0_S0p6_UC_1' for s in SUBJECTS},
    'RA': {s: 'RA_C10p0_S1p0_UC_1' for s in SUBJECTS},
    'RD': {s: 'RD_Cn10p0_S1p0_UC_1' for s in SUBJECTS},
    'SA': {s: 'SA_C10p2_S0p0_UC_1_1' for s in SUBJECTS},
    'SD': {s: 'SD_Cn10p2_S0p0_UC_1_10' for s in SUBJECTS},
}
FALLBACKS = {
    'LG': ['LG_C0p0_S0p75_UC_1', 'LG_C0p0_S0p0_UC_1_1'],
    'RA': ['RA_C10p0_S1p0_UC_1', 'RA_C10p0_S0p0_UC_1_1'],
    'RD': ['RD_Cn10p0_S1p0_UC_1', 'RD_Cn10p0_S0p0_UC_1_10'],
    'SA': ['SA_C10p2_S0p0_UC_1_1', 'SA_C12p7_S0p0_UC_1_1'],
    'SD': ['SD_Cn10p2_S0p0_UC_1_10', 'SD_Cn12p7_S0p0_UC_1_10'],
}

def parse_slope_from_filename(trial_name, task):
    """Extract δ_slope (rad) from the trial filename.
    For RA/RD: C value is slope in degrees.
    For SA/SD: C value is stair height in cm → approximate slope via atan(rise/tread).
    For LG: slope = 0.
    """
    if task == 'LG':
        return 0.0

    # Parse C{value} from filename: e.g. RA_C10p0_S1p0_UC_1 → "10p0"
    m = re.search(r'_C([n]?[\dp]+)_', trial_name)
    if not m:
        return 0.0

    raw = m.group(1)  # e.g. "10p0", "n10p0", "10p2"
    is_negative = raw.startswith('n')
    raw = raw.lstrip('n')  # remove leading 'n'
    value = float(raw.replace('p', '.'))  # "10p2" → 10.2

    if is_negative:
        value = -value

    if task in ('RA', 'RD'):
        # Slope in degrees → radians, sign from filename
        return np.deg2rad(value)
    elif task in ('SA', 'SD'):
        # Stair height in cm → approximate slope angle
        tread = 0.28  # m (typical stair tread)
        rise_abs = abs(value) / 100.0  # cm → m
        angle = np.arctan(rise_abs / tread)
        # SA = ascent (positive angle), SD = descent (negative angle)
        return angle if task == 'SA' else -angle
    return 0.0


def find_trial(subject, task):
    base = os.path.join(BASE, subject)
    primary = TRIAL_MAP[task][subject]
    for tname in [primary] + FALLBACKS.get(task, []):
        tpath = os.path.join(base, tname)
        if os.path.isdir(tpath):
            return tname, tpath
    return None, None


# ============================================================
# 2. Data loading & gait cycle segmentation
# ============================================================
def load_and_segment(subject, task):
    """Return list of dicts: {theta, omega, tau_bio, phi, delta_s} per cycle."""
    tname, tpath = find_trial(subject, task)
    if tpath is None:
        return [], tname, 0.0

    delta_s = parse_slope_from_filename(tname, task)

    angle = pd.read_csv(os.path.join(tpath, 'angle.csv'))
    moment = pd.read_csv(os.path.join(tpath, 'moment.csv'))
    gp = pd.read_csv(os.path.join(tpath, 'gp.csv'))

    df = pd.DataFrame({
        'time': angle['time'],
        'theta': angle['hip_angle_r'],
        'tau_bio': moment['hip_moment_r'],
        'phi': gp['gp_hs_r'],
    })
    df['omega'] = np.gradient(df['theta'].values, df['time'].values)
    df = df.dropna(subset=['theta', 'tau_bio', 'phi', 'omega'])

    # Segment gait cycles
    cycles = []
    phi_arr = df['phi'].values
    n = len(phi_arr)
    boundaries = [0]
    for i in range(1, n):
        if phi_arr[i] < phi_arr[i-1] - 0.5:
            boundaries.append(i)
    boundaries.append(n)

    for j in range(len(boundaries) - 1):
        s, e = boundaries[j], boundaries[j+1]
        cdf = df.iloc[s:e]
        if len(cdf) >= 10 and cdf['phi'].max() - cdf['phi'].min() > 0.5:
            # Resample to N_POINTS
            phi_c = cdf['phi'].values
            phi_c = phi_c - phi_c.min()
            phi_c = phi_c / phi_c.max()
            x_new = np.linspace(0, 1, N_POINTS)
            cycles.append({
                'theta': np.interp(x_new, phi_c, cdf['theta'].values),
                'omega': np.interp(x_new, phi_c, cdf['omega'].values),
                'tau_bio': np.interp(x_new, phi_c, cdf['tau_bio'].values),
                'phi': x_new,
                'delta_s': delta_s,
                'subject': subject,
                'task': task,
            })
    return cycles, tname, delta_s


# ============================================================
# 3. Load ALL data
# ============================================================
print("=" * 70)
print("Loading data...")
print("=" * 70)

all_cycles = []  # list of dicts
task_stats = {}  # task -> n_cycles

for task in TASKS:
    task_cycles = []
    for subj in SUBJECTS:
        cycles, tname, ds = load_and_segment(subj, task)
        if cycles:
            task_cycles.extend(cycles)
            print(f"  {subj} {task}: {tname}  δ_slope={ds:.4f} rad  → {len(cycles)} cycles")
    all_cycles.extend(task_cycles)
    task_stats[task] = len(task_cycles)
    print(f"  [{task}] Total: {len(task_cycles)} cycles")

print(f"\nTotal gait cycles: {len(all_cycles)}")

# ============================================================
# 4. Controller forward function
# ============================================================
GAMMA = 30.0
PHI_TRANS = 0.60
BETA = 0.30
LAMBDA_POS = 0.5
EFFECTIVE_START = 0.30  # 30% gait
EFFECTIVE_END = 0.80    # 80% gait

def sigmoid(x, gamma=GAMMA):
    return 1.0 / (1.0 + np.exp(gamma * x))


def alpha_func(phi):
    """Stance→swing blending weight."""
    return sigmoid(phi - PHI_TRANS, GAMMA)


def controller_torque(theta, omega, phi, delta_s, params):
    """Compute τ_exo = min(τ_raw, 0).

    params = [k_s, θ_eq_s, k_sw, θ_eq_sw, b_stance, b_swing,
              c_g_stance, c_g_swing, k_s_slope, Δθ]
    """
    k_s, th_eq_s, k_sw, th_eq_sw, b_st, b_sw, cg_st, cg_sw, k_ss, dth = params

    # Task-adapted stance parameters
    k_s_eff = k_s + k_ss * delta_s
    th_eq_s_eff = th_eq_s + dth * delta_s

    # Stance basis functions
    tau_spring_s = k_s_eff * (th_eq_s_eff - theta)
    tau_damper_s = b_st * omega
    tau_grav_s = cg_st * np.sin(theta)
    tau_stance = tau_spring_s + tau_damper_s + tau_grav_s

    # Swing basis functions
    tau_spring_w = k_sw * (th_eq_sw - theta)
    tau_damper_w = b_sw * omega
    tau_grav_w = cg_sw * np.sin(theta)
    tau_swing = tau_spring_w + tau_damper_w + tau_grav_w

    # Blend
    alpha = alpha_func(phi)
    tau_raw = alpha * tau_stance + (1.0 - alpha) * tau_swing

    # Unidirectional constraint
    tau_exo = np.minimum(tau_raw, 0.0)

    return tau_exo, tau_raw, tau_stance, tau_swing, alpha


def compute_loss(params, cycles, return_details=False):
    """Compute L = L_match + λ * L_positive."""
    total_loss = 0.0
    total_match = 0.0
    total_pos = 0.0
    n_eff = 0

    all_details = [] if return_details else None

    for cycle in cycles:
        theta = cycle['theta']
        omega = cycle['omega']
        phi = cycle['phi']
        tau_bio = cycle['tau_bio']
        delta_s = cycle['delta_s']

        tau_exo, tau_raw, tau_stance, tau_swing, alpha = \
            controller_torque(theta, omega, phi, delta_s, params)

        # Target: only flexion part of biological torque
        tau_target = BETA * np.minimum(tau_bio, 0.0)

        # Effective window mask (30%-80%)
        mask = (phi >= EFFECTIVE_START) & (phi <= EFFECTIVE_END)

        if mask.sum() > 0:
            match_err = np.mean((tau_exo[mask] - tau_target[mask])**2)
            pos_pen = np.mean(np.maximum(tau_raw[mask], 0.0)**2)
            total_match += match_err
            total_pos += pos_pen
            n_eff += 1

        if return_details:
            all_details.append({
                'tau_exo': tau_exo,
                'tau_raw': tau_raw,
                'tau_target': tau_target,
                'tau_bio': tau_bio,
                'tau_stance': tau_stance,
                'tau_swing': tau_swing,
                'alpha': alpha,
                'phi': phi,
                'theta': theta,
                'omega': omega,
                'delta_s': delta_s,
                'subject': cycle['subject'],
                'task': cycle['task'],
            })

    n_eff = max(n_eff, 1)
    L_match = total_match / n_eff
    L_pos = total_pos / n_eff
    L = L_match + LAMBDA_POS * L_pos

    if return_details:
        return L, L_match, L_pos, all_details
    return L


# ============================================================
# 5. Optimization
# ============================================================
# Parameter bounds (per Pro doc 04, section 3.4)
BOUNDS = [
    (0.0, 5.0),     # k_s
    (-0.5, 0.3),    # θ_eq_s
    (0.0, 5.0),     # k_sw
    (-0.6, 0.0),    # θ_eq_sw
    (0.0, 3.0),     # b_stance
    (0.0, 3.0),     # b_swing
    (0.0, 2.0),     # c_g_stance
    (0.0, 2.0),     # c_g_swing
    (-2.0, 2.0),    # k_s_slope
    (-0.3, 0.3),    # Δθ
]

PARAM_NAMES = [
    'k_s', 'θ_eq_s', 'k_sw', 'θ_eq_sw',
    'b_stance', 'b_swing', 'c_g_stance', 'c_g_swing',
    'k_s,slope', 'Δθ'
]
PARAM_UNITS = [
    'Nm/kg/rad', 'rad', 'Nm/kg/rad', 'rad',
    'Nm.s/kg/rad', 'Nm.s/kg/rad', 'Nm/kg', 'Nm/kg',
    'Nm/kg/rad2', 'rad/rad'
]

X0 = [1.0, -0.1, 1.0, -0.3, 0.5, 0.5, 0.3, 0.3, 0.0, 0.0]

print("\n" + "=" * 70)
print("Starting Differential Evolution optimization...")
print(f"  10 parameters, {len(all_cycles)} gait cycles")
print("=" * 70)

t0 = time.time()

# Use a wrapper that unpacks params
def objective(p):
    return compute_loss(p, all_cycles)

result = differential_evolution(
    objective,
    bounds=BOUNDS,
    x0=X0,
    strategy='best1bin',
    maxiter=80,
    popsize=20,
    tol=1e-6,
    seed=42,
    disp=True,
    polish=True,
)

elapsed = time.time() - t0
print(f"\nOptimization finished in {elapsed:.1f}s")
print(f"Success: {result.success},  Iterations: {result.nit},  Func evals: {result.nfev}")

opt_params = result.x
final_loss, final_match, final_pos, all_details = compute_loss(opt_params, all_cycles, return_details=True)

# Save to JSON (safe from console encoding issues)
import json
results_dict = {
    'params': {PARAM_NAMES[i]: float(opt_params[i]) for i in range(10)},
    'loss': float(final_loss),
    'loss_match': float(final_match),
    'loss_positive': float(final_pos),
    'n_cycles': len(all_cycles),
    'optimization': {
        'success': bool(result.success),
        'iterations': int(result.nit),
        'func_evals': int(result.nfev),
        'message': str(result.message),
    }
}
with open(r'C:\Users\32344\Desktop\biomechanics\02_hip_controller\cc\05_opt_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_dict, f, indent=2, ensure_ascii=False)
print("Results saved to 05_opt_results.json")

# ============================================================
# 6. Results output
# ============================================================
print("\n" + "=" * 70)
print("OPTIMAL PARAMETERS")
print("=" * 70)
print(f"{'#':<3} {'Parameter':<14} {'Value':<14} {'Unit':<24} {'Bounds':<20}")
print(f"{'':3} {'':14} {'':14} {'':24} {'(min, max)':<20}")
print("-" * 78)
for i in range(10):
    print(f"{i+1:<3} {PARAM_NAMES[i]:<14} {opt_params[i]:<14.6f} {PARAM_UNITS[i]:<24} "
          f"[{BOUNDS[i][0]:.1f}, {BOUNDS[i][1]:.1f}]")

print(f"\nFinal Loss:         {final_loss:.6f}")
print(f"  L_match:          {final_match:.6f}")
print(f"  L_positive:       {final_pos:.6f}")
print(f"  λ·L_positive:     {LAMBDA_POS * final_pos:.6f}")

# ============================================================
# 7. Per-task comparison plots (EN + CN)
# ============================================================
def make_plots(lang='en'):
    """Generate per-task τ comparison and basis decomposition plots."""
    labels = TASK_LABELS_EN if lang == 'en' else TASK_LABELS_CN
    ext_label = 'Ext+ / Flex−' if lang == 'en' else '伸髋+ / 屈髋−'
    phase_label = 'Gait Phase (%)' if lang == 'en' else '步态相位 (%)'
    moment_label = 'Hip Moment (Nm/kg)' if lang == 'en' else '髋关节力矩 (Nm/kg)'
    bio_label = 'τ_bio (Biological)' if lang == 'en' else 'τ_bio (生物力矩)'
    target_label = 'τ_target (β=0.3)' if lang == 'en' else 'τ_target (β=0.3)'
    exo_label = 'τ_exo (Controller)' if lang == 'en' else 'τ_exo (控制器输出)'
    spring_label = 'Spring' if lang == 'en' else '虚拟弹簧'
    damper_label = 'Damper' if lang == 'en' else '虚拟阻尼'
    grav_label = 'Gravity' if lang == 'en' else '重力补偿'
    raw_label = 'τ_raw (before clamp)' if lang == 'en' else 'τ_raw (截断前)'
    clamp_label = 'τ_exo (after clamp)' if lang == 'en' else 'τ_exo (截断后)'
    stance_label = 'Stance' if lang == 'en' else '支撑相'
    swing_label = 'Swing' if lang == 'en' else '摆动相'
    toeoff_label = 'toe-off\n(~60%)' if lang == 'en' else '足尖离地\n(~60%)'
    fig_title_a = 'Task-Averaged Torque Comparison — ' if lang == 'en' else '各任务力矩对比 — '
    fig_title_b = 'Basis Function Decomposition — ' if lang == 'en' else '基函数分量拆解 — '

    # ---- Figure A: τ comparison per task (1 row, 5 cols) ----
    fig_a, axes_a = plt.subplots(1, 5, figsize=(22, 5))

    for i, task in enumerate(TASKS):
        ax = axes_a[i]
        task_details = [d for d in all_details if d['task'] == task]
        if not task_details:
            continue

        # Average across cycles
        n_cyc = len(task_details)
        tau_bio_m = np.mean([d['tau_bio'] for d in task_details], axis=0)
        tau_target_m = np.mean([d['tau_target'] for d in task_details], axis=0)
        tau_exo_m = np.mean([d['tau_exo'] for d in task_details], axis=0)
        phi = task_details[0]['phi']

        ax.plot(phi * 100, tau_bio_m, 'k-', linewidth=1.5, alpha=0.5, label=bio_label)
        ax.plot(phi * 100, tau_target_m, 'b--', linewidth=1.5, alpha=0.7, label=target_label)
        ax.plot(phi * 100, tau_exo_m, color=TASK_COLORS[task], linewidth=2.5, label=exo_label)

        ax.axvline(x=60, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.25)
        ax.axvspan(60, 100, alpha=0.04, color='gray')
        ax.axvspan(0, EFFECTIVE_START*100, alpha=0.04, color='gray')
        ax.axvspan(EFFECTIVE_END*100, 100, alpha=0.04, color='gray')
        ax.text(50, ax.get_ylim()[0]*0.85, 'opt\nwindow', fontsize=7, ha='center', color='green', alpha=0.5)

        ax.set_title(f'{task} — {labels[task]}', fontsize=11)
        ax.set_xlabel(phase_label)
        if i == 0:
            ax.set_ylabel(f'{moment_label}\n{ext_label}')
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.15)
        ax.legend(fontsize=7, loc='lower left')
        ax.text(95, ax.get_ylim()[0]*0.9, f'n={n_cyc}', fontsize=7, ha='right', color='gray')

    fig_a.suptitle(fig_title_a + ('Right Hip' if lang == 'en' else '右髋关节'),
                   fontsize=13, fontweight='bold')
    plt.tight_layout()
    suffix = '' if lang == 'en' else '_cn'
    out_dir = r'C:\Users\32344\Desktop\biomechanics\02_hip_controller\cc'
    fig_a.savefig(os.path.join(out_dir, f'05_torque_comparison{suffix}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_a)
    print(f"  Saved: 05_torque_comparison{suffix}.png")

    # ---- Figure B: Basis decomposition per task (2 rows, 5 cols) ----
    fig_b, axes_b = plt.subplots(2, 5, figsize=(22, 9))

    for i, task in enumerate(TASKS):
        task_details = [d for d in all_details if d['task'] == task]
        if not task_details:
            continue

        phi = task_details[0]['phi']
        # Average
        tau_raw_m = np.mean([d['tau_raw'] for d in task_details], axis=0)
        tau_exo_m = np.mean([d['tau_exo'] for d in task_details], axis=0)
        # For basis functions, we need to recompute per-cycle and average
        tau_stance_m = np.mean([d['tau_stance'] for d in task_details], axis=0)
        tau_swing_m = np.mean([d['tau_swing'] for d in task_details], axis=0)
        alpha_m = np.mean([d['alpha'] for d in task_details], axis=0)

        # Row 0: Raw vs clamped
        ax = axes_b[0, i]
        ax.plot(phi * 100, tau_raw_m, 'orange', linewidth=1.5, alpha=0.7, label=raw_label)
        ax.plot(phi * 100, tau_exo_m, color=TASK_COLORS[task], linewidth=2, label=clamp_label)
        ax.axvline(x=60, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.25)
        ax.fill_between(phi*100, tau_raw_m, 0, where=(tau_raw_m>0), color='red', alpha=0.1)
        ax.set_title(f'{task} — {labels[task]}', fontsize=10)
        if i == 0:
            ax.set_ylabel(f'{moment_label}\n{ext_label}')
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.15)
        ax.legend(fontsize=7)

        # Row 1: Component contributions
        ax = axes_b[1, i]
        # Decompose: τ_stance and τ_swing each contain spring+damper+grav
        # We need individual components. Re-run controller to get them.
        # Actually, let's compute component-wise averages.
        # For clarity, showstance and swing torque contributions
        ax.plot(phi * 100, tau_stance_m, 'green', linewidth=1.2, alpha=0.6,
                label=f'{stance_label} torque')
        ax.plot(phi * 100, tau_swing_m, 'purple', linewidth=1.2, alpha=0.6,
                label=f'{swing_label} torque')
        ax.plot(phi * 100, tau_exo_m, color=TASK_COLORS[task], linewidth=2, label=clamp_label)
        # Also show alpha as shaded background
        ax2 = ax.twinx()
        ax2.fill_between(phi*100, 0, alpha_m, color='blue', alpha=0.08)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('α (stance weight)' if lang == 'en' else 'α (支撑相权重)', fontsize=7, alpha=0.5)

        ax.axvline(x=60, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.25)
        ax.set_title(f'{task} — {labels[task]}', fontsize=10)
        ax.set_xlabel(phase_label)
        if i == 0:
            ax.set_ylabel(f'{moment_label}\n{ext_label}')
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.15)
        ax.legend(fontsize=7, loc='lower left')

    fig_b.suptitle(fig_title_b + ('Right Hip' if lang == 'en' else '右髋关节'),
                   fontsize=13, fontweight='bold')
    plt.tight_layout()
    fig_b.savefig(os.path.join(out_dir, f'05_basis_decomposition{suffix}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig_b)
    print(f"  Saved: 05_basis_decomposition{suffix}.png")


# Generate both EN and CN plots
print("\n" + "=" * 70)
print("Generating plots...")
print("=" * 70)
make_plots('en')
make_plots('cn')

# ============================================================
# 8. Per-component detailed decomposition (EN + CN)
# ============================================================
def make_component_plots(lang='en'):
    """Detailed spring/damper/grav decomposition per task."""
    labels = TASK_LABELS_EN if lang == 'en' else TASK_LABELS_CN
    ext_label = 'Ext+ / Flex−' if lang == 'en' else '伸髋+ / 屈髋−'
    phase_label = 'Gait Phase (%)' if lang == 'en' else '步态相位 (%)'
    moment_label = 'Torque (Nm/kg)' if lang == 'en' else '力矩 (Nm/kg)'

    fig, axes = plt.subplots(5, 1, figsize=(16, 18))

    for i, task in enumerate(TASKS):
        ax = axes[i]
        task_details = [d for d in all_details if d['task'] == task]
        if not task_details:
            continue

        # Recompute individual components by averaging
        all_spring, all_damper, all_grav = [], [], []
        all_exo, all_raw = [], []
        for d in task_details:
            tau_exo, tau_raw, tau_s, tau_w, alpha = controller_torque(
                d['theta'], d['omega'], d['phi'], d['delta_s'], opt_params)

            # Approximate decomposition: spring = k*(eq-θ), damper = b*ω, grav = c*sin(θ)
            k_s, th_eq_s, k_sw, th_eq_sw, b_st, b_sw, cg_st, cg_sw, k_ss, dth = opt_params
            k_s_eff = k_s + k_ss * d['delta_s']
            th_eq_s_eff = th_eq_s + dth * d['delta_s']

            spring_s = k_s_eff * (th_eq_s_eff - d['theta'])
            damp_s = b_st * d['omega']
            grav_s = cg_st * np.sin(d['theta'])
            spring_w = k_sw * (th_eq_sw - d['theta'])
            damp_w = b_sw * d['omega']
            grav_w = cg_sw * np.sin(d['theta'])

            spring_blend = alpha * spring_s + (1-alpha) * spring_w
            damp_blend = alpha * damp_s + (1-alpha) * damp_w
            grav_blend = alpha * grav_s + (1-alpha) * grav_w

            all_spring.append(spring_blend)
            all_damper.append(damp_blend)
            all_grav.append(grav_blend)
            all_exo.append(tau_exo)
            all_raw.append(tau_raw)

        phi = task_details[0]['phi']
        spring_m = np.mean(all_spring, axis=0)
        damp_m = np.mean(all_damper, axis=0)
        grav_m = np.mean(all_grav, axis=0)
        exo_m = np.mean(all_exo, axis=0)
        raw_m = np.mean(all_raw, axis=0)

        ax.plot(phi*100, spring_m, '#E91E63', linewidth=1.5, label='Spring' if lang=='en' else '虚拟弹簧')
        ax.plot(phi*100, damp_m, '#00BCD4', linewidth=1.5, label='Damper' if lang=='en' else '虚拟阻尼')
        ax.plot(phi*100, grav_m, '#FF9800', linewidth=1.5, label='Gravity' if lang=='en' else '重力补偿')
        ax.plot(phi*100, raw_m, 'gray', linewidth=1.2, alpha=0.5, label='τ_raw' if lang=='en' else 'τ_raw (截断前)')
        ax.plot(phi*100, exo_m, 'black', linewidth=2.5, label='τ_exo' if lang=='en' else 'τ_exo (最终输出)')

        ax.axvline(x=60, color='black', linestyle=':', linewidth=1, alpha=0.5)
        ax.axhline(y=0, color='black', linewidth=0.5, alpha=0.25)
        ax.set_title(f'{task} — {labels[task]}', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{moment_label}\n{ext_label}')
        ax.set_xlim(0, 100)
        ax.grid(True, alpha=0.15)
        ax.legend(fontsize=8, ncol=5, loc='lower left')

    axes[-1].set_xlabel(phase_label)
    fig.suptitle('Component-wise Torque Decomposition' if lang=='en' else '各基函数分量拆解',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    suffix = '' if lang == 'en' else '_cn'
    out_dir = r'C:\Users\32344\Desktop\biomechanics\02_hip_controller\cc'
    fig.savefig(os.path.join(out_dir, f'05_component_detail{suffix}.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved: 05_component_detail{suffix}.png")

make_component_plots('en')
make_component_plots('cn')

print("\n" + "=" * 70)
print("DONE! All outputs saved to cc/")
print("=" * 70)
