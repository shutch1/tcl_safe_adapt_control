#%% imports
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cvxpy as cp
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import seaborn as sb
from matplotlib.ticker import MaxNLocator, MultipleLocator
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tcl_safe_adapt.algorithms.safe_adapt import (  # noqa: E402
    _group_downstream_matrix,
    build_alpha_list_from_input_rows,
    build_alpha_list_from_power_rows,
    compute_apparent_power_consts,
    compute_voltage_consts,
    delete_dominated,
    interpolate_15min_data,
    prune_near_duplicate_rank1_alphas,
    prune_psd_dominated_rank1_alphas,
    safe_adapt,
)
from tcl_safe_adapt.grid.ieee123 import load_ieee123  # noqa: E402
from tcl_safe_adapt.io.results import save_result_bundle  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.spines.right": False,
    # "axes.spines.right": True,
    "axes.spines.top": False,
    "lines.linewidth": 1.75,
    "axes.formatter.limits": [-3,3],
    "axes.formatter.use_mathtext":True
})

#%% sim parameters
# true thermal parameters
TIME_INC = 30   # time increment (sec)
THERM_RES = 2   # thermal resistance (degC/kW)
THERM_CAP = 2.0   # thermal capacitance (kWh/degC)
THERM_ETA = 2.5       # COP (dimensionless)
P_EL = 10.0      # electric power (kW)

# thermal parameters
NUM_GROUPS = 3
RATE = 3*[np.exp(-(TIME_INC/(THERM_RES*THERM_CAP)/3600))]
INPUT_GAIN = [(1-RATE[i])*THERM_RES*THERM_ETA*P_EL for i in range(NUM_GROUPS)]
NOISE_VAR = 3*[0.01]
INIT_TEMP = 3*[20.0]
TEMP_LOW = 3*[19]
TEMP_HIGH = 3*[21]

# LTI formulation
BASE_TEMP = 3*[20]
DELTA = 0.05 # constraint prob threshold

# distribution system params
NODES_IN_GROUPS = [np.arange(9).tolist(),np.arange(9,39).tolist(), np.arange(39,55).tolist()] # list of nodes within each group
S_LIMIT_MULTIPLIER = 1.2
S_LIMIT_FLOOR = 0.5 # p.u.
CONTROLLED_RATIO = 0.5 # ratio of rated power that is attributable to a TCL
TCL_Q_OVER_P = 0.3
LOAD_Q_OVER_P = 0.5
LINE_INDICES = None
ENFORCE_VOLTAGE_CONSTRAINTS = True
V_MIN = 0.95
V_MAX = 1.05
V0 = 1.0
VOLTAGE_NODE_INDICES = None
USE_SQUARED_VOLTAGE_MODEL = True
PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS = True
NEAR_DUPLICATE_DIRECTION_TOL = 1e-3
NEAR_DUPLICATE_NORM_REL_TOL = 1e-3

# adaptive alg parameters
LAM = 10.0
ETA = 5.0
EXPLORE_DURATION = int(1500)
EXPLORE_SCALE = 1.0
RESET_COND = 1.1
MU = 20.0
ZETA = 0.1
PRE_GAIN = -0.0*np.diag([1.0,1.0,1.0])
XI_BUFFER_SCALE = 10.0
SKIP_STEP = 50

# simulation parameters
NUM_STEPS = 15000
SEED = 5
NUM_TRIALS = 50

#%% setup sim and run
# load load data
load_data = pd.read_csv(DATA_DIR / 'load_data_processed.csv',header=None).iloc[:,1].to_numpy()
load_data_15min = interpolate_15min_data(load_data, TIME_INC, NUM_STEPS)[1]
full_sched = load_data_15min*(1.3/np.max(load_data_15min)) #0.6*np.ones(NUM_STEPS)
# full_sched = 0.6*np.ones(NUM_STEPS)

# generate ambient temperature
load_temps = pd.read_csv(DATA_DIR / 'processed_temp.csv',header=None).iloc[:,1].to_numpy()
interpolate_15min_data(load_temps,TIME_INC, NUM_STEPS, 3600)
temps_15min = interpolate_15min_data(load_temps,TIME_INC, NUM_STEPS, 3600)
ambient_rng = np.random.default_rng(SEED)
AMBIENT = [temps_15min[1]+0.1*ambient_rng.standard_normal(NUM_STEPS) for i in range(NUM_GROUPS)]
# AMBIENT = [30+0.1*np.random.randn(NUM_STEPS) for i in range(NUM_GROUPS)]
# AMBIENT = [30*np.ones(NUM_STEPS) for i in range(NUM_GROUPS)]
BASE_MODE = [((RATE[i]-1)*BASE_TEMP[i] + (1 - RATE[i])*AMBIENT[i])/INPUT_GAIN[i] for i in range(NUM_GROUPS)]

# load dist system
dist_system = load_ieee123()
NUM_NODES = len(dist_system['line_resistance_ohm'])

# map nodes to groups
node_to_group = {}
for group_num in range(NUM_GROUPS): 
    for node in NODES_IN_GROUPS[group_num]:
        node_to_group[node] = group_num

# compute TCLs per a node
bus_powers = dist_system['bus'][:,2]
if dist_system['bus'].shape[1] > 3:
    bus_reactive_powers = dist_system['bus'][:,3]
else:
    bus_reactive_powers = None
tcls_per_node = []
tcl_to_node = [{} for _ in range(NUM_GROUPS)]
tcl_index = [0 for _ in range(NUM_GROUPS)]
for node in range(NUM_NODES):
    num_tcls = int(bus_powers[node+1]*CONTROLLED_RATIO*1e3//P_EL) # indexed +1 because no TCLs are root, *1000 converts pu (base=MW) to kW
    group = node_to_group[node] # group that node belongs
    for tcl in range(num_tcls):
        tcl_to_node[group][tcl_index[group]] = node
        tcl_index[group] += 1
NUM_TCLS = tcl_index

# compute policy-update constraints on injections
F_mat = np.linalg.inv(dist_system['incidence'])
R_VOLT = -F_mat @ np.diag(dist_system['line_resistance_pu']) @ F_mat.T
X_VOLT = -F_mat @ np.diag(dist_system['line_reactance_pu']) @ F_mat.T
assert np.all(R_VOLT @ bus_powers[1:] <= 1e-12)
if bus_reactive_powers is not None:
    assert np.all(X_VOLT @ bus_reactive_powers[1:] <= 1e-12)
p_nom_for_limits = bus_powers[1:]
if bus_reactive_powers is None:
    q_nom_for_limits = LOAD_Q_OVER_P * p_nom_for_limits
else:
    q_nom_for_limits = bus_reactive_powers[1:]
P_nom_line = F_mat.T @ p_nom_for_limits
Q_nom_line = F_mat.T @ q_nom_for_limits
S_nom_line = np.sqrt(P_nom_line**2 + Q_nom_line**2)
S_MAX = np.maximum(S_LIMIT_MULTIPLIER * S_nom_line, S_LIMIT_FLOOR)
policy_update_steps = np.arange(0, NUM_STEPS, SKIP_STEP)
base_mode_for_policy_updates = [
    np.asarray(BASE_MODE[i])[policy_update_steps]
    for i in range(NUM_GROUPS)
]
power_constraints_for_policy_updates = compute_apparent_power_consts(
    F_mat,
    bus_powers,
    full_sched[policy_update_steps],
    base_mode_for_policy_updates,
    S_MAX,
    node_to_group,
    NUM_NODES,
    CONTROLLED_RATIO,
    len(policy_update_steps),
    NUM_GROUPS,
    bus_reactive_powers=bus_reactive_powers,
    tcl_q_over_p=TCL_Q_OVER_P,
    load_q_over_p=LOAD_Q_OVER_P,
    line_indices=LINE_INDICES,
)
if ENFORCE_VOLTAGE_CONSTRAINTS:
    voltage_constraints_for_policy_updates = compute_voltage_consts(
        R_VOLT,
        X_VOLT,
        bus_powers,
        full_sched[policy_update_steps],
        base_mode_for_policy_updates,
        V_MIN,
        V_MAX,
        V0,
        node_to_group,
        NUM_NODES,
        CONTROLLED_RATIO,
        len(policy_update_steps),
        NUM_GROUPS,
        bus_reactive_powers=bus_reactive_powers,
        tcl_q_over_p=TCL_Q_OVER_P,
        load_q_over_p=LOAD_Q_OVER_P,
        voltage_node_indices=VOLTAGE_NODE_INDICES,
        squared_voltage_model=USE_SQUARED_VOLTAGE_MODEL,
        preserve_legacy_margins=PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS,
    )
else:
    voltage_constraints_for_policy_updates = None
full_sched_for_control = np.concatenate([np.max([full_sched[:-SKIP_STEP], full_sched[SKIP_STEP:]],axis=0),full_sched[-SKIP_STEP:]]) # control sees SKIP_STEPs ahead if it's larger

# solve for constraint multiplier given pre gain
const_mult = np.block([[np.eye(NUM_GROUPS),np.zeros((NUM_GROUPS,NUM_GROUPS))],[PRE_GAIN,np.eye(NUM_GROUPS)]]).T

# LQR cost and constraint
Q = np.eye(NUM_GROUPS)
R = np.eye(NUM_GROUPS)
Qb = np.block([[Q,np.zeros((Q.shape[0],R.shape[0]))],[np.zeros((R.shape[0],Q.shape[0])), R]])
Qb_PRE_GAIN = np.block([[Q + PRE_GAIN.T @ R @ PRE_GAIN, PRE_GAIN.T @ R],[R @ PRE_GAIN, R]])

ALPHA_MAT_ACTUAL = {}
num_constraints_after_psd_pruning = {}
num_constraints_after_pruning = {}
for update_ind, t in enumerate(policy_update_steps):
    alpha = build_alpha_list_from_power_rows(
        power_constraints_for_policy_updates[update_ind],
        NUM_GROUPS,
    )
    if ENFORCE_VOLTAGE_CONSTRAINTS:
        alpha += build_alpha_list_from_input_rows(
            voltage_constraints_for_policy_updates[update_ind],
            NUM_GROUPS,
        )
    alpha_pre_gain = [const_mult @ a for a in alpha]
    alpha_pre_gain = prune_psd_dominated_rank1_alphas(alpha_pre_gain)
    num_constraints_after_psd_pruning[t] = len(alpha_pre_gain)
    if NEAR_DUPLICATE_DIRECTION_TOL is not None:
        alpha_pre_gain = prune_near_duplicate_rank1_alphas(
            alpha_pre_gain,
            direction_tol=NEAR_DUPLICATE_DIRECTION_TOL,
            norm_rel_tol=NEAR_DUPLICATE_NORM_REL_TOL,
        )
    num_constraints_after_pruning[t] = len(alpha_pre_gain)
    ALPHA_MAT_ACTUAL[t] = [a @ a.T for a in alpha_pre_gain]

expected_lines = NUM_NODES if LINE_INDICES is None else len(LINE_INDICES)
expected_voltage_nodes = NUM_NODES if VOLTAGE_NODE_INDICES is None else len(VOLTAGE_NODE_INDICES)
expected_power_constraints = 12 * expected_lines
expected_voltage_constraints = 2 * expected_voltage_nodes if ENFORCE_VOLTAGE_CONSTRAINTS else 0
expected_total_constraints = expected_power_constraints + expected_voltage_constraints + 2 * NUM_GROUPS
alpha_shape_check = build_alpha_list_from_power_rows(
    power_constraints_for_policy_updates[0],
    NUM_GROUPS,
)
if ENFORCE_VOLTAGE_CONSTRAINTS:
    alpha_shape_check += build_alpha_list_from_input_rows(
        voltage_constraints_for_policy_updates[0],
        NUM_GROUPS,
    )

assert power_constraints_for_policy_updates[0].shape == (expected_power_constraints, NUM_GROUPS)
if ENFORCE_VOLTAGE_CONSTRAINTS:
    assert voltage_constraints_for_policy_updates[0].shape == (expected_voltage_constraints, NUM_GROUPS)
assert len(alpha_shape_check) == expected_total_constraints
assert all(alpha.shape == (2 * NUM_GROUPS, 1) for alpha in alpha_shape_check)
assert ALPHA_MAT_ACTUAL[policy_update_steps[0]][0].shape == (2 * NUM_GROUPS, 2 * NUM_GROUPS)
assert num_constraints_after_pruning[policy_update_steps[0]] <= expected_total_constraints
BETA = 1.0 # constraint limit
QUANT = sp.stats.norm.ppf(1-DELTA) # Gaussian quantile
XI = BETA**2/QUANT**2

# true system matrices
A = np.diag(RATE)
B = np.diag(INPUT_GAIN)
Theta = np.concatenate((A,B),axis=1)
W = np.diag(NOISE_VAR)
rng = np.random.default_rng(SEED)
init_temps = [INIT_TEMP[i]*np.ones(NUM_TCLS[i]) for i in range(NUM_GROUPS)]


def steady_state_policy_cost(K, U):
    """Return trace(Qb @ Sigma_pol) for the true closed-loop policy."""
    feedback = PRE_GAIN + K
    A_cl = A + B @ feedback
    U = 0.5 * (U + U.T)
    x_cov = sp.linalg.solve_discrete_lyapunov(A_cl, W + B @ U @ B.T)
    sigma_pol = np.block([
        [x_cov, x_cov @ feedback.T],
        [feedback @ x_cov, feedback @ x_cov @ feedback.T + U],
    ])
    return np.trace(Qb @ sigma_pol)

# exact SDP controller
controller = safe_adapt(
    NUM_TCLS,
    NUM_GROUPS,
    BASE_TEMP,
    ETA,
    W,
    None,
    XI,
    Qb_PRE_GAIN,
    MU,
    RESET_COND,
    EXPLORE_DURATION,
    LAM,
    Theta,
    ZETA,
    XI_BUFFER_SCALE,
    PRE_GAIN,
    ALPHA_MAT_ACTUAL,
    F_mat,
    bus_powers,
    full_sched_for_control,
    S_MAX,
    node_to_group,
    NUM_NODES,
    CONTROLLED_RATIO,
    bus_reactive_powers=bus_reactive_powers,
    tcl_q_over_p=TCL_Q_OVER_P,
    load_q_over_p=LOAD_Q_OVER_P,
    line_indices=LINE_INDICES,
    R_volt=R_VOLT if ENFORCE_VOLTAGE_CONSTRAINTS else None,
    X_volt=X_VOLT if ENFORCE_VOLTAGE_CONSTRAINTS else None,
    v_min=V_MIN,
    v_max=V_MAX,
    v0=V0,
    voltage_node_indices=VOLTAGE_NODE_INDICES,
    near_duplicate_direction_tol=NEAR_DUPLICATE_DIRECTION_TOL,
    near_duplicate_norm_rel_tol=NEAR_DUPLICATE_NORM_REL_TOL,
    squared_voltage_model=USE_SQUARED_VOLTAGE_MODEL,
    preserve_legacy_voltage_margins=PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS,
)

#%%
# record cost and state-deviation values
cost_rec = np.zeros((NUM_STEPS,NUM_TRIALS))
deviation_rec = np.zeros((NUM_STEPS,NUM_TRIALS))
K_rec = np.full((NUM_STEPS, NUM_TRIALS, NUM_GROUPS, NUM_GROUPS), np.nan)
U_rec = np.full((NUM_STEPS, NUM_TRIALS, NUM_GROUPS, NUM_GROUPS), np.nan)
temp_trial_rec = []
mode_trial_rec = []

# simulation loop
for trial in range(NUM_TRIALS):
    # recording
    temp_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_GROUPS)]
    mode_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_GROUPS)]
    state_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    input_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    fict_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    actual_input_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    actual_state_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    actual_ambient_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    est_mode_rec = np.zeros((NUM_STEPS, NUM_GROUPS))

    print('starting trial ',trial)
    trial_start_time = time.time()
    temps = init_temps
    modes = [np.zeros(NUM_TCLS[i]) for i in range(NUM_GROUPS)]
    Sigma_bar = None
    est_base_mode = NUM_GROUPS*[0]
    control_input = np.zeros((NUM_GROUPS,1))
    for t in tqdm(range(NUM_STEPS)):
        # convert TCL temp to control state
        control_state = controller.temp_to_state(temps)


        # convert proposed modes to actual modes
        for j in range(NUM_GROUPS):
            for i in range(NUM_TCLS[j]):
                if temps[j][i] < TEMP_LOW[j]:
                    modes[j][i] = 0
                elif temps[j][i] > TEMP_HIGH[j]: 
                    modes[j][i] = 1


        # records for ID
        for i in range(NUM_GROUPS):
            temp_rec[i][t, :] = temps[i]
            mode_rec[i][t, :] = modes[i]
            actual_input_rec[t, i] = np.mean(modes[i])

        state_rec[t, :] = control_state.ravel()
        input_rec[t, :] = control_input.ravel()
        actual_state_rec[t, :] = [-np.mean(temps[i]) for i in range(NUM_GROUPS)]
        actual_ambient_rec[t, :] = [-AMBIENT[i][t] for i in range(NUM_GROUPS)]

        # realized deviation input in original coordinates
        m_abs = actual_input_rec[t, :]
        m_base = np.array([BASE_MODE[i][t] for i in range(NUM_GROUPS)])
        u_dev = m_abs - m_base

        # Evaluate one-sided realized cost: cold/low-energy deviations are not penalized.
        x_pos = np.maximum(control_state.ravel(), 0.0)
        u_pos = np.maximum(u_dev, 0.0)

        cost_rec[t, trial] = x_pos @ Q @ x_pos + u_pos @ R @ u_pos
        deviation_rec[t, trial] = control_state.ravel() @ Q @ control_state.ravel()

        # evolve TCLs
        noise_per_region = np.zeros((NUM_GROUPS,1))
        for i in range(NUM_GROUPS):
            single_noise = rng.normal(0, np.sqrt(NOISE_VAR[i]))
            noise_per_region[i] = single_noise
            noise = np.tile(single_noise, NUM_TCLS[i])
            temps[i] = RATE[i]*temps[i] + (1 - RATE[i])*AMBIENT[i][t] - INPUT_GAIN[i]*modes[i] + noise

        # measure fict state
        # fict_noise = sp.linalg.sqrtm(W) @ rng.normal(0,1,(NUM_REGIONS,1))
        fict_state = (A + B @ PRE_GAIN) @ control_state + B @ control_input - noise_per_region
        fict_rec[[t],:] = (fict_state - controller.temp_to_state(temps)).T
        est_mode_rec[t,:] = est_base_mode
    
    mode_trial_rec.append(mode_rec)
    temp_trial_rec.append(temp_rec)
    print('end of trial: ', trial, ', duration: ',time.time() - trial_start_time)
#%% save
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

result_metadata = {
    "run_type": "uncontrolled",
    "timestamp": timestamp,
    "TIME_INC": TIME_INC,
    "THERM_RES": THERM_RES,
    "THERM_CAP": THERM_CAP,
    "THERM_ETA": THERM_ETA,
    "P_EL": P_EL,
    "NUM_GROUPS": NUM_GROUPS,
    "RATE": RATE,
    "INPUT_GAIN": INPUT_GAIN,
    "NOISE_VAR": NOISE_VAR,
    "INIT_TEMP": INIT_TEMP,
    "TEMP_LOW": TEMP_LOW,
    "TEMP_HIGH": TEMP_HIGH,
    "BASE_TEMP": BASE_TEMP,
    "DELTA": DELTA,
    "NODES_IN_GROUPS": NODES_IN_GROUPS,
    "S_LIMIT_MULTIPLIER": S_LIMIT_MULTIPLIER,
    "S_LIMIT_FLOOR": S_LIMIT_FLOOR,
    "CONTROLLED_RATIO": CONTROLLED_RATIO,
    "TCL_Q_OVER_P": TCL_Q_OVER_P,
    "LOAD_Q_OVER_P": LOAD_Q_OVER_P,
    "LINE_INDICES": LINE_INDICES,
    "ENFORCE_VOLTAGE_CONSTRAINTS": ENFORCE_VOLTAGE_CONSTRAINTS,
    "V_MIN": V_MIN,
    "V_MAX": V_MAX,
    "V0": V0,
    "VOLTAGE_NODE_INDICES": VOLTAGE_NODE_INDICES,
    "USE_SQUARED_VOLTAGE_MODEL": USE_SQUARED_VOLTAGE_MODEL,
    "PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS": PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS,
    "LAM": LAM,
    "ETA": ETA,
    "EXPLORE_DURATION": EXPLORE_DURATION,
    "EXPLORE_SCALE": EXPLORE_SCALE,
    "RESET_COND": RESET_COND,
    "MU": MU,
    "ZETA": ZETA,
    "PRE_GAIN": PRE_GAIN,
    "XI_BUFFER_SCALE": XI_BUFFER_SCALE,
    "SKIP_STEP": SKIP_STEP,
    "NUM_STEPS": NUM_STEPS,
    "SEED": SEED,
    "NUM_TRIALS": NUM_TRIALS,
    "NUM_NODES": NUM_NODES,
    "node_to_group": node_to_group,
    "tcls_per_node": tcls_per_node,
    "tcl_to_node": tcl_to_node,
    "tcl_index": tcl_index,
    "NUM_TCLS": NUM_TCLS,
}

result_arrays = {
    "cost_rec": cost_rec,
    "deviation_rec": deviation_rec,
    "K_rec": K_rec,
    "U_rec": U_rec,
    "full_sched": full_sched,
    "full_sched_for_control": full_sched_for_control,
    "policy_update_steps": policy_update_steps,
    "AMBIENT": np.asarray(AMBIENT),
    "BASE_MODE": np.asarray(BASE_MODE),
    "bus_powers": bus_powers,
    "bus_reactive_powers": bus_reactive_powers if bus_reactive_powers is not None else np.array([]),
    "F_mat": F_mat,
    "R_VOLT": R_VOLT,
    "X_VOLT": X_VOLT,
    "S_MAX": S_MAX,
    "P_nom_line": P_nom_line,
    "Q_nom_line": Q_nom_line,
    "S_nom_line": S_nom_line,
    "Q": Q,
    "R": R,
    "Qb": Qb,
    "Qb_PRE_GAIN": Qb_PRE_GAIN,
    "A": A,
    "B": B,
    "Theta": Theta,
    "W": W,
}

result_dir = save_result_bundle(
    RESULTS_DIR,
    f"{timestamp}_uncontrolled",
    arrays=result_arrays,
    metadata=result_metadata,
    pickles={
        "mode_trial_rec": mode_trial_rec,
        "temp_trial_rec": temp_trial_rec,
        "dist_system": dist_system,
    },
)
print(f"Saved uncontrolled result bundle to {result_dir}")



