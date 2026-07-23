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
from tcl_safe_adapt.io.results import load_result_bundle, save_result_bundle  # noqa: E402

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
ETA = 1.0
EXPLORE_DURATION = int(1500)
EXPLORE_SCALE = 1.0
RESET_COND = 1.1
MU = 40.0
ZETA = 0.1
PRE_GAIN = -0.4*np.diag([1.0,1.0,1.0]) #-0.2 works well
XI_BUFFER_SCALE = 5.0 #8 works
SKIP_STEP = 50
STABILITY_RHO_MAX = 0.98

# simulation parameters
NUM_STEPS = 15000
SEED = 5
NUM_TRIALS = 50
RUN_INLINE_ANALYSIS = False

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
AMBIENT = [temps_15min[1]+0.05*ambient_rng.standard_normal(NUM_STEPS) for i in range(NUM_GROUPS)]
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
    """Return trace(Qb @ Sigma_pol) for a valid true closed-loop policy."""
    feedback = PRE_GAIN + K
    A_cl = A + B @ feedback
    U = 0.5 * (U + U.T)
    if np.max(np.abs(np.linalg.eigvals(A_cl))) >= 1.0 - 1e-8:
        return np.nan
    u_eigs, u_vecs = np.linalg.eigh(U)
    if np.min(u_eigs) < -1e-4:
        return np.nan
    U = (u_vecs * np.maximum(u_eigs, 0.0)) @ u_vecs.T
    x_cov = sp.linalg.solve_discrete_lyapunov(A_cl, W + B @ U @ B.T)
    x_cov = 0.5 * (x_cov + x_cov.T)
    sigma_pol = np.block([
        [x_cov, x_cov @ feedback.T],
        [feedback @ x_cov, feedback @ x_cov @ feedback.T + U],
    ])
    sigma_pol = 0.5 * (sigma_pol + sigma_pol.T)
    if np.min(np.linalg.eigvalsh(sigma_pol)) < -1e-4:
        return np.nan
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
    stability_rho_max=STABILITY_RHO_MAX,
    squared_voltage_model=USE_SQUARED_VOLTAGE_MODEL,
    preserve_legacy_voltage_margins=PRESERVE_LEGACY_VOLTAGE_CONSTRAINTS,
)

#%%

opt_list = []
for t in tqdm(range(0,NUM_STEPS,SKIP_STEP)):
    opt_list += controller.exact_constrained_SDP(t)

#%%
# record cost and state-deviation values
cost_rec = np.zeros((NUM_STEPS,NUM_TRIALS))
deviation_rec = np.zeros((NUM_STEPS,NUM_TRIALS))
K_rec = np.full((NUM_STEPS, NUM_TRIALS, NUM_GROUPS, NUM_GROUPS), np.nan)
U_rec = np.full((NUM_STEPS, NUM_TRIALS, NUM_GROUPS, NUM_GROUPS), np.nan)
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
result_root = RESULTS_DIR
run_name = f"{timestamp}_controlled"
result_dir = result_root / run_name
trial_dir = result_dir / "trials"
trial_dir.mkdir(parents=True, exist_ok=True)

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

        if t == 6500:
            print('at 6500')
        
        # control algorithm
        if t == EXPLORE_DURATION:
            Theta_0_full = controller.est_system(np.concatenate((actual_state_rec[:t-2,:], actual_input_rec[:t-2,:], actual_ambient_rec[:t-2,:]),axis=1),actual_state_rec[1:t-1,:], np.zeros((NUM_GROUPS,3*NUM_GROUPS)), 0)[0]
            Sigma = np.zeros((2*NUM_GROUPS, 2*NUM_GROUPS))
            Sigma[:NUM_GROUPS,:NUM_GROUPS] = sp.linalg.solve_discrete_lyapunov(Theta_0_full[:NUM_GROUPS,:NUM_GROUPS], W)
            Theta_hat_full = Theta_0_full

        if t <= EXPLORE_DURATION:
            exploration_noise = EXPLORE_SCALE*rng.random((NUM_GROUPS,1))
            proposed_modes = controller.input_to_modes(exploration_noise, temps, est_base_mode)
        else:
            Sigma, Sigma_bar, est_base_mode = controller.optimistic_phase_upd(actual_input_rec[:t-1,:],actual_ambient_rec[:t-1,:], actual_state_rec[:t-1,:], Sigma, Sigma_bar, Theta_0_full, t, SKIP_STEP, est_base_mode, [AMBIENT[i][t] for i in range(NUM_GROUPS)], BASE_TEMP)
            K, U = controller.extract_policy(Sigma)
            K_rec[t, trial, :, :] = K
            U_rec[t, trial, :, :] = U
            control_input = np.expand_dims(rng.multivariate_normal((K @ control_state).flatten(), U),axis=1)

            # convert control input to TCL modes
            proposed_modes = controller.input_to_modes(PRE_GAIN @ control_state + control_input, temps, est_base_mode)

        # convert proposed modes to actual modes
        for j in range(NUM_GROUPS):
            for i in range(NUM_TCLS[j]):
                if temps[j][i] < TEMP_LOW[j]:
                    modes[j][i] = 0
                elif temps[j][i] > TEMP_HIGH[j]: 
                    modes[j][i] = 1
                else:
                    modes[j][i] = proposed_modes[j][i]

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
    
    trial_arrays = {}
    for group in range(NUM_GROUPS):
        trial_arrays[f"mode_{group}"] = mode_rec[group]
        trial_arrays[f"temp_{group}"] = temp_rec[group]
    np.savez_compressed(
        trial_dir / f"trial_{trial:04d}.npz",
        **trial_arrays,
    )
    print('end of trial: ', trial, ', duration: ',time.time() - trial_start_time)

#%%
result_metadata = {
    "run_type": "controlled",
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
    "NEAR_DUPLICATE_DIRECTION_TOL": NEAR_DUPLICATE_DIRECTION_TOL,
    "NEAR_DUPLICATE_NORM_REL_TOL": NEAR_DUPLICATE_NORM_REL_TOL,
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
    "STABILITY_RHO_MAX": STABILITY_RHO_MAX,
    "NUM_STEPS": NUM_STEPS,
    "SEED": SEED,
    "NUM_TRIALS": NUM_TRIALS,
    "RUN_INLINE_ANALYSIS": RUN_INLINE_ANALYSIS,
    "trial_storage": "per_trial_npz",
    "trial_dir": "trials",
    "trial_file_pattern": "trial_{trial:04d}.npz",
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
    result_root,
    run_name,
    arrays=result_arrays,
    metadata=result_metadata,
    pickles={
        "dist_system": dist_system,
        "opt_list": opt_list,
    },
)
print(f"Saved controlled result bundle to {result_dir}")

if not RUN_INLINE_ANALYSIS:
    raise SystemExit

loaded_result = load_result_bundle(result_dir)
mode_trial_rec = loaded_result["mode_trial_rec"]
temp_trial_rec = loaded_result["temp_trial_rec"]

#%% learning process plot

learning_block_size = SKIP_STEP
learning_block_ends = np.arange(learning_block_size, NUM_STEPS, learning_block_size)
learning_start_datetime = np.datetime64('2028-08-05 00:00')
learning_indices = learning_start_datetime + (learning_block_ends * TIME_INC).astype('timedelta64[s]')
learning_realized_cost = np.array([
    np.mean(cost_rec[end - learning_block_size:end, :])
    for end in learning_block_ends
])

oracle_update_steps = np.arange(0, NUM_STEPS, SKIP_STEP)
oracle_update_costs = np.array([
    np.trace(Qb_PRE_GAIN @ opt_list[i])
    for i in range(2, len(opt_list), 3)
])
learning_oracle_cost = np.interp(
    learning_block_ends,
    oracle_update_steps,
    oracle_update_costs,
)
learning_cost_gap = learning_realized_cost - learning_oracle_cost

fig, ax = plt.subplots(2, 1, sharex=True, dpi=300, figsize=(10, 6))

ax[0].plot(learning_indices, learning_realized_cost, color='tab:blue', label='realized')
ax[0].plot(learning_indices, learning_oracle_cost, color='black', linestyle='--', label='known-model SDP')
ax[0].axvline(
    learning_start_datetime + np.timedelta64(EXPLORE_DURATION * TIME_INC, 's'),
    color='0.4',
    linestyle=':',
    label='exploration ends',
)
ax[0].set_ylabel('Block Average One-Sided Cost')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend(loc='upper right')

ax[1].plot(learning_indices, learning_cost_gap, color='tab:purple')
ax[1].axhline(0.0, color='black', linestyle='--', linewidth=1.0)
ax[1].axvline(
    learning_start_datetime + np.timedelta64(EXPLORE_DURATION * TIME_INC, 's'),
    color='0.4',
    linestyle=':',
)
ax[1].set_ylabel('One-Sided Minus SDP Cost')
ax[1].set_xlabel('Time')
ax[1].set_xlim([learning_start_datetime, max(learning_indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.close(fig)


#%% policy suboptimality plot

policy_cost_rec = np.full((NUM_STEPS, NUM_TRIALS), np.nan)
policy_learning_block_ends = np.arange(EXPLORE_DURATION + SKIP_STEP, NUM_STEPS, SKIP_STEP)
policy_learning_indices = learning_start_datetime + (
    policy_learning_block_ends * TIME_INC
).astype('timedelta64[s]')
learning_policy_cost = np.full(policy_learning_block_ends.shape, np.nan, dtype=float)
for block_ind, end in enumerate(policy_learning_block_ends):
    trial_costs = []
    t = end - 1
    for trial in range(NUM_TRIALS):
        if not np.isnan(K_rec[t, trial, :, :]).any():
            cost = steady_state_policy_cost(
                K_rec[t, trial, :, :],
                U_rec[t, trial, :, :],
            )
            policy_cost_rec[t, trial] = cost
            if np.isfinite(cost):
                trial_costs.append(cost)
    if trial_costs:
        learning_policy_cost[block_ind] = np.median(trial_costs)
policy_oracle_cost = np.interp(
    policy_learning_block_ends,
    oracle_update_steps,
    np.array([
        steady_state_policy_cost(opt_list[i], opt_list[i + 1])
        for i in range(0, len(opt_list), 3)
    ]),
)
learning_policy_suboptimality = learning_policy_cost - policy_oracle_cost

fig, ax = plt.subplots(2, 1, sharex=True, dpi=300, figsize=(10, 6))

ax[0].plot(policy_learning_indices, learning_policy_cost, color='tab:blue', label='chosen policy')
ax[0].plot(policy_learning_indices, policy_oracle_cost, color='black', linestyle='--', label='known-model SDP')
ax[0].axvline(
    learning_start_datetime + np.timedelta64(EXPLORE_DURATION * TIME_INC, 's'),
    color='0.4',
    linestyle=':',
    label='exploration ends',
)
ax[0].set_ylabel('Steady-State Policy Cost')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend(loc='upper right')

ax[1].plot(policy_learning_indices, learning_policy_suboptimality, color='tab:purple')
ax[1].axhline(0.0, color='black', linestyle='--', linewidth=1.0)
ax[1].axvline(
    learning_start_datetime + np.timedelta64(EXPLORE_DURATION * TIME_INC, 's'),
    color='0.4',
    linestyle=':',
)
ax[1].set_ylabel('Policy Suboptimality')
ax[1].set_xlabel('Time')
ax[1].set_xlim([learning_start_datetime, max(policy_learning_indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)

plt.tight_layout()
plt.close(fig)


#%%
fig, ax = plt.subplots(2,1,sharex=True,dpi=300,figsize=(10,6))
block_size = 100
quants = [np.mean(cost_rec[(b-1)*block_size:b*block_size,:]) for b in range(1,int(NUM_STEPS/block_size))]
ax[0].plot(np.arange(block_size,NUM_STEPS,block_size), quants)
opt_costs = [np.trace(Qb_PRE_GAIN @ opt_list[i]) for i in range(2,len(opt_list),3)]
ax[0].plot(np.arange(0,NUM_STEPS,SKIP_STEP), opt_costs)
# ax[0].legend()
ax[1].plot(full_sched)
ax[1].plot(full_sched_for_control)
# ax[0].set_xlim([6000,8000])
# ax[0].set_ylim([0,1.5])


#%%
line_ind = 0
S_MAX_LINE = S_MAX[line_ind]
p_nom = bus_powers[1:]
if bus_reactive_powers is None:
    q_nom = LOAD_Q_OVER_P * p_nom
else:
    q_nom = bus_reactive_powers[1:]

tcl_q_over_p_vec = np.full(NUM_NODES, TCL_Q_OVER_P)

p_group_mat = CONTROLLED_RATIO * _group_downstream_matrix(
    F_mat, p_nom, node_to_group, NUM_NODES, NUM_GROUPS
)
q_group_mat = CONTROLLED_RATIO * _group_downstream_matrix(
    F_mat, p_nom * tcl_q_over_p_vec, node_to_group, NUM_NODES, NUM_GROUPS
)

p_np_line_nom = (1 - CONTROLLED_RATIO) * (F_mat.T @ p_nom)
q_np_line_nom = (1 - CONTROLLED_RATIO) * (F_mat.T @ q_nom)

m_abs_rec = np.array([[
    np.mean(mode_trial_rec[i][j], axis=1)
    for j in range(NUM_GROUPS)
] for i in range(len(mode_trial_rec))]).T

P_unc = p_np_line_nom[line_ind] * full_sched
Q_unc = q_np_line_nom[line_ind] * full_sched
P_line = np.array([
    P_unc[t] + p_group_mat[line_ind, :] @ m_abs_rec[t, :, :]
    for t in range(NUM_STEPS)
])
Q_line = np.array([
    Q_unc[t] + q_group_mat[line_ind, :] @ m_abs_rec[t, :, :]
    for t in range(NUM_STEPS)
])
S_unc = np.sqrt(P_unc**2 + Q_unc**2)
S_line = np.sqrt(P_line**2 + Q_line**2)

fig, ax = plt.subplots(3,1,sharex=True,dpi=300,figsize=(10,10))
block_size = 10
start_datetime = np.datetime64('2028-08-05 00:00')
quants_dev = [np.mean(deviation_rec[(b-1)*block_size:b*block_size,:]) for b in range(1,int(NUM_STEPS/block_size))]
opt_costs = [np.trace(Q @ opt_list[i][:3,:3]) for i in range(2,len(opt_list),3)]
quant_unc = [np.percentile(S_unc[(b-1)*block_size:b*block_size],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
quant_con = [np.percentile(S_line[(b-1)*block_size:b*block_size,:],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
quant_temp = [np.array(AMBIENT).T[(b-1)*block_size:b*block_size] for b in range(1,int(NUM_STEPS/block_size))]

indices = start_datetime + (np.arange(0,NUM_STEPS-block_size,block_size)*TIME_INC).astype('timedelta64[s]')
opt_indices = start_datetime + (np.arange(0,NUM_STEPS,SKIP_STEP)*TIME_INC).astype('timedelta64[s]')
ax[0].plot(indices, quants_dev,label='realized')
ax[0].plot(opt_indices, opt_costs,label='optimal')
ax[0].set_ylabel('Squared Deviation from Temp Setpoint')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend()

ax[1].plot(indices, quant_unc, color='darkgreen',label='non-participating load')
ax[1].plot(indices, quant_con, color='tab:purple', label='total load')
ax[1].axhline(S_MAX_LINE,linestyle=':',color='r',label='apparent-power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Apparent Power')
ax[1].set_xlim([start_datetime,max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
# ax[1].xaxis.set_major_locator(MultipleLocator(0.25)) 
# plt.gcf().autofmt_xdate() 

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(indices,np.array(AMBIENT).T[:-block_size:block_size,0],color='tab:orange')

plt.close(fig)



#%%
fig, ax = plt.subplots(3,1,sharex=True,dpi=300,figsize=(10,10))

ave_temps = np.mean(np.array([np.mean(rec,axis=1) for rec in temp_rec]),axis=0).T
max_temps = np.max(np.array([np.max(rec,axis=1) for rec in temp_rec]),axis=0).T
min_temps = np.min(np.array([np.min(rec,axis=1) for rec in temp_rec]),axis=0).T
ax[0].plot(indices, ave_temps[block_size::block_size], color='tab:blue')
ax[0].fill_between(indices, min_temps[block_size::block_size],max_temps[block_size::block_size], color='tab:blue',alpha=0.2)
# ax[0].plot(indices, )
ax[0].axhline(BASE_TEMP[0],color='red',label='setpoint',linestyle=':')
ax[0].set_ylabel('Average TCL Temperature')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend()

ax[1].plot(indices, quant_unc, color='darkgreen',label='non-participating loads')
ax[1].plot(indices, quant_con, color='tab:purple', label='total load')
# ax[1].stackplot(indices, quant_unc, quant_con, colors=['darkgreen','tab:purple'],labels=['non-participating load','TCL load'], alpha=0.8)
ax[1].axhline(S_MAX_LINE,linestyle=':',color='r',label='apparent-power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Apparent Power')
ax[1].set_xlim([start_datetime,max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
# ax[1].xaxis.set_major_locator(MultipleLocator(0.25)) 
# plt.gcf().autofmt_xdate() 

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(indices,np.array(AMBIENT).T[:-block_size:block_size,0],color='tab:orange')

#%% actual power plot

line_ind = 0        # root line
S_MAX_LINE = S_MAX[line_ind]
block_size = 10
start_datetime = np.datetime64('2028-08-05 00:00')

# downstream load coefficients and realized TCL modes for selected line
p_nom = bus_powers[1:]
if bus_reactive_powers is None:
    q_nom = LOAD_Q_OVER_P * p_nom
else:
    q_nom = bus_reactive_powers[1:]

tcl_q_over_p_vec = np.full(NUM_NODES, TCL_Q_OVER_P)

p_group_mat = CONTROLLED_RATIO * _group_downstream_matrix(
    F_mat, p_nom, node_to_group, NUM_NODES, NUM_GROUPS
)
q_group_mat = CONTROLLED_RATIO * _group_downstream_matrix(
    F_mat, p_nom * tcl_q_over_p_vec, node_to_group, NUM_NODES, NUM_GROUPS
)

p_np_line_nom = (1 - CONTROLLED_RATIO) * (F_mat.T @ p_nom)
q_np_line_nom = (1 - CONTROLLED_RATIO) * (F_mat.T @ q_nom)

m_abs_rec = np.array([[
    np.mean(mode_trial_rec[i][j], axis=1)
    for j in range(NUM_GROUPS)
] for i in range(len(mode_trial_rec))]).T

# actual non-participating and total line apparent power
P_unc = p_np_line_nom[line_ind] * full_sched
Q_unc = q_np_line_nom[line_ind] * full_sched
P_line = np.array([
    P_unc[t] + p_group_mat[line_ind, :] @ m_abs_rec[t, :, :]
    for t in range(NUM_STEPS)
])
Q_line = np.array([
    Q_unc[t] + q_group_mat[line_ind, :] @ m_abs_rec[t, :, :]
    for t in range(NUM_STEPS)
])
S_unc = np.sqrt(P_unc**2 + Q_unc**2)
S_line = np.sqrt(P_line**2 + Q_line**2)

# blockwise quantities for plotting
quant_unc = np.array([
    np.percentile(S_unc[(b-1)*block_size:b*block_size], 100*(1-DELTA))
    for b in range(1, int(NUM_STEPS/block_size))
])

quant_con = np.array([
    np.percentile(S_line[(b-1)*block_size:b*block_size,:], 100*(1-DELTA))
    for b in range(1, int(NUM_STEPS/block_size))
])

indices = start_datetime + (
    np.arange(block_size, NUM_STEPS, block_size) * TIME_INC
).astype('timedelta64[s]')

# temperature summaries
group_temps = np.array([[np.mean(re, axis=1) for re in rec] for rec in temp_trial_rec]).T

mean_temp = np.array([
    np.mean(group_temps[(b-1)*block_size:b*block_size,:,:])
    for b in range(1, int(NUM_STEPS/block_size))
])

high_quant_temp = np.array([
    np.percentile(group_temps[(b-1)*block_size:b*block_size,:,:],100*(1-DELTA))
    for b in range(1, int(NUM_STEPS/block_size))
])

low_quant_temp = np.array([
    np.percentile(group_temps[(b-1)*block_size:b*block_size,:,:],100*DELTA)
    for b in range(1, int(NUM_STEPS/block_size))
])

fig, ax = plt.subplots(3, 1, sharex=True, dpi=300, figsize=(10, 10))

ax[0].plot(indices, mean_temp, color='tab:blue')
ax[0].fill_between(
    indices,
    low_quant_temp,
    high_quant_temp,
    color='tab:blue',
    alpha=0.2
)
ax[0].axhline(BASE_TEMP[0], color='red', label='setpoint', linestyle=':')
ax[0].set_ylabel('Average TCL Temperature')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend()

ax[1].plot(indices, quant_unc, color='darkgreen', label='non-participating loads')
ax[1].plot(indices, quant_con, color='tab:purple', label='total load')
ax[1].axhline(S_MAX_LINE, linestyle=':', color='r', label='apparent-power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Apparent Power')
ax[1].set_xlim([start_datetime, max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(
    indices,
    np.array(AMBIENT).T[block_size::block_size, 0],
    color='tab:orange'
)

ax[2].set_xlabel('Time')
plt.tight_layout()



#%% actual voltage plot

node_groups = np.array([node_to_group[i] for i in range(NUM_NODES)], dtype=int)
controlled_p_node = CONTROLLED_RATIO * p_nom
controlled_q_node = CONTROLLED_RATIO * p_nom * tcl_q_over_p_vec
nonpart_p_node = (1 - CONTROLLED_RATIO) * p_nom
nonpart_q_node = (1 - CONTROLLED_RATIO) * q_nom

low_voltage_by_node = np.zeros((len(indices), NUM_NODES))
median_voltage_by_node = np.zeros((len(indices), NUM_NODES))
high_voltage_by_node = np.zeros((len(indices), NUM_NODES))

for out_ind, b in enumerate(range(1, int(NUM_STEPS / block_size))):
    block_slice = slice((b - 1) * block_size, b * block_size)
    m_block = m_abs_rec[block_slice, :, :]
    m_node_block = m_block[:, node_groups, :]

    P_node_block = (
        full_sched[block_slice, None, None] * nonpart_p_node[None, :, None]
        + controlled_p_node[None, :, None] * m_node_block
    )
    Q_node_block = (
        full_sched[block_slice, None, None] * nonpart_q_node[None, :, None]
        + controlled_q_node[None, :, None] * m_node_block
    )
    V_drop_block = (
        np.einsum('nm,tmr->tnr', R_VOLT, P_node_block)
        + np.einsum('nm,tmr->tnr', X_VOLT, Q_node_block)
    )
    if USE_SQUARED_VOLTAGE_MODEL:
        V_block = np.sqrt(np.maximum(V0**2 + 2.0 * V0 * V_drop_block, 0.0))
    else:
        V_block = V0 + V_drop_block

    low_voltage_by_node[out_ind, :] = np.percentile(V_block, 100 * DELTA, axis=(0, 2))
    median_voltage_by_node[out_ind, :] = np.percentile(V_block, 50, axis=(0, 2))
    high_voltage_by_node[out_ind, :] = np.percentile(V_block, 100 * (1 - DELTA), axis=(0, 2))

worst_actual_voltage_node = int(np.argmin(np.min(low_voltage_by_node, axis=0)))

fig, ax = plt.subplots(3, 1, sharex=True, dpi=300, figsize=(10, 10))

ax[0].plot(indices, mean_temp, color='tab:blue')
ax[0].fill_between(
    indices,
    low_quant_temp,
    high_quant_temp,
    color='tab:blue',
    alpha=0.2
)
ax[0].axhline(BASE_TEMP[0], color='red', label='setpoint', linestyle=':')
ax[0].set_ylabel('Average TCL Temperature')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend()

ax[1].plot(
    indices,
    median_voltage_by_node[:, worst_actual_voltage_node],
    color='tab:blue',
    label=f'node {worst_actual_voltage_node}',
)
ax[1].fill_between(
    indices,
    low_voltage_by_node[:, worst_actual_voltage_node],
    high_voltage_by_node[:, worst_actual_voltage_node],
    color='tab:blue',
    alpha=0.2,
)
ax[1].axhline(V_MIN, linestyle=':', color='r', label='voltage limits')
# ax[1].axhline(V_MAX, linestyle=':', color='r', alpha=0.45)
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('Worst-Node Voltage')
ax[1].set_xlim([start_datetime, max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(
    indices,
    np.array(AMBIENT).T[block_size::block_size, 0],
    color='tab:orange'
)

ax[2].set_xlabel('Time')
plt.tight_layout()
plt.close(fig)



#%% voltage by node and apparent power by line

block_size = 50
apparent_power_quantile = 100 * (1 - DELTA)
voltage_quantile = 100 * DELTA
num_blocks = int(NUM_STEPS / block_size)
block_indices = range(1, num_blocks)
line_loading_quantiles = np.zeros((num_blocks - 1, p_group_mat.shape[0]))
voltage_quantiles = np.zeros((num_blocks - 1, NUM_NODES))
line_violation_probs = np.zeros((num_blocks - 1, p_group_mat.shape[0]))
voltage_violation_probs = np.zeros((num_blocks - 1, NUM_NODES))

node_groups = np.array([node_to_group[i] for i in range(NUM_NODES)], dtype=int)
controlled_p_node = CONTROLLED_RATIO * p_nom
controlled_q_node = CONTROLLED_RATIO * p_nom * tcl_q_over_p_vec
nonpart_p_node = (1 - CONTROLLED_RATIO) * p_nom
nonpart_q_node = (1 - CONTROLLED_RATIO) * q_nom

for out_ind, b in enumerate(block_indices):
    block_slice = slice((b - 1) * block_size, b * block_size)
    m_block = m_abs_rec[block_slice, :, :]

    P_block = (
        full_sched[block_slice, None, None] * p_np_line_nom[None, :, None]
        + np.einsum('lg,tgn->tln', p_group_mat, m_block)
    )
    Q_block = (
        full_sched[block_slice, None, None] * q_np_line_nom[None, :, None]
        + np.einsum('lg,tgn->tln', q_group_mat, m_block)
    )
    S_block = np.sqrt(P_block**2 + Q_block**2)
    S_loading_block = S_block / S_MAX[None, :, None]
    line_loading_quantiles[out_ind, :] = np.percentile(
        S_loading_block,
        apparent_power_quantile,
        axis=(0, 2),
    )
    line_violation_probs[out_ind, :] = np.mean(
        S_loading_block > 1.0,
        axis=(0, 2),
    )

    m_node_block = m_block[:, node_groups, :]
    P_node_block = (
        full_sched[block_slice, None, None] * nonpart_p_node[None, :, None]
        + controlled_p_node[None, :, None] * m_node_block
    )
    Q_node_block = (
        full_sched[block_slice, None, None] * nonpart_q_node[None, :, None]
        + controlled_q_node[None, :, None] * m_node_block
    )
    V_drop_block = (
        np.einsum('nm,tmr->tnr', R_VOLT, P_node_block)
        + np.einsum('nm,tmr->tnr', X_VOLT, Q_node_block)
    )
    if USE_SQUARED_VOLTAGE_MODEL:
        V_block = np.sqrt(np.maximum(V0**2 + 2.0 * V0 * V_drop_block, 0.0))
    else:
        V_block = V0 + V_drop_block
    voltage_quantiles[out_ind, :] = np.percentile(
        V_block,
        voltage_quantile,
        axis=(0, 2),
    )
    voltage_violation_probs[out_ind, :] = np.mean(
        (V_block < V_MIN) | (V_block > V_MAX),
        axis=(0, 2),
    )

line_indices = np.arange(p_group_mat.shape[0])
worst_line = int(np.argmax(np.max(line_loading_quantiles, axis=0)))
network_envelope = np.max(line_loading_quantiles, axis=1)
node_indices = np.arange(NUM_NODES)
worst_voltage_node = int(np.argmin(np.min(voltage_quantiles, axis=0)))
voltage_network_envelope = np.min(voltage_quantiles, axis=1)
worst_violation_line = int(np.argmax(np.max(line_violation_probs, axis=0)))
line_violation_envelope = np.max(line_violation_probs, axis=1)
worst_voltage_violation_node = int(np.argmax(np.max(voltage_violation_probs, axis=0)))
voltage_violation_envelope = np.max(voltage_violation_probs, axis=1)

line_quantile_indices = start_datetime + (
    np.array([b * block_size for b in block_indices]) * TIME_INC
).astype('timedelta64[s]')

fig, ax = plt.subplots(2, 1, sharex=True, dpi=300, figsize=(10, 7))
for node in node_indices:
    ax[0].plot(
        line_quantile_indices,
        voltage_quantiles[:, node],
        color='0.45',
        alpha=0.22,
        linewidth=0.8,
    )

# ax[0].plot(
#     line_quantile_indices,
#     voltage_quantiles[:, worst_voltage_node],
#     color='tab:blue',
#     linewidth=2.0,
#     label=f'worst node {worst_voltage_node}',
# )
ax[0].plot(
    line_quantile_indices,
    voltage_network_envelope,
    color='black',
    linewidth=1.4,
    linestyle='--',
    label='network envelope',
)
ax[0].axhline(V_MIN, linestyle=':', color='r', label='voltage limits')
# ax[0].axhline(V_MAX, linestyle=':', color='r', alpha=0.45)
ax[0].set_ylabel(f'Block {DELTA:.2f}-Quantile of Voltage')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend(loc='lower right')

for ell in line_indices:
    ax[1].plot(
        line_quantile_indices,
        line_loading_quantiles[:, ell],
        color='0.45',
        alpha=0.22,
        linewidth=0.8,
    )

# ax[1].plot(
#     line_quantile_indices,
#     line_loading_quantiles[:, worst_line],
#     color='tab:purple',
#     linewidth=2.0,
#     label=f'worst line {worst_line}',
# )
ax[1].plot(
    line_quantile_indices,
    network_envelope,
    color='black',
    linewidth=1.4,
    linestyle='--',
    label='network envelope',
)

ax[1].axhline(1.0, linestyle=':', color='r', label='apparent-power limit')

ax[1].set_ylabel(f'Block {1 - DELTA:.2f}-Quantile of Normalized Apparent Power')
ax[1].set_xlabel('Time')
ax[1].set_xlim([start_datetime, max(line_quantile_indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='upper right')
plt.tight_layout()
plt.close(fig)



#%% voltage and apparent-power violation probabilities

fig, ax = plt.subplots(2, 1, sharex=True, dpi=300, figsize=(10, 7))
for node in node_indices:
    ax[0].plot(
        line_quantile_indices,
        voltage_violation_probs[:, node],
        color='0.45',
        alpha=0.22,
        linewidth=0.8,
    )

ax[0].plot(
    line_quantile_indices,
    voltage_violation_probs[:, worst_voltage_violation_node],
    color='tab:blue',
    linewidth=2.0,
    label=f'worst node {worst_voltage_violation_node}',
)
ax[0].plot(
    line_quantile_indices,
    voltage_violation_envelope,
    color='black',
    linewidth=1.4,
    linestyle='--',
    label='network envelope',
)
ax[0].axhline(DELTA, linestyle=':', color='r', label='violation threshold')
ax[0].set_ylabel('Block Voltage Violation Probability')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend(loc='upper right')

for ell in line_indices:
    ax[1].plot(
        line_quantile_indices,
        line_violation_probs[:, ell],
        color='0.45',
        alpha=0.22,
        linewidth=0.8,
    )

ax[1].plot(
    line_quantile_indices,
    line_violation_probs[:, worst_violation_line],
    color='tab:purple',
    linewidth=2.0,
    label=f'worst line {worst_violation_line}',
)
ax[1].plot(
    line_quantile_indices,
    line_violation_envelope,
    color='black',
    linewidth=1.4,
    linestyle='--',
    label='network envelope',
)
ax[1].axhline(DELTA, linestyle=':', color='r', label='violation threshold')
ax[1].set_ylabel('Block Apparent-Power Violation Probability')
ax[1].set_xlabel('Time')
ax[1].set_xlim([start_datetime, max(line_quantile_indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='upper right')
plt.tight_layout()
plt.close(fig)




#%% save variables
dic = {}

# true thermal parameters
dic['TIME_INC'] = TIME_INC
dic['THERM_RES'] = THERM_RES
dic['THERM_CAP'] = THERM_CAP
dic['THERM_ETA'] = THERM_ETA
dic['P_EL'] = P_EL

# thermal parameters
dic['NUM_GROUPS'] = NUM_GROUPS
dic['RATE'] = RATE
dic['AMBIENT'] = AMBIENT
dic['INPUT_GAIN'] = INPUT_GAIN
dic['NOISE_VAR'] = NOISE_VAR
dic['INIT_TEMP'] = INIT_TEMP
dic['TEMP_LOW'] = TEMP_LOW
dic['TEMP_HIGH'] = TEMP_HIGH

# LTI formulation
dic['BASE_TEMP'] = BASE_TEMP
dic['BASE_MODE'] = BASE_MODE
dic['DELTA'] = DELTA

# distribution system params
dic['NODES_IN_GROUPS'] = NODES_IN_GROUPS
dic['S_MAX'] = S_MAX
dic['S_LIMIT_MULTIPLIER'] = S_LIMIT_MULTIPLIER
dic['S_LIMIT_FLOOR'] = S_LIMIT_FLOOR
dic['TCL_Q_OVER_P'] = TCL_Q_OVER_P
dic['LOAD_Q_OVER_P'] = LOAD_Q_OVER_P
dic['LINE_INDICES'] = LINE_INDICES
dic['ENFORCE_VOLTAGE_CONSTRAINTS'] = ENFORCE_VOLTAGE_CONSTRAINTS
dic['V_MIN'] = V_MIN
dic['V_MAX'] = V_MAX
dic['V0'] = V0
dic['VOLTAGE_NODE_INDICES'] = VOLTAGE_NODE_INDICES
dic['NEAR_DUPLICATE_DIRECTION_TOL'] = NEAR_DUPLICATE_DIRECTION_TOL
dic['NEAR_DUPLICATE_NORM_REL_TOL'] = NEAR_DUPLICATE_NORM_REL_TOL

# adaptive alg parameters
dic['LAM'] = LAM
dic['ETA'] = ETA
dic['EXPLORE_DURATION'] = EXPLORE_DURATION
dic['EXPLORE_SCALE'] = EXPLORE_SCALE
dic['RESET_COND'] = RESET_COND
dic['MU'] = MU
dic['ZETA'] = ZETA
dic['PRE_GAIN'] = PRE_GAIN
dic['XI_BUFFER_SCALE'] = XI_BUFFER_SCALE

# simulation parameters
dic['NUM_STEPS'] = NUM_STEPS
dic['SEED'] = SEED
dic['NUM_TRIALS'] = NUM_TRIALS
dic['full_sched'] = full_sched
dic['K_rec'] = K_rec
dic['U_rec'] = U_rec
dic['policy_cost_rec'] = policy_cost_rec
dic['learning_block_size'] = learning_block_size
dic['learning_indices'] = learning_indices
dic['learning_realized_cost'] = learning_realized_cost
dic['learning_oracle_cost'] = learning_oracle_cost
dic['learning_cost_gap'] = learning_cost_gap
dic['policy_learning_indices'] = policy_learning_indices
dic['learning_policy_cost'] = learning_policy_cost
dic['policy_oracle_cost'] = policy_oracle_cost
dic['learning_policy_suboptimality'] = learning_policy_suboptimality
dic['line_loading_quantiles'] = line_loading_quantiles
dic['line_quantile_indices'] = line_quantile_indices
dic['worst_line'] = worst_line
dic['network_envelope'] = network_envelope
dic['voltage_quantiles'] = voltage_quantiles
dic['worst_voltage_node'] = worst_voltage_node
dic['voltage_network_envelope'] = voltage_network_envelope
dic['line_violation_probs'] = line_violation_probs
dic['voltage_violation_probs'] = voltage_violation_probs
dic['worst_violation_line'] = worst_violation_line
dic['worst_voltage_violation_node'] = worst_voltage_violation_node
dic['line_violation_envelope'] = line_violation_envelope
dic['voltage_violation_envelope'] = voltage_violation_envelope
dic['worst_actual_voltage_node'] = worst_actual_voltage_node
dic['low_voltage_by_node'] = low_voltage_by_node
dic['median_voltage_by_node'] = median_voltage_by_node
dic['high_voltage_by_node'] = high_voltage_by_node

# initialized constraints
dic['ALPHA_MAT_ACTUAL'] = ALPHA_MAT_ACTUAL
dic['num_constraints_after_psd_pruning'] = num_constraints_after_psd_pruning
dic['num_constraints_after_pruning'] = num_constraints_after_pruning
dic['BETA'] = BETA

# distribution system
dic['dist_system'] = dist_system
dic['NUM_NODES'] = NUM_NODES

# node/group mappings
dic['node_to_group'] = node_to_group
dic['bus_powers'] = bus_powers
dic['bus_reactive_powers'] = bus_reactive_powers
dic['tcls_per_node'] = tcls_per_node
dic['tcl_to_node'] = tcl_to_node
dic['tcl_index'] = tcl_index
dic['NUM_TCLS'] = NUM_TCLS

# voltage/injection constraints
dic['F_mat'] = F_mat
dic['R_VOLT'] = R_VOLT
dic['X_VOLT'] = X_VOLT
dic['P_nom_line'] = P_nom_line
dic['Q_nom_line'] = Q_nom_line
dic['S_nom_line'] = S_nom_line

# LQR cost and constraints
dic['Q'] = Q
dic['R'] = R
dic['expected_total_constraints'] = expected_total_constraints
dic['policy_update_steps'] = policy_update_steps
dic['QUANT'] = QUANT
dic['XI'] = XI

# true system matrices
dic['A'] = A
dic['B'] = B
dic['Theta'] = Theta
dic['W'] = W
dic['Qb'] = Qb

# random/init state objects
dic['rng'] = rng
dic['init_temps'] = init_temps

# %%


