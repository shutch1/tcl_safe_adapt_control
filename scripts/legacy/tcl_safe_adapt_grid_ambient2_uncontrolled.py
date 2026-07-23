#%% imports
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import cvxpy as cp
import scipy as sp
from datetime import datetime
import seaborn as sb
import time
from safe_adapt2 import safe_adapt, delete_dominated, compute_power_consts,interpolate_15min_data
from ieee123_csv.load_ieee123_network import load_ieee123
import pickle as pk
from tqdm import tqdm
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import MultipleLocator
import pandas as pd
from pathlib import Path

file_dir = Path(__file__).resolve().parent
cwd = Path.cwd()
relative_dir = file_dir.relative_to(cwd)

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
P_MAX = 1.7 # p.u.
CONTROLLED_RATIO = 0.5 # ratio of rated power that is attributable to a TCL

# adaptive alg parameters
LAM = 10.0
ETA = 10.0
EXPLORE_DURATION = int(1000)
EXPLORE_SCALE = 1.0
RESET_COND = 1.1
MU = 50.0
ZETA = 0.1
PRE_GAIN = -0.0*np.diag([1.0,1.0,1.0])
XI_BUFFER_SCALE = 10.0
SKIP_STEP = 50

# simulation parameters
NUM_STEPS = 15000
SEED = 2
NUM_TRIALS = 50

#%% setup sim and run
# load load data
load_data = pd.read_csv(relative_dir / 'load_data_processed.csv',header=None).iloc[:,1].to_numpy()
load_data_15min = interpolate_15min_data(load_data, TIME_INC, NUM_STEPS)[1]
full_sched = load_data_15min*(0.6/np.max(load_data_15min)) #0.6*np.ones(NUM_STEPS)
# full_sched = 0.6*np.ones(NUM_STEPS)

# generate ambient temperature
load_temps = pd.read_csv(relative_dir / 'processed_temp.csv',header=None).iloc[:,1].to_numpy()
interpolate_15min_data(load_temps,TIME_INC, NUM_STEPS, 3600)
temps_15min = interpolate_15min_data(load_temps,TIME_INC, NUM_STEPS, 3600)
AMBIENT = [temps_15min[1]+0.1*np.random.randn(NUM_STEPS) for i in range(NUM_GROUPS)]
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
tcls_per_node = []
tcl_to_node = 3*[{}]
tcl_index = 3*[0]
for node in range(NUM_NODES):
    num_tcls = int(bus_powers[node+1]*CONTROLLED_RATIO*1e3//P_EL) # indexed +1 because no TCLs are root, *1000 converts pu (base=MW) to kW
    group = node_to_group[node] # group that node belongs
    for tcl in range(num_tcls):
        tcl_to_node[group][tcl_index[group]] = node
        tcl_index[group] += 1
NUM_TCLS = tcl_index

# compute constraints on injections
F_mat = np.linalg.inv(dist_system['incidence'])
power_constraints = compute_power_consts(F_mat, bus_powers, full_sched, BASE_MODE, P_MAX, node_to_group, NUM_NODES, CONTROLLED_RATIO, NUM_STEPS, NUM_GROUPS)
full_sched_for_control = np.concatenate([np.max([full_sched[:-SKIP_STEP], full_sched[SKIP_STEP:]],axis=0),full_sched[-SKIP_STEP:]]) # control sees SKIP_STEPs ahead if it's larger
power_constraints_for_controller = compute_power_consts(F_mat, bus_powers, full_sched_for_control, BASE_MODE, P_MAX, node_to_group, NUM_NODES, CONTROLLED_RATIO, NUM_STEPS, NUM_GROUPS)

# # remove redundant constraints
# downstream_power_reduced, selected_nodes = delete_dominated(power_constraints,+1)

# solve for constraint multiplier given pre gain
const_mult = np.block([[np.eye(NUM_GROUPS),np.zeros((NUM_GROUPS,NUM_GROUPS))],[PRE_GAIN,np.eye(NUM_GROUPS)]]).T

# add to alpha
ALPHA = NUM_STEPS*[[]]
for t in range(NUM_STEPS): 
    ALPHA[t] = [np.concatenate(([[0,0,0]],power_constraints[t]),axis=1).T,
                np.array([[1,0,0,0,0,0]]).T, np.array([[0,1,0,0,0,0]]).T, np.array([[0,0,1,0,0,0]]).T,
                np.array([[-1,0,0,0,0,0]]).T, np.array([[0,-1,0,0,0,0]]).T, np.array([[0,0,-1,0,0,0]]).T]

ALPHA_FOR_CONTROLLER = NUM_STEPS*[[]]
for t in range(NUM_STEPS): 
    ALPHA_FOR_CONTROLLER[t] = [np.concatenate(([[0,0,0]],power_constraints_for_controller[t]),axis=1).T,
                np.array([[1,0,0,0,0,0]]).T, np.array([[0,1,0,0,0,0]]).T, np.array([[0,0,1,0,0,0]]).T,
                np.array([[-1,0,0,0,0,0]]).T, np.array([[0,-1,0,0,0,0]]).T, np.array([[0,0,-1,0,0,0]]).T]

# LQR cost and constraint
Q = np.eye(NUM_GROUPS)
R = np.eye(NUM_GROUPS)
Qb = np.block([[Q,np.zeros((Q.shape[0],R.shape[0]))],[np.zeros((R.shape[0],Q.shape[0])), R]])
Qb_PRE_GAIN = np.block([[Q + PRE_GAIN.T @ R @ PRE_GAIN, PRE_GAIN.T @ R],[R @ PRE_GAIN, R]])
# ALPHA = [np.array([[0,0,0,1,1,1]]).T/0.3] # power limits

ALPHA_PRE_GAIN = [[const_mult @ alpha for alpha in alphas] for alphas in ALPHA]
ALPHA_PRE_GAIN_FOR_CONTROLLER = [[const_mult @ alpha for alpha in alphas] for alphas in ALPHA_FOR_CONTROLLER]
ALPHA_MAT_FOR_CONTROLLER = [[alpha @ alpha.T for alpha in alphas] for alphas in ALPHA_PRE_GAIN_FOR_CONTROLLER] # outer product of alphas
ALPHA_MAT_ACTUAL = [[alpha @ alpha.T for alpha in alphas] for alphas in ALPHA_PRE_GAIN]
NUM_CONSTS = len(ALPHA[0])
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

# exact SDP controller
controller = safe_adapt(NUM_TCLS, NUM_GROUPS, BASE_TEMP, ETA, W, ALPHA_MAT_FOR_CONTROLLER, XI, Qb_PRE_GAIN, MU, RESET_COND, EXPLORE_DURATION, LAM, Theta, ZETA, XI_BUFFER_SCALE, PRE_GAIN, ALPHA_MAT_ACTUAL, F_mat, bus_powers, full_sched_for_control, P_MAX, node_to_group, NUM_NODES, CONTROLLED_RATIO)
opt_list = []
for t in tqdm(range(0,NUM_STEPS,SKIP_STEP)):
    opt_list += controller.exact_constrained_SDP(t)

#%%
# record constraint and cost value
constraint_rec = np.zeros((NUM_STEPS,NUM_TRIALS, NUM_CONSTS))
cost_rec = np.zeros((NUM_STEPS,NUM_TRIALS))
deviation_rec = np.zeros((NUM_STEPS,NUM_TRIALS, NUM_CONSTS))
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

        # if t == 6500:
        #     print('at 6500')
        
        # # control algorithm
        # if t == EXPLORE_DURATION:
        #     Theta_0_full = controller.est_system(np.concatenate((actual_state_rec[:t-2,:], actual_input_rec[:t-2,:], actual_ambient_rec[:t-2,:]),axis=1),actual_state_rec[1:t-1,:], np.zeros((NUM_GROUPS,3*NUM_GROUPS)), 0)[0]
        #     Sigma = np.zeros((2*NUM_GROUPS, 2*NUM_GROUPS))
        #     Sigma[:NUM_GROUPS,:NUM_GROUPS] = sp.linalg.solve_discrete_lyapunov(Theta_0_full[:NUM_GROUPS,:NUM_GROUPS], W)
        #     Theta_hat_full = Theta_0_full

        # if t <= EXPLORE_DURATION:
        #     exploration_noise = EXPLORE_SCALE*rng.random((NUM_GROUPS,1))
        #     proposed_modes = controller.input_to_modes(exploration_noise, temps, est_base_mode)
        # else:
        #     Sigma, Sigma_bar, est_base_mode = controller.optimistic_phase_upd(actual_input_rec[:t-1,:],actual_ambient_rec[:t-1,:], actual_state_rec[:t-1,:], Sigma, Sigma_bar, Theta_0_full, t, SKIP_STEP, est_base_mode, [AMBIENT[i][t] for i in range(NUM_GROUPS)], BASE_TEMP)
        #     K, U = controller.extract_policy(Sigma)
        #     control_input = np.expand_dims(rng.multivariate_normal((K @ control_state).flatten(), U),axis=1)

        #     # convert control input to TCL modes
        #     proposed_modes = controller.input_to_modes(PRE_GAIN @ control_state + control_input, temps, est_base_mode)

        # convert proposed modes to actual modes
        for j in range(NUM_GROUPS):
            for i in range(NUM_TCLS[j]):
                if temps[j][i] < TEMP_LOW[j]:
                    modes[j][i] = 0
                elif temps[j][i] > TEMP_HIGH[j]: 
                    modes[j][i] = 1
                # else:
                #     modes[j][i] = proposed_modes[j][i]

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

        # evaluate original [x; u] constraints, not pre-gain constraints
        xu = np.concatenate([control_state.ravel(), u_dev])

        for i in range(NUM_CONSTS):
            constraint_rec[t, trial, i] = xu @ ALPHA[t][i].ravel()

        cost_rec[t, trial] = xu @ Qb @ xu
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

#%%
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
np.save(relative_dir / f"{timestamp}_const_unc", constraint_rec)
np.save(relative_dir / f"{timestamp}_cost_unc", cost_rec)
np.save(relative_dir / f"{timestamp}_dev_unc", deviation_rec)
with open(relative_dir / f"{timestamp}_mode_unc",'wb') as file: pk.dump(mode_trial_rec, file)
with open(relative_dir / f"{timestamp}_temp_unc",'wb') as file: pk.dump(temp_trial_rec, file)

actual_power_plot_dic = {}

# main plot settings
actual_power_plot_dic['TIME_INC'] = TIME_INC

# simulation / problem parameters used in the plot
actual_power_plot_dic['NUM_STEPS'] = NUM_STEPS
actual_power_plot_dic['NUM_GROUPS'] = NUM_GROUPS
actual_power_plot_dic['NUM_TRIALS'] = NUM_TRIALS
actual_power_plot_dic['DELTA'] = DELTA
actual_power_plot_dic['CONTROLLED_RATIO'] = CONTROLLED_RATIO
actual_power_plot_dic['P_MAX'] = P_MAX
actual_power_plot_dic['BASE_TEMP'] = BASE_TEMP

# distribution/network quantities
actual_power_plot_dic['F_mat'] = F_mat
actual_power_plot_dic['bus_powers'] = bus_powers
actual_power_plot_dic['node_to_group'] = node_to_group
actual_power_plot_dic['NUM_NODES'] = NUM_NODES

# raw simulation records used to construct the plotted quantities
actual_power_plot_dic['AMBIENT'] = AMBIENT
actual_power_plot_dic['full_sched'] = full_sched

save_path = relative_dir / f"{timestamp}_dic_unc.pk"

with open(save_path, 'wb') as f:
    pk.dump(actual_power_plot_dic, f)



#%%
fig, ax = plt.subplots(3,1,sharex=True,dpi=300,figsize=(10,7))
block_size = 100
quants = [np.mean(cost_rec[(b-1)*block_size:b*block_size,:]) for b in range(1,int(NUM_STEPS/block_size))]
ax[0].plot(np.arange(block_size,NUM_STEPS,block_size), quants)
opt_costs = [np.trace(Qb_PRE_GAIN @ opt_list[i]) for i in range(2,len(opt_list),3)]
ax[0].plot(np.arange(0,NUM_STEPS,SKIP_STEP), opt_costs)
for j in [0]:#range(len(ALPHA[0])):
    quants = [np.percentile(constraint_rec[(b-1)*block_size:b*block_size,:,j],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
    ax[1].plot(np.arange(block_size,NUM_STEPS,block_size), quants,label='constraint '+str(j))
ax[1].axhline(BETA,linestyle=':',color='r',label='constraint thresh')
# ax[0].legend()
ax[2].plot(full_sched)
ax[2].plot(full_sched_for_control)
# ax[0].set_xlim([6000,8000])
# ax[0].set_ylim([0,1.5])

#%%
downstream_powers = F_mat.T * bus_powers[1:]
downstream_power_matrix = np.concatenate([np.sum(downstream_powers[:,[node_to_group[i] == j for i in range(NUM_NODES)]],axis=1,keepdims=True) for j in range(NUM_GROUPS)],axis=1)
power_limits = P_MAX*np.ones((downstream_powers.shape[0],1))
uncontrolled_powers = np.array([(1-CONTROLLED_RATIO)*downstream_power_matrix[0,:] @ np.ones((3,1))*full_sched[t]  for t in range(NUM_STEPS)])
controlled_powers = np.array([constraint_rec[t,:,0]*(power_limits[0] - CONTROLLED_RATIO*downstream_power_matrix[0,:] @ np.array([mode[t] for mode in BASE_MODE]).T - (1-CONTROLLED_RATIO)*downstream_power_matrix[0,:] @ np.ones((3,1))*full_sched[t]) + CONTROLLED_RATIO*downstream_power_matrix[0,:] @ np.array([mode[t] for mode in BASE_MODE]).T for t in range(NUM_STEPS)])

fig, ax = plt.subplots(3,1,sharex=True,dpi=300,figsize=(10,10))
block_size = 10
start_datetime = np.datetime64('2028-08-05 00:00')
quants_dev = [np.mean(deviation_rec[(b-1)*block_size:b*block_size,:]) for b in range(1,int(NUM_STEPS/block_size))]
opt_costs = [np.trace(Q @ opt_list[i][:3,:3]) for i in range(2,len(opt_list),3)]
quant_unc = [np.percentile(uncontrolled_powers[(b-1)*block_size:b*block_size],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
quant_con = [np.percentile(controlled_powers[(b-1)*block_size:b*block_size],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
quant_temp = [np.array(AMBIENT).T[(b-1)*block_size:b*block_size] for b in range(1,int(NUM_STEPS/block_size))]

indices = start_datetime + (np.arange(0,NUM_STEPS-block_size,block_size)*TIME_INC).astype('timedelta64[s]')
opt_indices = start_datetime + (np.arange(0,NUM_STEPS,SKIP_STEP)*TIME_INC).astype('timedelta64[s]')
ax[0].plot(indices, quants_dev,label='realized')
ax[0].plot(opt_indices, opt_costs,label='optimal')
ax[0].set_ylabel('Squared Deviation from Temp Setpoint')
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
ax[0].legend()

ax[1].stackplot(indices, quant_unc, quant_con, colors=['darkgreen','tab:purple'],labels=['non-participating load','TCL load'], alpha=0.8)
ax[1].axhline(P_MAX,linestyle=':',color='r',label='power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Line Power')
ax[1].set_xlim([start_datetime,max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
# ax[1].xaxis.set_major_locator(MultipleLocator(0.25)) 
# plt.gcf().autofmt_xdate() 

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(indices,np.array(AMBIENT).T[:-block_size:block_size,0],color='tab:orange')

plt.savefig('deviation_power.png', transparent=True)
plt.show()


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
ax[1].plot(indices, np.array(quant_con)+np.array(quant_unc), color='tab:purple', label='total load')
# ax[1].stackplot(indices, quant_unc, quant_con, colors=['darkgreen','tab:purple'],labels=['non-participating load','TCL load'], alpha=0.8)
ax[1].axhline(P_MAX,linestyle=':',color='r',label='power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Line Power')
ax[1].set_xlim([start_datetime,max(indices)])
ax[1].xaxis.set_major_formatter(mdates.DateFormatter('%a %H:%M'))
# ax[1].xaxis.set_major_locator(MultipleLocator(0.25)) 
# plt.gcf().autofmt_xdate() 

ax[2].set_ylabel('Ambient Temperature (degC)')
ax[2].plot(indices,np.array(AMBIENT).T[:-block_size:block_size,0],color='tab:orange')

#%% actual power plot

line_ind = 0        # root line
block_size = 1
start_datetime = np.datetime64('2028-08-05 00:00')

# downstream load coefficients by TCL group for selected line
downstream_powers = F_mat.T * bus_powers[1:]
downstream_power_matrix = np.concatenate([
    np.sum(
        downstream_powers[:, [node_to_group[i] == j for i in range(NUM_NODES)]],
        axis=1,
        keepdims=True
    )
    for j in range(NUM_GROUPS)
], axis=1)

d_line = downstream_power_matrix[line_ind, :]   # shape: (NUM_GROUPS,)

# absolute realized TCL mode fractions, shape: (NUM_STEPS, NUM_GROUPS)
m_abs_rec = np.column_stack([
    np.mean(mode_rec[j], axis=1)
    for j in range(NUM_GROUPS)
])

# actual non-participating and total line power
p_unc = np.array([
    (1 - CONTROLLED_RATIO) * d_line @ np.ones(NUM_GROUPS) * full_sched[t]
    for t in range(NUM_STEPS)
])

p_tcl = np.array([
    CONTROLLED_RATIO * d_line @ m_abs_rec[t, :]
    for t in range(NUM_STEPS)
])

p_total = p_unc + p_tcl

# blockwise quantities for plotting
quant_unc = np.array([
    np.percentile(p_unc[(b-1)*block_size:b*block_size], 100*(1-DELTA))
    for b in range(1, int(NUM_STEPS/block_size))
])

quant_con = np.array([
    np.percentile(p_total[(b-1)*block_size:b*block_size], 100*(1-DELTA))
    for b in range(1, int(NUM_STEPS/block_size))
])

indices = start_datetime + (
    np.arange(block_size, NUM_STEPS, block_size) * TIME_INC
).astype('timedelta64[s]')

# temperature summaries
ave_temps = np.mean(np.array([
    np.mean(rec, axis=1)
    for rec in temp_rec
]), axis=0).T

max_temps = np.max(np.array([
    np.max(rec, axis=1)
    for rec in temp_rec
]), axis=0).T

min_temps = np.min(np.array([
    np.min(rec, axis=1)
    for rec in temp_rec
]), axis=0).T

fig, ax = plt.subplots(3, 1, sharex=True, dpi=300, figsize=(10, 10))

ax[0].plot(indices, ave_temps[block_size::block_size], color='tab:blue')
ax[0].fill_between(
    indices,
    min_temps[block_size::block_size],
    max_temps[block_size::block_size],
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
ax[1].axhline(P_MAX, linestyle=':', color='r', label='power limit')
ax[1].spines['top'].set_visible(False)
ax[1].spines['right'].set_visible(False)
ax[1].legend(loc='lower right')
ax[1].set_ylabel('0.95-Quantile of Line Power')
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
plt.show()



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
dic['P_MAX'] = P_MAX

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

# initialized constraints
dic['ALPHA'] = ALPHA
dic['BETA'] = BETA

# distribution system
dic['dist_system'] = dist_system
dic['NUM_NODES'] = NUM_NODES

# node/group mappings
dic['node_to_group'] = node_to_group
dic['bus_powers'] = bus_powers
dic['tcls_per_node'] = tcls_per_node
dic['tcl_to_node'] = tcl_to_node
dic['tcl_index'] = tcl_index
dic['NUM_TCLS'] = NUM_TCLS

# voltage/injection constraints
dic['F_mat'] = F_mat

# LQR cost and constraints
dic['Q'] = Q
dic['R'] = R
dic['NUM_CONSTS'] = NUM_CONSTS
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

# controller/results
dic['controller'] = controller

with open('sim_variables.pk', 'wb') as f:
    pk.dump(dic, f)
# %%
