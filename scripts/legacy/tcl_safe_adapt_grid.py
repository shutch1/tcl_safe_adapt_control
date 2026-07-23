#%% imports
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy as sp
from datetime import datetime
import seaborn as sb
import time
from safe_adapt import safe_adapt, delete_dominated
from ieee123_csv.load_ieee123_network import load_ieee123
import pickle as pk


#%% sim parameters
# true thermal parameters
TIME_INC = 600   # time increment (sec)
THERM_RES = 2   # thermal resistance (degC/kW)
THERM_CAP = 2   # thermal capacitance (kWh/degC)
THERM_ETA = 2.5       # COP (dimensionless)
P_EL = 5.6      # electric power (kW)

# thermal parameters
NUM_GROUPS = 3
RATE = 3*[np.exp(-(TIME_INC/(THERM_RES*THERM_CAP)/3600))]
AMBIENT = 3*[30]
INPUT_GAIN = [(1-RATE[i])*THERM_RES*THERM_ETA*P_EL for i in range(NUM_GROUPS)]
NOISE_VAR = 3*[0.1]
INIT_TEMP = 3*[20.0]
TEMP_LOW = 3*[19]
TEMP_HIGH = 3*[21]

# LTI formulation
BASE_TEMP = 3*[20]
BASE_MODE = [((RATE[i]-1)*BASE_TEMP[i] + (1 - RATE[i])*AMBIENT[i])/INPUT_GAIN[i] for i in range(NUM_GROUPS)]
DELTA = 0.05 # constraint prob threshold

# distribution system params
NODES_IN_GROUPS = [np.arange(9).tolist(),np.arange(9,39).tolist(), np.arange(39,55).tolist()] # list of nodes within each group
V_MIN = 0.98
V_MAX = 1.02

# adaptive alg parameters
LAM = 3.0
ETA = 1.0
EXPLORE_DURATION = int(1000)
EXPLORE_SCALE = 0.01
RESET_COND = 1.1
MU = 5.0
ZETA = 0.002
PRE_GAIN = np.diag([-0.2,-0.2,-0.2])
XI_BUFFER_SCALE = 0.0

# simulation parameters
NUM_STEPS = 5000
SEED = 1
NUM_TRIALS = 10

#%% setup sim
# initialize constraints
ALPHA = []
BETA = []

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
    num_tcls = int(bus_powers[node+1]*1e3//P_EL) # indexed +1 because no TCLs are root, *1000 converts pu (base=MW) to kW
    group = node_to_group[node] # group that node belongs
    for tcl in range(num_tcls):
        tcl_to_node[group][tcl_index[group]] = node
        tcl_index[group] += 1
NUM_TCLS = tcl_index

# compute constraints on injections
F_mat = np.linalg.inv(dist_system['incidence'])
Dr = np.diag(dist_system['line_resistance_pu'])
inj_to_voltage = 2*F_mat @ Dr @ F_mat.T # LinDist mapping from power injections to voltage change
v_upper = inj_to_voltage/(1-V_MIN)/1e3 # constraint matrix for power upper bound (voltage lower bound)
v_upper_group = np.concatenate([np.max([v_upper[:,[node_to_group[i] == j for i in range(NUM_NODES)]]],axis=2).T*NUM_TCLS[j]*P_EL for j in range(3)],axis=1) # conversion to proportion in each group that are on
v_upper_const = np.zeros(v_upper_group.shape)
for i in range(len(v_upper_group)): 
    v_upper_const[i,:] = v_upper_group[i,:]/(1 - sum([v_upper_group[i,j]*BASE_MODE[j] for j in range(3)])) # divide by RHS of constraint

# remove redundant constraints
v_upper_reduced, selected_nodes = delete_dominated(v_upper_group,+1)
const_mult = np.block([[np.eye(NUM_GROUPS),np.zeros((NUM_GROUPS,NUM_GROUPS))],[PRE_GAIN,np.eye(NUM_GROUPS)]]).T

# add to alpha
ALPHA += [const_mult @ np.concatenate(([[0,0,0]],v_upper_reduced[[i],:]),axis=1).T for i in range(len(v_upper_reduced))]

# LQR cost and constraint
Q = np.eye(NUM_GROUPS)
R = np.eye(NUM_GROUPS)
Q_comb = np.block([[Q,np.zeros((Q.shape[0],R.shape[0]))],[np.zeros((R.shape[0],Q.shape[0])), R]])
# ALPHA = [np.array([[0,0,0,1,1,1]]).T/0.3] # power limits
ALPHA += [const_mult @ np.array([[1,0,0,0,0,0]]).T, np.array([[0,1,0,0,0,0]]).T, np.array([[0,0,1,0,0,0]]).T] # temperature upper limits
ALPHA += [const_mult @ np.array([[-1,0,0,0,0,0]]).T, np.array([[0,-1,0,0,0,0]]).T, np.array([[0,0,-1,0,0,0]]).T] # temperature lower limits
ALPHA_MAT = [alpha @ alpha.T for alpha in ALPHA] # outer product of alphas
NUM_CONSTS = len(ALPHA)
BETA = 1.0 # constraint limit
QUANT = sp.stats.norm.ppf(1-DELTA) # Gaussian quantile
XI = BETA**2/QUANT**2

# true system matrices
A = np.diag(RATE)
B = np.diag(INPUT_GAIN)
Theta = np.concatenate((A,B),axis=1)
W = np.diag(NOISE_VAR)
Qb = np.block([[Q,np.zeros((NUM_GROUPS,NUM_GROUPS))],[np.zeros((NUM_GROUPS,NUM_GROUPS)),R]])
rng = np.random.default_rng(SEED)
init_temps = [INIT_TEMP[i]*np.ones(NUM_TCLS[i]) for i in range(NUM_GROUPS)]

# exact SDP controller
controller = safe_adapt(NUM_TCLS, NUM_GROUPS, BASE_TEMP, BASE_MODE, ETA, W, ALPHA_MAT, XI, Qb, MU, RESET_COND, EXPLORE_DURATION, LAM, Theta, ZETA, XI_BUFFER_SCALE, PRE_GAIN)
K_opt, U_opt, Sigma_optimal = controller.exact_constrained_SDP()

#%% run
# record constraint and cost value
constraint_rec = np.zeros((NUM_STEPS,NUM_TRIALS, NUM_CONSTS))
cost_rec = np.zeros((NUM_STEPS,NUM_TRIALS))

# simulation loop
for trial in range(NUM_TRIALS):
    # recording
    temp_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_GROUPS)]
    mode_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_GROUPS)]
    state_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    input_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    fict_rec = np.zeros((NUM_STEPS, NUM_GROUPS))
    actual_input_rec = np.zeros((NUM_STEPS, NUM_GROUPS))

    print('starting trial ',trial)
    trial_start_time = time.time()
    temps = init_temps
    modes = [np.zeros(NUM_TCLS[i]) for i in range(NUM_GROUPS)]
    last_logdet = 1
    Sigma_bar = None
    for t in range(NUM_STEPS):
        # convert TCL temp to control state
        control_state = controller.temp_to_state(temps)
        
        # control algorithm
        if t == EXPLORE_DURATION:
            Theta_0 = controller.est_system(np.concatenate((state_rec[:t-2,:], actual_input_rec[:t-2,:]),axis=1),state_rec[1:t-1,:], np.zeros((NUM_GROUPS,2*NUM_GROUPS)), 0)[0]
            Sigma = np.zeros((2*NUM_GROUPS, 2*NUM_GROUPS))
            Sigma[:NUM_GROUPS,:NUM_GROUPS] = sp.linalg.solve_discrete_lyapunov(Theta_0[:NUM_GROUPS,:NUM_GROUPS], W)

        if t <= EXPLORE_DURATION:
            control_input = EXPLORE_SCALE*rng.uniform(-1,1,(NUM_GROUPS,1))
        else:
            Sigma, Sigma_bar, last_logdet = controller.optimistic_phase_upd(actual_input_rec[:t-1,:], state_rec[:t-1,:], last_logdet, Sigma, Sigma_bar, Theta_0, t)
            K, U = controller.extract_policy(Sigma)
            control_input = np.expand_dims(rng.multivariate_normal((K @ control_state).flatten(), U),axis=1)
        # control_input = np.expand_dims(rng.multivariate_normal((K_opt @ control_state).flatten(), U_opt),axis=1)

        # if np.any(np.abs(control_input) >= 0.5):
        #     print('extreme control input')

        # convert control input to TCL modes
        proposed_modes = controller.input_to_modes(PRE_GAIN @ control_state + control_input, temps)

        # convert proposed modes to actual modes
        for j in range(NUM_GROUPS):
            for i in range(NUM_TCLS[j]):
                if temps[j][i] < TEMP_LOW[j]:
                    modes[j][i] = 0
                elif temps[j][i] > TEMP_HIGH[j]: 
                    modes[j][i] = 1
                else:
                    modes[j][i] = proposed_modes[j][i]

        # record mode and temp
        for i in range(NUM_GROUPS): temp_rec[i][t,:] = temps[i]
        for i in range(NUM_GROUPS): mode_rec[i][t,:] = modes[i]
        state_rec[[t],:] = control_state.T
        input_rec[[t],:] = control_input.T
        for i in range(NUM_GROUPS): actual_input_rec[t, i] = np.mean(modes[i]) - BASE_MODE[i]
        actual_input_rec[[t],:] = actual_input_rec[[t],:] - (PRE_GAIN @ control_state).T
        combined_state = np.concatenate((state_rec[[t],:], actual_input_rec[[t],:]),axis=1)
        for i in range(NUM_CONSTS): constraint_rec[t,trial,i] = combined_state @ ALPHA[i]
        cost_rec[t,trial] = combined_state @ Q_comb @ combined_state.T

        # evolve TCLs
        noise_per_region = np.zeros((NUM_GROUPS,1))
        for i in range(NUM_GROUPS):
            single_noise = rng.normal(0, np.sqrt(NOISE_VAR[i]))
            noise_per_region[i] = single_noise
            noise = np.tile(single_noise, NUM_TCLS[i])
            temps[i] = RATE[i]*temps[i] + (1 - RATE[i])*AMBIENT[i] - INPUT_GAIN[i]*modes[i] + noise

        # measure fict state
        # fict_noise = sp.linalg.sqrtm(W) @ rng.normal(0,1,(NUM_REGIONS,1))
        fict_state = (A + B @ PRE_GAIN) @ control_state + B @ control_input - noise_per_region
        fict_rec[[t],:] = (fict_state - controller.temp_to_state(temps)).T
    
    print('end of trial: ', trial, ', duration: ',time.time() - trial_start_time)


# timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
# filename = f"sims/tcl_safe_adapt/{timestamp}_const"
# np.save(filename, constraint_rec)
# filename = f"sims/tcl_safe_adapt/{timestamp}_cost"
# np.save(filename, cost_rec)
#%%

# # plot logdet
det_rec = np.zeros(NUM_STEPS)
directions = np.zeros((NUM_STEPS, 2*NUM_GROUPS))

covariates = np.concatenate((state_rec, actual_input_rec),axis=1)
for t in range(NUM_STEPS): 
    gram = covariates[:t,:].T @ covariates[:t,:] + LAM*np.eye(2*NUM_GROUPS)
    det_rec[t] = np.linalg.det(gram)
    directions[t] = np.diag(gram)
fig, ax = plt.subplots()
ax.plot(np.log(det_rec))
ax.set_title('logdet')

fig, ax = plt.subplots()
ax.plot(directions)
ax.set_title('Gram directions')

# plotting
temp_mean = np.zeros((NUM_STEPS,NUM_GROUPS))
temp_std = np.zeros((NUM_STEPS,NUM_GROUPS))
for i in range(NUM_GROUPS): temp_mean[:,i] = np.mean(temp_rec[i],axis=1)
for i in range(NUM_GROUPS): temp_std[:,i] = np.std(temp_rec[i],axis=1)

fig, ax = plt.subplots(2,2,figsize=(8,6))
colors = ['r','b','g']
for i in range(NUM_GROUPS):
    ax[0,0].plot(temp_mean[:,i], colors[i])
    ax[0,0].fill_between(np.arange(NUM_STEPS), temp_mean[:,i]-temp_std[:,i], temp_mean[:,i]+temp_std[:,i], color=colors[i], alpha=0.5)
ax[0,0].set_title('temps')

for i in range(NUM_GROUPS): ax[0,1].plot(state_rec[:,i], colors[i])
ax[0,1].set_title('states')

for i in range(NUM_GROUPS): ax[1,0].plot(input_rec[:,i], colors[i])
ax[1,0].set_title('(desired) inputs')

for i in range(NUM_GROUPS): ax[1,1].plot(fict_rec[:,i], colors[i])
ax[1,1].set_title('error in state prediction')

# save with timestamp
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename = f"sims/tcl_safe_adapt/{timestamp}.png"
# plt.savefig(filename)

#%%

# fig, ax = plt.subplots(figsize=(8,6),dpi=300)
# cost_cumul = (np.cumsum(cost_rec,axis=0).T/np.arange(NUM_STEPS)).T
# cost_mean = np.mean(cost_rec, axis=1)
# cost_std = np.std(cost_rec, axis=1)
# ax.plot(cost_mean)
# ax.fill_between(np.arange(NUM_STEPS),cost_mean - cost_std, cost_mean + cost_std,alpha=0.2)
# ax.axhline(np.trace(Qb @ Sigma_optimal),color='red',linestyle=':',label='optimal_cost')
# ax.set_ylim([0.25,1.2])
# ax.set_xlim([0,15000])
fig, ax = plt.subplots()
block_size = 50
quants = [np.mean(cost_rec[(b-1)*block_size:b*block_size,:]) for b in range(1,int(NUM_STEPS/block_size))]
ax.plot(np.arange(block_size,NUM_STEPS,block_size), quants)
ax.axhline(np.trace(Qb @ Sigma_optimal),linestyle=':',color='r',label='optimal cost')
ax.axhline(np.trace(Qb @ Sigma),linestyle=':',color='r',label='naive cost')

#%%
fig, ax = plt.subplots(figsize=(8,6),dpi=300)
ax.plot(np.percentile(constraint_rec,100*(1-DELTA),axis=1))
ax.axhline(BETA,linestyle=':',color='r',label='constraint thresh')
ax.set_xlabel('time step')
ax.set_ylabel('emp quant')
ax.legend()
# filename = f"sims/tcl_safe_adapt/quant_{timestamp}.png"
# plt.savefig(filename)

fig, ax = plt.subplots(figsize=(8,6),dpi=300)
ax.plot(constraint_rec[:,:,1],'k.', alpha=0.1, markeredgecolor='none',markersize=4)
ax.axhline(BETA,linestyle=':',color='r',label='constraint thresh')
ax.set_xlabel('time step')
ax.set_ylabel('emp quant')
ax.legend()

#%%
fig, ax = plt.subplots()
block_size = 50
for j in range(len(ALPHA)):
    quants = [np.percentile(constraint_rec[(b-1)*block_size:b*block_size,:,j],100*(1-DELTA)) for b in range(1,int(NUM_STEPS/block_size))]
    ax.plot(np.arange(block_size,NUM_STEPS,block_size), quants)
ax.axhline(BETA,linestyle=':',color='r',label='constraint thresh')


plt.show()

# %%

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
dic['V_MIN'] = V_MIN
dic['V_MAX'] = V_MAX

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
dic['Dr'] = Dr
dic['inj_to_voltage'] = inj_to_voltage
dic['v_upper'] = v_upper
dic['v_upper_group'] = v_upper_group
dic['v_upper_const'] = v_upper_const
dic['v_upper_reduced'] = v_upper_reduced
dic['selected_nodes'] = selected_nodes

# LQR cost and constraints
dic['Q'] = Q
dic['R'] = R
dic['Q_comb'] = Q_comb
dic['ALPHA_MAT'] = ALPHA_MAT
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
dic['K_opt'] = K_opt
dic['U_opt'] = U_opt
dic['Sigma_optimal'] = Sigma_optimal

with open('sim_variables.pk', 'wb') as f:
    pk.dump(dic, f)
# %%
