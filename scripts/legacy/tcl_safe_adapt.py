#%% imports
import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy as sp
from datetime import datetime
import seaborn as sb
import time

#%% sim setup
# simulation parameters
NUM_REGIONS = 3
NUM_TCLS = 3*[1000] # for each region
NUM_STEPS = 10000
SEED = 2
NUM_TRIALS = 10

# true thermal parameters
TIME_INC = 600   # time increment (sec)
THERM_RES = 2   # thermal resistance (degC/kW)
THERM_CAP = 2   # thermal capacitance (kWh/degC)
THERM_ETA = 2.5       # COP (dimensionless)
P_EL = 5.6      # electric power (kW)

# thermal parameters
RATE = 3*[np.exp(-(TIME_INC/(THERM_RES*THERM_CAP)/3600))]
AMBIENT = 3*[30]
INPUT_GAIN = [(1-RATE[i])*THERM_RES*THERM_ETA*P_EL for i in range(NUM_REGIONS)]
NOISE_VAR = 3*[1e-1]
INIT_TEMP = [20.0, 20.0, 20]
TEMP_LOW = 3*[19]
TEMP_HIGH = 3*[21]

# LTI formulation
BASE_TEMP = 3*[20]
BASE_MODE = [((RATE[i]-1)*BASE_TEMP[i] + (1 - RATE[i])*AMBIENT[i])/INPUT_GAIN[i] for i in range(NUM_REGIONS)]

# LQR cost and constraint
Q = np.eye(NUM_REGIONS)
R = np.eye(NUM_REGIONS)
Q_comb = np.block([[Q,np.zeros((Q.shape[0],R.shape[0]))],[np.zeros((R.shape[0],Q.shape[0])), R]])
ALPHA = [np.array([[0,0,0,1,1,1]]).T/0.3] # power limits
ALPHA += [np.array([[1,0,0,0,0,0]]).T, np.array([[0,1,0,0,0,0]]).T, np.array([[0,0,1,0,0,0]]).T] # temperature upper limits
ALPHA += [np.array([[-1,0,0,0,0,0]]).T, np.array([[0,-1,0,0,0,0]]).T, np.array([[0,0,-1,0,0,0]]).T] # temperature lower limits
ALPHA_MAT = [alpha @ alpha.T for alpha in ALPHA] # outer product of alphas
NUM_CONSTS = len(ALPHA)
BETA = 1.0 # constraint limit
DELTA = 0.1 # constraint prob threshold
QUANT = sp.stats.norm.ppf(1-DELTA) # Gaussian quantile

# adaptive alg parameters
LAM = 100
ETA = 20.0
EXPLORE_DURATION = int(500)
EXPLORE_SCALE = 0.1
RESET_COND = 1.1
MU = 10.0
XI = BETA**2/QUANT**2

# helpers
def temp_to_state(temps):
    # converts temperatures to state
    return np.expand_dims(np.array([np.sum(BASE_TEMP[i] - temps[i])/NUM_TCLS[i] for i in range(NUM_REGIONS)]),1)

def cont_to_bin_mode(continuous_mode, temps):
    mode = [np.zeros(NUM_TCLS[i]) for i in range(NUM_REGIONS)]

    for i in range(NUM_REGIONS):
        frac = float(np.squeeze(continuous_mode[i]))
        frac = np.clip(frac, 0.0, 1.0)

        portion = int(np.round(frac * NUM_TCLS[i]))

        if portion <= 0:
            continue
        elif portion >= NUM_TCLS[i]:
            mode[i][:] = 1.0
        else:
            sort_inds = np.argsort(temps[i])
            on_inds = sort_inds[-portion:]
            mode[i][on_inds] = 1.0

    return mode

def input_to_modes(input, temps):
    cont_mode = np.clip(input + np.expand_dims(np.array(BASE_MODE),1),0,1)
    return cont_to_bin_mode(cont_mode,temps)

def extract_policy(Sigma):
    K = Sigma[NUM_REGIONS:,:NUM_REGIONS] @ np.linalg.inv(Sigma[:NUM_REGIONS,:NUM_REGIONS])
    U = Sigma[NUM_REGIONS:,NUM_REGIONS:] - K @ Sigma[:NUM_REGIONS,:NUM_REGIONS] @ K.T
    return K,U

def est_system(covariates, outputs, init_est, lam):
    V = covariates.T @ covariates + lam*np.eye(2*NUM_REGIONS)
    Z = outputs.T @ covariates  + lam*init_est
    V_inv = np.linalg.inv(V)
    Theta_hat = Z @ V_inv
    return Theta_hat, V_inv

def approx_SDP(Theta_hat, V_inv):
    # exact constrained SDP controller
    Sigma = cp.Variable((2*NUM_REGIONS,2*NUM_REGIONS), symmetric=True)
    constraints = [Sigma >> 0, 
                Sigma[:NUM_REGIONS,:NUM_REGIONS] >> Theta_hat @ Sigma @ Theta_hat.T + W - ETA * cp.trace(Sigma @ V_inv)*np.eye(NUM_REGIONS)]
    constraints += [cp.trace(alpha_mat @ Sigma) <= XI for alpha_mat in ALPHA_MAT]
    prob = cp.Problem(cp.Minimize(cp.trace(Qb @ Sigma)), constraints)
    prob.solve()
    return Sigma.value

def safe_scaling(Sigma_opt, Theta_hat, V_inv):
    # compute safe scaling of optimistic Sigma to ensure constraint satisfaction

    # estimate covariance of safe policy
    Sigma_safe = np.zeros((2*NUM_REGIONS, 2*NUM_REGIONS))
    Sigma_safe[:NUM_REGIONS,:NUM_REGIONS] = sp.linalg.solve_discrete_lyapunov(Theta_hat[:NUM_REGIONS,:NUM_REGIONS], W)

    # compute scaling appropriately
    phi = 1
    for alpha_mat in ALPHA_MAT:
        opt_val = np.trace(alpha_mat @ Sigma_opt) + MU*np.trace(V_inv @ Sigma_opt)
        if opt_val <= XI:
            phi = min(phi, 1)
        else:
            safe_val = np.trace(alpha_mat @ Sigma_safe) + MU*np.trace(V_inv @ Sigma_safe)
            phi = min(phi, np.clip((XI - safe_val)/(opt_val - safe_val),0,1))
            if safe_val > XI: 
                print('not enough exploration', safe_val, XI, MU*np.trace(V_inv @ Sigma_safe))

    # return rectified Sigma
    print('phi',phi)
    return phi*Sigma_opt + (1 - phi)*Sigma_safe

def optimistic_phase_upd(past_inputs, past_states, last_logdet, last_Sigma, init_est, t):
    covariates = np.concatenate((past_states[:-1,:], past_inputs[:-1,:]),axis=1)
    outputs = past_states[1:,:]
    V = covariates.T @ covariates + LAM*np.eye(2*NUM_REGIONS)
    current_logdet = np.log(np.linalg.det(V))
    if current_logdet >= RESET_COND*last_logdet or t == EXPLORE_DURATION:
        print('new phase at',t)
        Theta_hat, V_inv = est_system(covariates, outputs, init_est, LAM)
        # print('thetas',np.linalg.norm(Theta - Theta_hat)/np.linalg.norm(Theta),'\n',Theta,'\n',np.round(Theta_hat,3))
        Sigma_opt = approx_SDP(Theta_hat, V_inv)
        Sigma = safe_scaling(Sigma_opt, Theta_hat, V_inv)
        # print('Ks',np.linalg.norm(K_opt - np.round(extract_policy(Sigma)[0],3))/np.linalg.norm(K_opt),'\n',K_opt,'\n',np.round(extract_policy(Sigma)[0],3))
        return Sigma, current_logdet
    else:
        return last_Sigma, last_logdet

def exact_constrained_SDP():
    # exact constrained SDP controller
    Sigma = cp.Variable((2*NUM_REGIONS,2*NUM_REGIONS), symmetric=True)
    constraints = [Sigma >> 0, 
                Sigma[:NUM_REGIONS,:NUM_REGIONS] == Theta @ Sigma @ Theta.T + W]
    constraints += [cp.trace(alpha_mat @ Sigma) <= XI for alpha_mat in ALPHA_MAT]
    prob = cp.Problem(cp.Minimize(cp.trace(Qb @ Sigma)), constraints)
    prob.solve()
    return extract_policy(Sigma.value) + (Sigma.value,)

#%% simulation loop

# record constraint and cost value
constraint_rec = np.zeros((NUM_STEPS,NUM_TRIALS, NUM_CONSTS))
cost_rec = np.zeros((NUM_STEPS,NUM_TRIALS))

# true system matrices
A = np.diag(RATE)
B = np.diag(INPUT_GAIN)
Theta = np.concatenate((A,B),axis=1)
W = np.diag(NOISE_VAR)
Qb = np.block([[Q,np.zeros((NUM_REGIONS,NUM_REGIONS))],[np.zeros((NUM_REGIONS,NUM_REGIONS)),R]])
rng = np.random.default_rng(SEED)
init_temps = [INIT_TEMP[i]*np.ones(NUM_TCLS[i]) for i in range(NUM_REGIONS)]

# exact SDP controller
K_opt, U_opt, Sigma_optimal = exact_constrained_SDP()

# simulation loop
for trial in range(NUM_TRIALS):
    # recording
    temp_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_REGIONS)]
    mode_rec = [np.zeros((NUM_STEPS,NUM_TCLS[i])) for i in range(NUM_REGIONS)]
    state_rec = np.zeros((NUM_STEPS, NUM_REGIONS))
    input_rec = np.zeros((NUM_STEPS, NUM_REGIONS))
    fict_rec = np.zeros((NUM_STEPS, NUM_REGIONS))
    actual_input_rec = np.zeros((NUM_STEPS, NUM_REGIONS))

    print('starting trial ',trial)
    trial_start_time = time.time()
    temps = init_temps
    modes = [np.zeros(NUM_TCLS[i]) for i in range(NUM_REGIONS)]
    last_logdet = 1
    Sigma = None
    for t in range(NUM_STEPS):
        # convert TCL temp to control state
        control_state = temp_to_state(temps)
        
        # control algorithm
        if t == EXPLORE_DURATION:
            Theta_0 = est_system(np.concatenate((state_rec[:t-2,:], actual_input_rec[:t-2,:]),axis=1),state_rec[1:t-1,:], np.zeros((NUM_REGIONS,2*NUM_REGIONS)), 0)[0]

        if t <= EXPLORE_DURATION:
            control_input = EXPLORE_SCALE*rng.uniform(-1,1,(NUM_REGIONS,1))
        else:
            Sigma, last_logdet = optimistic_phase_upd(actual_input_rec[EXPLORE_DURATION-3:t-1,:], state_rec[EXPLORE_DURATION-3:t-1,:], last_logdet, Sigma, Theta_0, t)
            K, U = extract_policy(Sigma)
            control_input = np.expand_dims(rng.multivariate_normal((K @ control_state).flatten(), U),axis=1)
        # control_input = np.expand_dims(rng.multivariate_normal((K_opt @ control_state).flatten(), U_opt),axis=1)

        # if np.any(np.abs(control_input) >= 0.5):
        #     print('extreme control input')

        # convert control input to TCL modes
        proposed_modes = input_to_modes(control_input, temps)

        # convert proposed modes to actual modes
        for j in range(NUM_REGIONS):
            for i in range(NUM_TCLS[j]):
                if temps[j][i] < TEMP_LOW[j]:
                    modes[j][i] = 0
                elif temps[j][i] > TEMP_HIGH[j]: 
                    modes[j][i] = 1
                else:
                    modes[j][i] = proposed_modes[j][i]

        # record mode and temp
        for i in range(NUM_REGIONS): temp_rec[i][t,:] = temps[i]
        for i in range(NUM_REGIONS): mode_rec[i][t,:] = modes[i]
        state_rec[[t],:] = control_state.T
        input_rec[[t],:] = control_input.T
        for i in range(NUM_REGIONS): actual_input_rec[t, i] = np.mean(modes[i]) - BASE_MODE[i]
        combined_state = np.concatenate((state_rec[[t],:], actual_input_rec[[t],:]),axis=1)
        for i in range(NUM_CONSTS): constraint_rec[t,trial,i] = combined_state @ ALPHA[i]
        cost_rec[t,trial] = combined_state @ Q_comb @ combined_state.T

        # evolve TCLs
        noise_per_region = np.zeros((NUM_REGIONS,1))
        for i in range(NUM_REGIONS):
            single_noise = rng.normal(0, NOISE_VAR[i])
            noise_per_region[i] = single_noise
            noise = np.tile(single_noise, NUM_TCLS[i])
            temps[i] = RATE[i]*temps[i] + (1 - RATE[i])*AMBIENT[i] - INPUT_GAIN[i]*modes[i] + noise


        # measure fict state
        # fict_noise = sp.linalg.sqrtm(W) @ rng.normal(0,1,(NUM_REGIONS,1))
        fict_state = A @ control_state + B @ control_input - noise_per_region
        fict_rec[[t],:] = (fict_state - temp_to_state(temps)).T
    
    print('end of trial: ', trial, ', duration: ',time.time() - trial_start_time)


# z = np.concatenate((state_rec[100:,:],input_rec[100:,:]),axis=1)
# cov = (z.T @ z)/900
# print(np.round(cov,3))
# print(np.round(Sigma.value,3))
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename = f"sims/tcl_safe_adapt/{timestamp}"
# np.save(filename, constraint_rec)
#%%

# # plot logdet
det_rec = np.zeros(NUM_STEPS)
covariates = np.concatenate((state_rec, actual_input_rec),axis=1)
for t in range(EXPLORE_DURATION,NUM_STEPS): det_rec[t] = np.linalg.det(covariates[EXPLORE_DURATION-3:t,:].T @ covariates[EXPLORE_DURATION-3:t,:] + LAM*np.eye(2*NUM_REGIONS))
fig, ax = plt.subplots()
ax.plot(np.log(det_rec))
ax.set_title('logdet')

# plotting
temp_mean = np.zeros((NUM_STEPS,NUM_REGIONS))
temp_std = np.zeros((NUM_STEPS,NUM_REGIONS))
for i in range(NUM_REGIONS): temp_mean[:,i] = np.mean(temp_rec[i],axis=1)
for i in range(NUM_REGIONS): temp_std[:,i] = np.std(temp_rec[i],axis=1)

fig, ax = plt.subplots(2,2,figsize=(8,6))
colors = ['r','b','g']
for i in range(NUM_REGIONS):
    ax[0,0].plot(temp_mean[:,i], colors[i])
    ax[0,0].fill_between(np.arange(NUM_STEPS), temp_mean[:,i]-temp_std[:,i], temp_mean[:,i]+temp_std[:,i], color=colors[i], alpha=0.5)
ax[0,0].set_title('temps')

for i in range(NUM_REGIONS): ax[0,1].plot(state_rec[:,i], colors[i])
ax[0,1].set_title('states')

for i in range(NUM_REGIONS): ax[1,0].plot(input_rec[:,i], colors[i])
ax[1,0].set_title('(desired) inputs')

for i in range(NUM_REGIONS): ax[1,1].plot(fict_rec[:,i], colors[i])
ax[1,1].set_title('error in state prediction')

# save with timestamp
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
filename = f"sims/tcl_safe_adapt/{timestamp}.png"
# plt.savefig(filename)

#%%
fig, ax = plt.subplots(figsize=(8,6),dpi=300)
cost_cumul = (np.cumsum(cost_rec,axis=0).T/np.arange(NUM_STEPS)).T
cost_mean = np.mean(cost_cumul, axis=1)
cost_std = np.std(cost_cumul, axis=1)
ax.plot(cost_mean)
ax.fill_between(np.arange(NUM_STEPS),cost_mean - cost_std, cost_mean + cost_std,alpha=0.2)

# constraint_quant = np.percentile(constraint_rec,100*(1-DELTA),axis=1)
# fig, ax = plt.subplots(figsize=(8,6),dpi=300)
# downsampling = 500
# num_lines = int(NUM_STEPS/downsampling)
# colors = plt.cm.viridis(np.linspace(0, 1, num_lines))
# for i in range(num_lines):
#     t = i*downsampling
#     sb.kdeplot(x=constraint_rec[t,:],ax=ax,label='t='+str(t),color=colors[i],linewidth=1)
#     ax.axvline(constraint_quant[t],linestyle='-',color=colors[i],linewidth=1)
# ax.axvline(BETA,linestyle=':',color='r',label='constraint thresh')
# ax.legend()
# filename = f"sims/tcl_safe_adapt/const_dist{timestamp}.png"
# plt.savefig(filename)

fig, ax = plt.subplots(figsize=(8,6),dpi=300)
ax.plot(np.percentile(constraint_rec,100*(1-DELTA),axis=1), label='quantile')
ax.axhline(BETA,linestyle=':',color='r',label='constraint thresh')
ax.set_xlabel('time step')
ax.set_ylabel('emp quant')
ax.legend()
# filename = f"sims/tcl_safe_adapt/quant_{timestamp}.png"
# plt.savefig(filename)



plt.show()

# %%
