import numpy as np
import cvxpy as cp
import scipy as sp


def delete_dominated(arr, sign):
    dominated = np.zeros(arr.shape[0], dtype=bool)
    for i in range(arr.shape[0]):
        dominates_i = np.all(sign*arr >= sign*arr[i], axis=1)
        dominates_i[i] = False
        dominated[i] = np.any(dominates_i)
    return arr[~dominated], np.where(~dominated)

def compute_power_consts(F_mat, bus_powers, full_sched, base_mode, P_max, node_to_group, num_nodes, controlled_ratio, num_steps, num_groups):
    downstream_powers = F_mat.T * bus_powers[1:]
    downstream_power_matrix = np.concatenate([np.sum(downstream_powers[:,[node_to_group[i] == j for i in range(num_nodes)]],axis=1,keepdims=True) for j in range(num_groups)],axis=1)
    power_limits = P_max*np.ones((downstream_powers.shape[0],1))
    power_constraints = [controlled_ratio*downstream_power_matrix/(power_limits - controlled_ratio*downstream_power_matrix @ np.array([base_mode]).T - (1-controlled_ratio)*downstream_power_matrix @ np.ones((3,1))*full_sched[t]) for t in range(num_steps)]
    power_constraints = [power_constraints[t][[0],:] for t in range(num_steps)] # for now, just root line power limits
    return power_constraints

def interpolate_15min_data(
    data,
    time_inc,
    num_time_steps=None,
    original_inc=15 * 60,
):
    """
    Interpolate data sampled every 15 minutes to a new time increment.

    Parameters
    ----------
    data : np.ndarray
        Array with time along axis 0. Shape can be (T,) or (T, d).
    time_inc : float
        Desired time increment in seconds.
    num_time_steps : int or None
        Number of time steps to keep after interpolation.
        If None, uses the full interpolated range.
    original_inc : float
        Original sampling increment in seconds. Default is 15 minutes.

    Returns
    -------
    new_times : np.ndarray
        New time grid in seconds.
    new_data : np.ndarray
        Interpolated and truncated data.
    """

    data = np.asarray(data)

    if time_inc <= 0:
        raise ValueError("time_inc must be positive.")

    if num_time_steps is not None and num_time_steps <= 0:
        raise ValueError("num_time_steps must be positive.")

    num_original_steps = data.shape[0]

    old_times = np.arange(num_original_steps) * original_inc
    final_time = old_times[-1]

    if num_time_steps is None:
        new_times = np.arange(0, final_time + 1e-12, time_inc)
    else:
        new_times = np.arange(num_time_steps) * time_inc

        if new_times[-1] > final_time:
            raise ValueError(
                "Requested num_time_steps extends beyond the available data. "
                "Either reduce num_time_steps or provide more original data."
            )

    if data.ndim == 1:
        new_data = np.interp(new_times, old_times, data)
    else:
        flat_data = data.reshape(num_original_steps, -1)

        flat_interp = np.empty((len(new_times), flat_data.shape[1]))

        for j in range(flat_data.shape[1]):
            flat_interp[:, j] = np.interp(new_times, old_times, flat_data[:, j])

        new_data = flat_interp.reshape((len(new_times), *data.shape[1:]))

    return new_times, new_data

class safe_adapt:
    def __init__(self, NUM_TCLS, NUM_GROUPS, BASE_TEMP, BASE_MODE, ETA, W, ALPHA_MAT_CONTROL, XI, Qb, MU, RESET_COND, EXPLORE_DURATION, LAM, Theta, ZETA, XI_BUFFER_SCALE, PRE_GAIN, ALPHA_MAT_ACTUAL):
        self.NUM_TCLS = NUM_TCLS
        self.NUM_GROUPS = NUM_GROUPS
        self.BASE_TEMP = BASE_TEMP
        self.BASE_MODE = BASE_MODE
        self.ETA = ETA
        self.W = W
        self.ALPHA_MAT_CONTROL = ALPHA_MAT_CONTROL
        self.XI = XI
        self.Qb = Qb
        self.MU = MU
        self.RESET_COND = RESET_COND
        self.EXPLORE_DURATION = EXPLORE_DURATION
        self.LAM = LAM
        self.Theta = Theta
        self.ZETA = ZETA
        self.XI_BUFFER_SCALE = XI_BUFFER_SCALE
        self.PRE_GAIN = PRE_GAIN
        self.ALPHA_MAT_ACTUAL = ALPHA_MAT_ACTUAL

    def temp_to_state(self, temps):
        # converts temperatures to state
        return np.expand_dims(np.array([np.sum(self.BASE_TEMP[i] - temps[i])/self.NUM_TCLS[i] for i in range(self.NUM_GROUPS)]),1)

    def cont_to_bin_mode(self, continuous_mode, temps):
        mode = [np.zeros(self.NUM_TCLS[i]) for i in range(self.NUM_GROUPS)]

        for i in range(self.NUM_GROUPS):
            frac = float(np.squeeze(continuous_mode[i]))
            frac = np.clip(frac, 0.0, 1.0)

            portion = int(np.round(frac * self.NUM_TCLS[i]))

            if portion <= 0:
                continue
            elif portion >= self.NUM_TCLS[i]:
                mode[i][:] = 1.0
            else:
                sort_inds = np.argsort(temps[i])
                on_inds = sort_inds[-portion:]
                mode[i][on_inds] = 1.0

        return mode

    def input_to_modes(self, input, temps):
        cont_mode = np.clip(input + np.expand_dims(np.array(self.BASE_MODE),1),0,1)
        return self.cont_to_bin_mode(cont_mode,temps)

    def extract_policy(self, Sigma):
        K = Sigma[self.NUM_GROUPS:,:self.NUM_GROUPS] @ np.linalg.inv(Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS])
        U = Sigma[self.NUM_GROUPS:,self.NUM_GROUPS:] - K @ Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS] @ K.T
        return K,U

    def est_system(self, covariates, outputs, init_est, lam):
        V = covariates.T @ covariates + lam*np.eye(2*self.NUM_GROUPS)
        Z = outputs.T @ covariates  + lam*init_est
        V_inv = np.linalg.inv(V)
        Theta_hat = Z @ V_inv
        return Theta_hat, V_inv

    def approx_SDP(self, Theta_hat, V_inv, complete_xi, t):
        # exact constrained SDP controller
        Sigma = cp.Variable((2*self.NUM_GROUPS,2*self.NUM_GROUPS), symmetric=True)
        constraints = [Sigma >> 0, 
                    Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS] >> Theta_hat @ Sigma @ Theta_hat.T + self.W - self.ETA * cp.trace(Sigma @ V_inv)*np.eye(self.NUM_GROUPS)]
        constraints += [cp.trace(alpha_mat @ Sigma) <= complete_xi for alpha_mat in self.ALPHA_MAT_CONTROL[t]]
        prob = cp.Problem(cp.Minimize(cp.trace(self.Qb @ Sigma)), constraints)
        prob.solve()
        return Sigma.value

    def safe_scaling(self, Sigma_opt, Theta_hat, V_inv, complete_xi, t):
        # compute safe scaling of optimistic Sigma to ensure constraint satisfaction

        # estimate covariance of safe policy
        Sigma_safe = np.zeros((2*self.NUM_GROUPS, 2*self.NUM_GROUPS))
        Sigma_safe[:self.NUM_GROUPS,:self.NUM_GROUPS] = sp.linalg.solve_discrete_lyapunov(Theta_hat[:self.NUM_GROUPS,:self.NUM_GROUPS], self.W)

        # compute scaling appropriately
        phi = 1
        for alpha_mat in self.ALPHA_MAT_CONTROL[t]:
            opt_val = np.trace(alpha_mat @ Sigma_opt) + self.MU*np.trace(V_inv @ Sigma_opt)
            if opt_val <= complete_xi:
                phi = min(phi, 1)
            else:
                safe_val = np.trace(alpha_mat @ Sigma_safe) + self.MU*np.trace(V_inv @ Sigma_safe)
                phi = min(phi, np.clip((complete_xi - safe_val)/(opt_val - safe_val),0,1))
                if safe_val > complete_xi: 
                    print('not enough exploration', safe_val, complete_xi, self.MU*np.trace(V_inv @ Sigma_safe))
                    phi = 0

        # return rectified Sigma
        # print('phi',phi)
        return phi*Sigma_opt + (1 - phi)*Sigma_safe

    def optimistic_phase_upd(self, past_inputs, past_states, last_logdet, last_Sigma, last_Sigma_bar, init_est, t, skip_step):
        complete_xi = self.XI - self.XI_BUFFER_SCALE*np.sqrt(1/t)
        covariates = np.concatenate((past_states[:-1,:], past_inputs[:-1,:]),axis=1)
        outputs = past_states[1:,:]
        V = covariates.T @ covariates + self.LAM*np.eye(2*self.NUM_GROUPS)
        current_logdet = np.log(np.linalg.det(V))
        if current_logdet >= self.RESET_COND*last_logdet or t == self.EXPLORE_DURATION or t % skip_step == 0:
            # print('new phase at',t)
            Theta_hat, V_inv = self.est_system(covariates, outputs, init_est, self.LAM)
            Sigma_opt = self.approx_SDP(Theta_hat, V_inv, complete_xi, t)
            Sigma_bar = self.safe_scaling(Sigma_opt, Theta_hat, V_inv, complete_xi, t)
            last_logdet = current_logdet
        else:
            Sigma_bar = last_Sigma_bar
        
        Sigma = last_Sigma + (Sigma_bar - last_Sigma)*self.ZETA
        return Sigma, Sigma_bar, last_logdet

    def exact_constrained_SDP(self, t):
        # exact constrained SDP controller
        Theta_w_gain = self.Theta.copy()
        Theta_w_gain[:,:self.NUM_GROUPS] += Theta_w_gain[:,self.NUM_GROUPS:] @ self.PRE_GAIN
        Sigma = cp.Variable((2*self.NUM_GROUPS,2*self.NUM_GROUPS), symmetric=True)
        constraints = [Sigma >> 0, 
                    Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS] == Theta_w_gain @ Sigma @ Theta_w_gain.T + self.W]
        constraints += [cp.trace(alpha_mat @ Sigma) <= self.XI for alpha_mat in self.ALPHA_MAT_ACTUAL[t]]
        prob = cp.Problem(cp.Minimize(cp.trace(self.Qb @ Sigma)), constraints)
        prob.solve()
        return self.extract_policy(Sigma.value) + (Sigma.value,)
