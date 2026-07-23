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
    power_constraints = [controlled_ratio*downstream_power_matrix/(power_limits - controlled_ratio*downstream_power_matrix @ np.array([[base_mode[i][t] for i in range(num_groups)]]).T - (1-controlled_ratio)*downstream_power_matrix @ np.ones((3,1))*full_sched[t]) for t in range(num_steps)]
    power_constraints = [power_constraints[t][[0],:] for t in range(num_steps)] # for now, just root line power limits
    return power_constraints


def wang_thermal_poly_coeffs(normalize_rhs=True):
    """Return Wang et al. 12-sided thermal-limit coefficients."""
    coeffs = np.array([
        [ 1.0,     0.2679, -1.0  ],
        [ 1.0,     1.0,    -1.366],
        [ 0.2679,  1.0,    -1.0  ],
        [-0.2679,  1.0,    -1.0  ],
        [-1.0,     1.0,    -1.366],
        [-1.0,     0.2679, -1.0  ],
        [-1.0,    -0.2679, -1.0  ],
        [-1.0,    -1.0,    -1.366],
        [-0.2679, -1.0,    -1.0  ],
        [ 0.2679, -1.0,    -1.0  ],
        [ 1.0,    -1.0,    -1.366],
        [ 1.0,    -0.2679, -1.0  ],
    ], dtype=float)
    alpha, beta, delta = coeffs[:, 0], coeffs[:, 1], coeffs[:, 2]
    if not normalize_rhs:
        return alpha, beta, delta
    return alpha / (-delta), beta / (-delta)


def _as_node_vector(value, n, name):
    """Convert scalar or length-n object to a length-n vector."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    arr = arr.reshape(-1)
    if arr.size != n:
        raise ValueError(f"{name} must be scalar or have length {n}; got length {arr.size}.")
    return arr


def _group_downstream_matrix(F_mat, node_weights, node_to_group, num_nodes, num_groups):
    """Return line-by-group downstream sums."""
    node_weights = np.asarray(node_weights, dtype=float).reshape(num_nodes)
    downstream_by_node = F_mat.T * node_weights
    cols = []
    for k in range(num_groups):
        mask = np.array([node_to_group[i] == k for i in range(num_nodes)], dtype=bool)
        cols.append(np.sum(downstream_by_node[:, mask], axis=1, keepdims=True))
    return np.concatenate(cols, axis=1)


def build_alpha_list_from_power_rows(power_rows, num_groups):
    """Convert power-constraint input rows to column-vector constraints."""
    power_rows = np.asarray(power_rows, dtype=float)
    if power_rows.ndim == 1:
        power_rows = power_rows.reshape(1, -1)
    if power_rows.shape[1] != num_groups:
        raise ValueError(
            f"power_rows must have {num_groups} columns; got shape {power_rows.shape}."
        )

    alpha_list = []

    for row in power_rows:
        alpha = np.concatenate([np.zeros(num_groups), row]).reshape(2 * num_groups, 1)
        alpha_list.append(alpha)

    for k in range(num_groups):
        alpha = np.zeros(2 * num_groups)
        alpha[k] = 1.0
        alpha_list.append(alpha.reshape(2 * num_groups, 1))

    for k in range(num_groups):
        alpha = np.zeros(2 * num_groups)
        alpha[k] = -1.0
        alpha_list.append(alpha.reshape(2 * num_groups, 1))

    return alpha_list


def build_alpha_list_from_input_rows(input_rows, num_groups):
    """Convert input-only constraint rows to column-vector constraints."""
    input_rows = np.asarray(input_rows, dtype=float)
    if input_rows.ndim == 1:
        input_rows = input_rows.reshape(1, -1)
    if input_rows.shape[1] != num_groups:
        raise ValueError(
            f"input_rows must have {num_groups} columns; got shape {input_rows.shape}."
        )

    alpha_list = []
    for row in input_rows:
        alpha = np.concatenate([np.zeros(num_groups), row]).reshape(2 * num_groups, 1)
        alpha_list.append(alpha)
    return alpha_list


def prune_psd_dominated_rank1_alphas(alphas, rtol=1e-9, atol=1e-12):
    """Remove rank-one SDP constraints dominated in the PSD order.

    For alpha vectors, alpha alpha.T dominates beta beta.T only when the
    vectors are collinear and alpha has at least beta's norm.
    """
    kept_alphas = []
    kept_dirs = []
    kept_norms = []

    for alpha in alphas:
        vec = np.asarray(alpha, dtype=float).reshape(-1)
        norm = np.linalg.norm(vec)
        if norm <= atol:
            continue

        direction = vec / norm
        pivot = np.argmax(np.abs(direction))
        if direction[pivot] < 0:
            direction = -direction

        matched = False
        for i, kept_dir in enumerate(kept_dirs):
            if np.linalg.norm(direction - kept_dir) <= atol + rtol:
                matched = True
                if norm > kept_norms[i] * (1.0 + rtol) + atol:
                    kept_alphas[i] = vec.reshape(-1, 1)
                    kept_norms[i] = norm
                    kept_dirs[i] = direction
                break

        if not matched:
            kept_alphas.append(vec.reshape(-1, 1))
            kept_norms.append(norm)
            kept_dirs.append(direction)

    return kept_alphas


def prune_near_duplicate_rank1_alphas(alphas, direction_tol=1e-3, norm_rel_tol=1e-3, atol=1e-12):
    """Remove nearly duplicate rank-one alpha constraints.

    This approximate pass groups alpha vectors with nearly equal directions
    up to sign. Within each group, the largest-norm vector is kept, so the
    retained covariance constraint is the tightest representative.
    """
    kept_alphas = []
    kept_dirs = []
    kept_norms = []

    for alpha in alphas:
        vec = np.asarray(alpha, dtype=float).reshape(-1)
        norm = np.linalg.norm(vec)
        if norm <= atol:
            continue

        direction = vec / norm
        pivot = np.argmax(np.abs(direction))
        if direction[pivot] < 0:
            direction = -direction

        matched = False
        for i, kept_dir in enumerate(kept_dirs):
            direction_dist = np.linalg.norm(direction - kept_dir)
            norm_scale = max(norm, kept_norms[i], atol)
            norm_close = abs(norm - kept_norms[i]) <= norm_rel_tol * norm_scale + atol
            if direction_dist <= direction_tol and (norm >= kept_norms[i] or norm_close):
                matched = True
                if norm > kept_norms[i]:
                    kept_alphas[i] = vec.reshape(-1, 1)
                    kept_norms[i] = norm
                    kept_dirs[i] = direction
                break
            if direction_dist <= direction_tol and norm < kept_norms[i]:
                matched = True
                break

        if not matched:
            kept_alphas.append(vec.reshape(-1, 1))
            kept_norms.append(norm)
            kept_dirs.append(direction)

    return kept_alphas


def compute_voltage_consts(
    R_volt,
    X_volt,
    bus_powers,
    full_sched,
    base_mode,
    v_min,
    v_max,
    v0,
    node_to_group,
    num_nodes,
    controlled_ratio,
    num_steps,
    num_groups,
    bus_reactive_powers=None,
    tcl_q_over_p=0.0,
    load_q_over_p=0.0,
    voltage_node_indices=None,
    margin_tol=1e-9,
    squared_voltage_model=False,
    preserve_legacy_margins=False,
):
    """Build normalized input rows for LinDistFlow voltage limits.

    Returns rows r such that r @ u_dev <= 1. Each constrained node contributes
    one upper-voltage and one lower-voltage row.

    If squared_voltage_model is true, the LinDistFlow quantity is interpreted as
    squared voltage: V^2 ~= v0^2 + 2*v0*(R P + X Q). With preserve_legacy_margins,
    the normalized rows are kept equivalent to the older voltage-magnitude
    approximation while still using the squared-voltage sensitivity.
    """
    R_volt = np.asarray(R_volt, dtype=float)
    X_volt = np.asarray(X_volt, dtype=float)
    if R_volt.shape != (num_nodes, num_nodes):
        raise ValueError(f"R_volt must have shape ({num_nodes}, {num_nodes}); got {R_volt.shape}.")
    if X_volt.shape != (num_nodes, num_nodes):
        raise ValueError(f"X_volt must have shape ({num_nodes}, {num_nodes}); got {X_volt.shape}.")

    p_nom = np.asarray(bus_powers, dtype=float).reshape(-1)[1:]
    if p_nom.size != num_nodes:
        raise ValueError(f"Expected {num_nodes} non-root active-power entries; got {p_nom.size}.")

    if bus_reactive_powers is None:
        load_q_over_p_vec = _as_node_vector(load_q_over_p, num_nodes, "load_q_over_p")
        q_nom = load_q_over_p_vec * p_nom
    else:
        q_nom = np.asarray(bus_reactive_powers, dtype=float).reshape(-1)[1:]
        if q_nom.size != num_nodes:
            raise ValueError(f"Expected {num_nodes} non-root reactive-power entries; got {q_nom.size}.")

    tcl_q_over_p_vec = _as_node_vector(tcl_q_over_p, num_nodes, "tcl_q_over_p")

    controlled_p_node = controlled_ratio * p_nom
    controlled_q_node = controlled_ratio * p_nom * tcl_q_over_p_vec
    nonpart_p_node = (1.0 - controlled_ratio) * p_nom
    nonpart_q_node = (1.0 - controlled_ratio) * q_nom

    alpha_volt = np.zeros((num_nodes, num_groups))
    for k in range(num_groups):
        mask = np.array([node_to_group[i] == k for i in range(num_nodes)], dtype=bool)
        alpha_volt[:, k] = (
            R_volt[:, mask] @ controlled_p_node[mask]
            + X_volt[:, mask] @ controlled_q_node[mask]
        )

    if voltage_node_indices is None:
        voltage_node_indices = np.arange(num_nodes)
    else:
        voltage_node_indices = np.asarray(voltage_node_indices, dtype=int)

    out = []
    for t in range(num_steps):
        m_base_t = np.array([base_mode[k][t] for k in range(num_groups)], dtype=float)
        base_np = (
            R_volt @ (nonpart_p_node * full_sched[t])
            + X_volt @ (nonpart_q_node * full_sched[t])
        )
        setpoint_offset = alpha_volt @ m_base_t

        rows = []
        for n in voltage_node_indices:
            raw_offset = base_np[n] + setpoint_offset[n]
            if squared_voltage_model:
                alpha_u = 2.0 * v0 * alpha_volt[n, :]
                if preserve_legacy_margins:
                    beta_upper = 2.0 * v0 * (v_max - v0 - raw_offset)
                    beta_lower = 2.0 * v0 * (v0 + raw_offset - v_min)
                else:
                    beta_upper = v_max**2 - v0**2 - 2.0 * v0 * raw_offset
                    beta_lower = v0**2 + 2.0 * v0 * raw_offset - v_min**2
            else:
                alpha_u = alpha_volt[n, :]
                beta_upper = v_max - v0 - raw_offset
                beta_lower = v0 + raw_offset - v_min

            if beta_upper <= margin_tol:
                raise ValueError(
                    f"Nonpositive upper-voltage margin at t={t}, node={n}: margin={beta_upper}."
                )
            if beta_lower <= margin_tol:
                raise ValueError(
                    f"Nonpositive lower-voltage margin at t={t}, node={n}: margin={beta_lower}."
                )

            rows.append(alpha_u / beta_upper)
            rows.append(-alpha_u / beta_lower)

        out.append(np.vstack(rows))

    return out


def compute_apparent_power_consts(
    F_mat,
    bus_powers,
    full_sched,
    base_mode,
    S_max,
    node_to_group,
    num_nodes,
    controlled_ratio,
    num_steps,
    num_groups,
    bus_reactive_powers=None,
    tcl_q_over_p=0.0,
    load_q_over_p=0.0,
    line_indices=None,
    margin_tol=1e-9,
):
    """Build normalized input rows for apparent-power magnitude limits."""
    p_nom = np.asarray(bus_powers, dtype=float).reshape(-1)[1:]
    if p_nom.size != num_nodes:
        raise ValueError(f"Expected {num_nodes} non-root active-power entries; got {p_nom.size}.")

    if bus_reactive_powers is None:
        load_q_over_p_vec = _as_node_vector(load_q_over_p, num_nodes, "load_q_over_p")
        q_nom = load_q_over_p_vec * p_nom
    else:
        q_nom = np.asarray(bus_reactive_powers, dtype=float).reshape(-1)[1:]
        if q_nom.size != num_nodes:
            raise ValueError(f"Expected {num_nodes} non-root reactive-power entries; got {q_nom.size}.")

    tcl_q_over_p_vec = _as_node_vector(tcl_q_over_p, num_nodes, "tcl_q_over_p")

    controlled_p_mat = controlled_ratio * _group_downstream_matrix(
        F_mat, p_nom, node_to_group, num_nodes, num_groups
    )
    controlled_q_mat = controlled_ratio * _group_downstream_matrix(
        F_mat, p_nom * tcl_q_over_p_vec, node_to_group, num_nodes, num_groups
    )

    nonpart_p_line_nom = (1.0 - controlled_ratio) * (F_mat.T @ p_nom)
    nonpart_q_line_nom = (1.0 - controlled_ratio) * (F_mat.T @ q_nom)

    num_lines = controlled_p_mat.shape[0]
    if line_indices is None:
        line_indices = np.arange(num_lines)
    else:
        line_indices = np.asarray(line_indices, dtype=int)

    S_max_vec = _as_node_vector(S_max, num_lines, "S_max")
    c_p, c_q = wang_thermal_poly_coeffs(normalize_rhs=True)

    out = []
    for t in range(num_steps):
        m_base_t = np.array([base_mode[k][t] for k in range(num_groups)], dtype=float)

        p_base = nonpart_p_line_nom * full_sched[t] + controlled_p_mat @ m_base_t
        q_base = nonpart_q_line_nom * full_sched[t] + controlled_q_mat @ m_base_t

        rows = []
        for ell in line_indices:
            for cp_c, cq_c in zip(c_p, c_q):
                numerator = cp_c * controlled_p_mat[ell, :] + cq_c * controlled_q_mat[ell, :]
                margin = S_max_vec[ell] - (cp_c * p_base[ell] + cq_c * q_base[ell])
                if margin <= margin_tol:
                    raise ValueError(
                        f"Nonpositive apparent-power margin at t={t}, line={ell}: margin={margin}. "
                        "Baseline/non-participating load already violates a polyhedral thermal constraint."
                    )
                rows.append(numerator / margin)

        out.append(np.vstack(rows))

    return out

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
    def __init__(
        self,
        NUM_TCLS,
        NUM_GROUPS,
        BASE_TEMP,
        ETA,
        W,
        ALPHA_MAT_CONTROL,
        XI,
        Qb,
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
        bus_reactive_powers=None,
        tcl_q_over_p=0.0,
        load_q_over_p=0.0,
        line_indices=None,
        R_volt=None,
        X_volt=None,
        v_min=None,
        v_max=None,
        v0=1.0,
        voltage_node_indices=None,
        near_duplicate_direction_tol=None,
        near_duplicate_norm_rel_tol=1e-3,
        stability_rho_max=0.98,
        stability_fallback_gain=None,
        squared_voltage_model=False,
        preserve_legacy_voltage_margins=False,
    ):
        self.NUM_TCLS = NUM_TCLS
        self.NUM_GROUPS = NUM_GROUPS
        self.BASE_TEMP = BASE_TEMP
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
        self.F_mat = F_mat
        self.bus_powers = bus_powers
        self.full_sched_for_control = full_sched_for_control
        self.S_MAX = S_MAX
        self.node_to_group = node_to_group
        self.NUM_NODES = NUM_NODES
        self.CONTROLLED_RATIO = CONTROLLED_RATIO
        self.bus_reactive_powers = bus_reactive_powers
        self.tcl_q_over_p = tcl_q_over_p
        self.load_q_over_p = load_q_over_p
        self.line_indices = line_indices
        self.R_volt = R_volt
        self.X_volt = X_volt
        self.v_min = v_min
        self.v_max = v_max
        self.v0 = v0
        self.voltage_node_indices = voltage_node_indices
        self.near_duplicate_direction_tol = near_duplicate_direction_tol
        self.near_duplicate_norm_rel_tol = near_duplicate_norm_rel_tol
        self.stability_rho_max = stability_rho_max
        self.stability_fallback_gain = stability_fallback_gain
        self.squared_voltage_model = squared_voltage_model
        self.preserve_legacy_voltage_margins = preserve_legacy_voltage_margins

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

    def input_to_modes(self, input, temps, base_mode):
        cont_mode = np.clip(input + np.expand_dims(np.array(base_mode),1),0,1)
        return self.cont_to_bin_mode(cont_mode,temps)

    def extract_policy(self, Sigma):
        K = Sigma[self.NUM_GROUPS:,:self.NUM_GROUPS] @ np.linalg.inv(Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS])
        U = Sigma[self.NUM_GROUPS:,self.NUM_GROUPS:] - K @ Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS] @ K.T
        return K,U

    def est_system(self, covariates, outputs, init_est, lam):
        cov_gram = covariates.T @ covariates
        V = cov_gram + lam*np.eye(cov_gram.shape[0])
        Z = outputs.T @ covariates  + lam*init_est
        V_inv = np.linalg.inv(V)
        Theta_hat = Z @ V_inv
        return Theta_hat, V_inv

    def approx_SDP(self, Theta_hat, V_inv, complete_xi, alpha_mats):
        # exact constrained SDP controller
        Sigma = cp.Variable((2*self.NUM_GROUPS,2*self.NUM_GROUPS), symmetric=True)
        constraints = [Sigma >> 0, 
                    Sigma[:self.NUM_GROUPS,:self.NUM_GROUPS] >> Theta_hat @ Sigma @ Theta_hat.T + self.W - self.ETA * cp.trace(Sigma @ V_inv)*np.eye(self.NUM_GROUPS)]
        constraints += [cp.trace(alpha_mat @ Sigma) <= complete_xi for alpha_mat in alpha_mats]
        prob = cp.Problem(cp.Minimize(cp.trace(self.Qb @ Sigma)), constraints)
        prob.solve()
        return Sigma.value

    def safe_scaling(self, Sigma_opt, Theta_hat, V_inv, complete_xi, alpha_mats):
        # compute safe scaling of optimistic Sigma to ensure constraint satisfaction

        # estimate covariance of safe policy
        Sigma_safe = np.zeros((2*self.NUM_GROUPS, 2*self.NUM_GROUPS))
        Sigma_safe[:self.NUM_GROUPS,:self.NUM_GROUPS] = sp.linalg.solve_discrete_lyapunov(Theta_hat[:self.NUM_GROUPS,:self.NUM_GROUPS], self.W)

        # compute scaling appropriately
        phi = 1
        for alpha_mat in alpha_mats:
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

    def stabilizing_fallback_sigma(self, A_hat_pre_gain, B_hat):
        if self.stability_fallback_gain is None:
            if np.linalg.norm(self.PRE_GAIN) > 1e-12:
                K_safe = np.zeros((self.NUM_GROUPS, self.NUM_GROUPS))
            else:
                K_safe = -0.4 * np.eye(self.NUM_GROUPS)
        else:
            K_safe = np.asarray(self.stability_fallback_gain, dtype=float)

        A_cl = A_hat_pre_gain + B_hat @ K_safe
        rho = np.max(np.abs(np.linalg.eigvals(A_cl)))
        if rho >= self.stability_rho_max:
            K_safe = np.zeros((self.NUM_GROUPS, self.NUM_GROUPS))
            A_cl = A_hat_pre_gain
            rho = np.max(np.abs(np.linalg.eigvals(A_cl)))
            if rho >= self.stability_rho_max:
                return None, rho

        x_cov = sp.linalg.solve_discrete_lyapunov(A_cl, self.W)
        x_cov = 0.5 * (x_cov + x_cov.T)
        sigma_safe = np.block([
            [x_cov, x_cov @ K_safe.T],
            [K_safe @ x_cov, K_safe @ x_cov @ K_safe.T],
        ])
        return 0.5 * (sigma_safe + sigma_safe.T), rho

    def optimistic_phase_upd(self, past_inputs, past_ambients, past_states, last_Sigma, last_Sigma_bar, init_est, t, skip_step, last_base_mode, ambient, base_temp):
        complete_xi = self.XI - self.XI_BUFFER_SCALE*np.sqrt(1/t)
        covariates = np.concatenate((past_states[:-1,:], past_inputs[:-1,:], past_ambients[:-1,:]),axis=1)
        outputs = past_states[1:,:]
        if t == self.EXPLORE_DURATION+1 or t % skip_step == 0:
            # estimate unknown parameters and process estimate
            Theta_hat_full, V_inv_full = self.est_system(covariates, outputs, init_est, self.LAM)
            B_hat = Theta_hat_full[:,self.NUM_GROUPS:2*self.NUM_GROUPS].copy()
            A_hat = Theta_hat_full[:,:self.NUM_GROUPS].copy()
            A_hat_pre_gain = A_hat + B_hat @ self.PRE_GAIN # account for pre gain
            Theta_hat = np.concatenate([A_hat_pre_gain, B_hat], axis=1)
            V_inv = V_inv_full[:2*self.NUM_GROUPS,:2*self.NUM_GROUPS].copy() # V_inv is the (state, input) part of the Gram_inv
            G_hat = Theta_hat_full[:,2*self.NUM_GROUPS:].copy()

            # compute constraint estimate
            # base_mode = (base_temp - ambient)*(1 - np.diag(A_hat))/np.diag(B_hat)
            base_mode = (-np.linalg.inv(B_hat) @ (np.array([base_temp]).T - A_hat @ np.array([base_temp]).T - G_hat @ np.array([ambient]).T)).flatten().tolist()
            power_consts = compute_apparent_power_consts(
                self.F_mat,
                self.bus_powers,
                self.full_sched_for_control[[t]],
                [[b] for b in base_mode],
                self.S_MAX,
                self.node_to_group,
                self.NUM_NODES,
                self.CONTROLLED_RATIO,
                1,
                self.NUM_GROUPS,
                bus_reactive_powers=self.bus_reactive_powers,
                tcl_q_over_p=self.tcl_q_over_p,
                load_q_over_p=self.load_q_over_p,
                line_indices=self.line_indices,
            )
            alpha = build_alpha_list_from_power_rows(power_consts[0], self.NUM_GROUPS)
            if self.R_volt is not None and self.X_volt is not None:
                voltage_consts = compute_voltage_consts(
                    self.R_volt,
                    self.X_volt,
                    self.bus_powers,
                    self.full_sched_for_control[[t]],
                    [[b] for b in base_mode],
                    self.v_min,
                    self.v_max,
                    self.v0,
                    self.node_to_group,
                    self.NUM_NODES,
                    self.CONTROLLED_RATIO,
                    1,
                    self.NUM_GROUPS,
                    bus_reactive_powers=self.bus_reactive_powers,
                    tcl_q_over_p=self.tcl_q_over_p,
                    load_q_over_p=self.load_q_over_p,
                    voltage_node_indices=self.voltage_node_indices,
                    squared_voltage_model=self.squared_voltage_model,
                    preserve_legacy_margins=self.preserve_legacy_voltage_margins,
                )
                alpha += build_alpha_list_from_input_rows(voltage_consts[0], self.NUM_GROUPS)
            const_mult = np.block([[np.eye(self.NUM_GROUPS),np.zeros((self.NUM_GROUPS,self.NUM_GROUPS))],[self.PRE_GAIN,np.eye(self.NUM_GROUPS)]]).T
            alpha_pre_gain = [const_mult @ a for a in alpha]
            alpha_pre_gain = prune_psd_dominated_rank1_alphas(alpha_pre_gain)
            if self.near_duplicate_direction_tol is not None:
                alpha_pre_gain = prune_near_duplicate_rank1_alphas(
                    alpha_pre_gain,
                    direction_tol=self.near_duplicate_direction_tol,
                    norm_rel_tol=self.near_duplicate_norm_rel_tol,
                )
            alpha_mat = [a @ a.T for a in alpha_pre_gain]

            # solve for policy with approximate SDP and safe scaling
            Sigma_opt = self.approx_SDP(Theta_hat, V_inv, complete_xi, alpha_mat)
            Sigma_bar = self.safe_scaling(Sigma_opt, Theta_hat, V_inv, complete_xi, alpha_mat)
            K_bar, _ = self.extract_policy(Sigma_bar)
            rho_bar = np.max(np.abs(np.linalg.eigvals(A_hat_pre_gain + B_hat @ K_bar)))
            if rho_bar > self.stability_rho_max:
                fallback_sigma, fallback_rho = self.stabilizing_fallback_sigma(
                    A_hat_pre_gain,
                    B_hat,
                )
                print(
                    f"unstable policy found at t={t}: "
                    f"estimated spectral radius {rho_bar:.6g} exceeds "
                    f"{self.stability_rho_max:.6g}; "
                    f"fallback rho={fallback_rho:.6g}"
                )
                if fallback_sigma is not None:
                    Sigma_bar = fallback_sigma
                elif last_Sigma_bar is not None:
                    Sigma_bar = last_Sigma_bar
                else:
                    Sigma_bar = last_Sigma
        else:
            Sigma_bar = last_Sigma_bar
            base_mode= last_base_mode
        
        Sigma = last_Sigma + (Sigma_bar - last_Sigma)*self.ZETA
        return Sigma, Sigma_bar, base_mode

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
