import numpy as np

from tcl_safe_adapt.io.results import load_result_bundle
from tcl_safe_adapt.algorithms.safe_adapt import _group_downstream_matrix


def load_result(path):
    """Load a controlled or uncontrolled result bundle."""
    return load_result_bundle(path)


def mode_tensor(result):
    """Return realized mode fractions as T x G x trials."""
    mode_trial_rec = result["mode_trial_rec"]
    num_groups = result["metadata"]["NUM_GROUPS"]
    return np.array([
        [np.mean(mode_trial_rec[i][j], axis=1) for j in range(num_groups)]
        for i in range(len(mode_trial_rec))
    ]).T


def group_temperature_tensor(result):
    """Return average group temperatures as T x G x trials."""
    temp_trial_rec = result["temp_trial_rec"]
    return np.array([
        [np.mean(temp_trial_rec[i][j], axis=1) for j in range(len(temp_trial_rec[i]))]
        for i in range(len(temp_trial_rec))
    ]).T


def common_power_voltage_terms(result):
    """Build node and line coefficients used in all power/voltage plots."""
    md = result["metadata"]
    num_nodes = md["NUM_NODES"]
    num_groups = md["NUM_GROUPS"]
    controlled_ratio = md["CONTROLLED_RATIO"]
    node_to_group = md["node_to_group"]
    p_nom = result["bus_powers"][1:]
    if result["bus_reactive_powers"].size == 0:
        q_nom = md["LOAD_Q_OVER_P"] * p_nom
    else:
        q_nom = result["bus_reactive_powers"][1:]

    tcl_q_over_p_vec = np.full(num_nodes, md["TCL_Q_OVER_P"])
    f_mat = result["F_mat"]

    p_group_mat = controlled_ratio * _group_downstream_matrix(
        f_mat, p_nom, node_to_group, num_nodes, num_groups
    )
    q_group_mat = controlled_ratio * _group_downstream_matrix(
        f_mat, p_nom * tcl_q_over_p_vec, node_to_group, num_nodes, num_groups
    )
    p_np_line_nom = (1 - controlled_ratio) * (f_mat.T @ p_nom)
    q_np_line_nom = (1 - controlled_ratio) * (f_mat.T @ q_nom)

    node_groups = np.array([node_to_group[i] for i in range(num_nodes)], dtype=int)
    controlled_p_node = controlled_ratio * p_nom
    controlled_q_node = controlled_ratio * p_nom * tcl_q_over_p_vec
    nonpart_p_node = (1 - controlled_ratio) * p_nom
    nonpart_q_node = (1 - controlled_ratio) * q_nom

    return {
        "p_group_mat": p_group_mat,
        "q_group_mat": q_group_mat,
        "p_np_line_nom": p_np_line_nom,
        "q_np_line_nom": q_np_line_nom,
        "node_groups": node_groups,
        "controlled_p_node": controlled_p_node,
        "controlled_q_node": controlled_q_node,
        "nonpart_p_node": nonpart_p_node,
        "nonpart_q_node": nonpart_q_node,
    }


def block_indices(num_steps, block_size):
    return range(1, int(num_steps / block_size))


def block_time_index(result, block_size, start_datetime=np.datetime64("2028-08-05 00:00")):
    md = result["metadata"]
    inds = np.array([b * block_size for b in block_indices(md["NUM_STEPS"], block_size)])
    return start_datetime + (inds * md["TIME_INC"]).astype("timedelta64[s]")


def voltage_from_node_power(result, p_node, q_node):
    """Return voltage magnitude from LinDistFlow node powers."""
    md = result["metadata"]
    raw_voltage = (
        md["V0"]
        + np.einsum("nm,tmr->tnr", result["R_VOLT"], p_node)
        + np.einsum("nm,tmr->tnr", result["X_VOLT"], q_node)
    )
    if md.get("USE_SQUARED_VOLTAGE_MODEL", False):
        v_sq = (
            md["V0"] ** 2
            + 2.0 * md["V0"] * (
                np.einsum("nm,tmr->tnr", result["R_VOLT"], p_node)
                + np.einsum("nm,tmr->tnr", result["X_VOLT"], q_node)
            )
        )
        return np.sqrt(np.maximum(v_sq, 0.0))
    return raw_voltage


def compute_voltage_power_blocks(result, block_size=50):
    """Compute blockwise voltage quantiles, loading quantiles, and violations."""
    md = result["metadata"]
    delta = md["DELTA"]
    num_steps = md["NUM_STEPS"]
    num_nodes = md["NUM_NODES"]
    m_abs = mode_tensor(result)
    terms = common_power_voltage_terms(result)

    line_count = terms["p_group_mat"].shape[0]
    num_blocks = int(num_steps / block_size) - 1
    line_loading_quantiles = np.zeros((num_blocks, line_count))
    voltage_quantiles = np.zeros((num_blocks, num_nodes))
    line_violation_probs = np.zeros((num_blocks, line_count))
    voltage_violation_probs = np.zeros((num_blocks, num_nodes))

    full_sched = result["full_sched"]
    s_max = result["S_MAX"]

    for out_ind, b in enumerate(block_indices(num_steps, block_size)):
        sl = slice((b - 1) * block_size, b * block_size)
        m_block = m_abs[sl, :, :]

        p_block = (
            full_sched[sl, None, None] * terms["p_np_line_nom"][None, :, None]
            + np.einsum("lg,tgn->tln", terms["p_group_mat"], m_block)
        )
        q_block = (
            full_sched[sl, None, None] * terms["q_np_line_nom"][None, :, None]
            + np.einsum("lg,tgn->tln", terms["q_group_mat"], m_block)
        )
        loading = np.sqrt(p_block**2 + q_block**2) / s_max[None, :, None]
        line_loading_quantiles[out_ind, :] = np.percentile(loading, 100 * (1 - delta), axis=(0, 2))
        line_violation_probs[out_ind, :] = np.mean(loading > 1.0, axis=(0, 2))

        m_node = m_block[:, terms["node_groups"], :]
        p_node = (
            full_sched[sl, None, None] * terms["nonpart_p_node"][None, :, None]
            + terms["controlled_p_node"][None, :, None] * m_node
        )
        q_node = (
            full_sched[sl, None, None] * terms["nonpart_q_node"][None, :, None]
            + terms["controlled_q_node"][None, :, None] * m_node
        )
        voltage = voltage_from_node_power(result, p_node, q_node)
        voltage_quantiles[out_ind, :] = np.percentile(voltage, 100 * delta, axis=(0, 2))
        voltage_violation_probs[out_ind, :] = np.mean(
            (voltage < md["V_MIN"]) | (voltage > md["V_MAX"]),
            axis=(0, 2),
        )

    return {
        "time": block_time_index(result, block_size),
        "line_loading_quantiles": line_loading_quantiles,
        "voltage_quantiles": voltage_quantiles,
        "line_violation_probs": line_violation_probs,
        "voltage_violation_probs": voltage_violation_probs,
    }


def steady_state_policy_cost(result, K, U):
    """Return trace(Qb @ Sigma_pol) for a valid true closed-loop policy."""
    pre_gain = result["metadata"]["PRE_GAIN"]
    A = result["A"]
    B = result["B"]
    W = result["W"]
    Qb = result["Qb"]
    feedback = pre_gain + K
    A_cl = A + B @ feedback
    U = 0.5 * (U + U.T)
    import scipy as sp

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


def compute_learning_blocks(result):
    """Compute controlled-run learning summaries from saved raw records."""
    md = result["metadata"]
    block_size = md["SKIP_STEP"]
    num_steps = md["NUM_STEPS"]
    block_ends = np.arange(block_size, num_steps, block_size)
    time = np.datetime64("2028-08-05 00:00") + (block_ends * md["TIME_INC"]).astype("timedelta64[s]")
    realized_cost = np.array([
        np.mean(result["cost_rec"][end - block_size:end, :])
        for end in block_ends
    ])

    opt_list = result.get("opt_list")
    if opt_list is None:
        return {
            "time": time,
            "realized_cost": realized_cost,
        }

    oracle_update_steps = np.arange(0, num_steps, block_size)
    oracle_cost = np.array([
        np.trace(result["Qb_PRE_GAIN"] @ opt_list[i])
        for i in range(2, len(opt_list), 3)
    ])
    oracle_cost_interp = np.interp(block_ends, oracle_update_steps, oracle_cost)

    K_rec = result["K_rec"]
    U_rec = result["U_rec"]
    policy_cost_rec = np.full(result["cost_rec"].shape, np.nan)

    policy_block_ends = np.arange(md["EXPLORE_DURATION"] + block_size, num_steps, block_size)
    policy_time = np.datetime64("2028-08-05 00:00") + (policy_block_ends * md["TIME_INC"]).astype("timedelta64[s]")
    policy_cost = np.full(policy_block_ends.shape, np.nan, dtype=float)
    for block_ind, end in enumerate(policy_block_ends):
        trial_costs = []
        t = end - 1
        for trial in range(K_rec.shape[1]):
            if not np.isnan(K_rec[t, trial]).any():
                cost = steady_state_policy_cost(result, K_rec[t, trial], U_rec[t, trial])
                policy_cost_rec[t, trial] = cost
                if np.isfinite(cost):
                    trial_costs.append(cost)
        if trial_costs:
            policy_cost[block_ind] = np.median(trial_costs)
    policy_oracle_cost = np.interp(
        policy_block_ends,
        oracle_update_steps,
        np.array([
            steady_state_policy_cost(result, opt_list[i], opt_list[i + 1])
            for i in range(0, len(opt_list), 3)
        ]),
    )

    return {
        "time": time,
        "realized_cost": realized_cost,
        "oracle_cost": oracle_cost_interp,
        "cost_gap": realized_cost - oracle_cost_interp,
        "policy_time": policy_time,
        "policy_cost": policy_cost,
        "policy_oracle_cost": policy_oracle_cost,
        "policy_suboptimality": policy_cost - policy_oracle_cost,
        "policy_cost_rec": policy_cost_rec,
    }

