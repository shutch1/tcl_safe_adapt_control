#!/usr/bin/env python3
"""Load IEEE-123 MATPOWER CSV data and construct bus-indexed network arrays.

The reduced incidence matrix returned here has one row per energized line and one
column per non-slack bus. Row ``i-1`` is the line feeding bus ``i``. For a branch
f -> t, the row contains +1 at bus t and -1 at bus f if f is not the slack/source
bus. The slack/source column is omitted in the reduced matrix.

MATPOWER stores branch ``r`` and ``x`` in per-unit. The main arrays returned are
therefore per-unit resistance and reactance. Optional physical-unit arrays are
computed from baseMVA and baseKV using Z_base = baseKV^2 / baseMVA ohms.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import csv


def _load_csv(path: Path) -> tuple[list[str], np.ndarray]:
    """Load a numeric CSV with a single header row."""
    header = path.read_text().splitlines()[0].split(',')
    data = np.loadtxt(path, delimiter=',', skiprows=1)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    return header, data


def _col(header: list[str], name: str) -> int:
    try:
        return header.index(name)
    except ValueError as exc:
        raise KeyError(f"Column {name!r} not found. Available columns: {header}") from exc


def load_ieee123(csv_dir: str | Path | None = None,
                 f_hz: float = 60.0) -> dict[str, np.ndarray | float | list[int]]:
    """Load CSV files and construct incidence and line-parameter arrays.

    Returns
    -------
    dict
        Keys include:
        - bus, gen, branch, gencost: raw numeric matrices from CSV.
        - incidence: reduced branch-bus incidence, shape (55, 55) for this case.
          Row i-1 is the line feeding bus i, and the slack/source bus is omitted.
        - incidence_full: full branch-bus incidence including the slack/source bus.
        - line_resistance_pu: r array indexed by fed bus, i.e. r[tbus-1].
        - line_reactance_pu: x array indexed by fed bus, i.e. x[tbus-1].
        - line_resistance_ohm: approximate physical resistance array.
        - line_reactance_ohm: approximate physical reactance array.
        - line_inductance_h: approximate physical inductance array, X_ohm/(2*pi*f_hz).
        - fed_buses: bus numbers corresponding to line-array indices.
        - slack_bus: slack/source bus number.
    """
    if csv_dir is None:
        csv_dir = Path(__file__).resolve().parents[1] / 'datasets' / 'ieee123_csv'
    csv_dir = Path(csv_dir)

    bus_header, bus = _load_csv(csv_dir / 'bus.csv')
    gen_header, gen = _load_csv(csv_dir / 'gen.csv')
    branch_header, branch = _load_csv(csv_dir / 'branch.csv')
    gencost_header, gencost = _load_csv(csv_dir / 'gencost.csv')

    metadata = {}
    with open(csv_dir / "metadata.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # skip header
        for row in reader:
            if not row:
                continue
            key = row[0].strip()
            value = row[1].strip()
            metadata[key] = value
    base_mva = float(metadata['baseMVA'])

    bus_ids = bus[:, _col(bus_header, 'bus_i')].astype(int)
    bus_to_col = {bus_id: j for j, bus_id in enumerate(bus_ids)}
    bus_types = bus[:, _col(bus_header, 'type')].astype(int)
    slack_candidates = bus_ids[bus_types == 3]
    if len(slack_candidates) != 1:
        raise ValueError(f"Expected exactly one slack bus, found {slack_candidates.tolist()}")
    slack_bus = int(slack_candidates[0])

    non_slack_buses = [int(b) for b in bus_ids if int(b) != slack_bus]
    non_slack_to_col = {bus_id: j for j, bus_id in enumerate(non_slack_buses)}

    fbus = branch[:, _col(branch_header, 'fbus')].astype(int)
    tbus = branch[:, _col(branch_header, 'tbus')].astype(int)
    r_pu = branch[:, _col(branch_header, 'r')]
    x_pu = branch[:, _col(branch_header, 'x')]

    # This case is radial: each non-slack bus has exactly one incoming branch.
    if sorted(tbus.tolist()) != sorted(non_slack_buses):
        raise ValueError(
            "The to-bus set does not match the set of non-slack buses, so a unique "
            "bus-indexed line array cannot be constructed without additional logic."
        )

    n_lines = len(non_slack_buses)
    incidence = np.zeros((n_lines, len(non_slack_buses)))
    incidence_full = np.zeros((n_lines, len(bus_ids)))
    line_resistance_pu = np.zeros(n_lines)
    line_reactance_pu = np.zeros(n_lines)

    for f, t, r, x in zip(fbus, tbus, r_pu, x_pu):
        # Row/line index is the index of the bus fed by this branch.
        row = non_slack_to_col[int(t)]

        incidence[row, non_slack_to_col[int(t)]] = 1.0
        incidence_full[row, bus_to_col[int(t)]] = 1.0
        if int(f) != slack_bus:
            incidence[row, non_slack_to_col[int(f)]] = -1.0
        incidence_full[row, bus_to_col[int(f)]] = -1.0

        line_resistance_pu[row] = r
        line_reactance_pu[row] = x

    basekv_col = _col(bus_header, 'baseKV')
    # Use the fed bus baseKV for the branch base. For this file, all buses are 4.16 kV.
    fed_base_kv = np.array([bus[bus_to_col[bus_id], basekv_col] for bus_id in non_slack_buses])
    z_base_ohm = fed_base_kv**2 / base_mva
    line_resistance_ohm = line_resistance_pu * z_base_ohm
    line_reactance_ohm = line_reactance_pu * z_base_ohm
    line_inductance_h = line_reactance_ohm / (2.0 * np.pi * f_hz)

    return {
        'bus': bus,
        'gen': gen,
        'branch': branch,
        'gencost': gencost,
        'base_mva': base_mva,
        'slack_bus': slack_bus,
        'fed_buses': non_slack_buses,
        'incidence': incidence,
        'incidence_full': incidence_full,
        'line_resistance_pu': line_resistance_pu,
        'line_reactance_pu': line_reactance_pu,
        'line_resistance_ohm': line_resistance_ohm,
        'line_reactance_ohm': line_reactance_ohm,
        'line_inductance_h': line_inductance_h,
    }


if __name__ == '__main__':
    data = load_ieee123()
    print('incidence shape:', data['incidence'].shape)
    print('incidence_full shape:', data['incidence_full'].shape)
    print('first five fed buses:', data['fed_buses'][:5])
    print('first five r [p.u.]:', data['line_resistance_pu'][:5])
    print('first five x [p.u.]:', data['line_reactance_pu'][:5])
    print('first five L [H] at 60 Hz:', data['line_inductance_h'][:5])


