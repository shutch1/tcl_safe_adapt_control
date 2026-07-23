# IEEE-123 CSV export

Files generated from `case_ieee123(1).m`:

- `bus.csv`: MATPOWER `mpc.bus`
- `gen.csv`: MATPOWER `mpc.gen`
- `branch.csv`: MATPOWER `mpc.branch`
- `gencost.csv`: MATPOWER `mpc.gencost`
- `metadata.csv`: scalar metadata currently containing `baseMVA`
- `load_ieee123_network.py`: loads the CSV files and constructs:
  - reduced incidence matrix, with row/line `i-1` equal to the line feeding bus `i`
  - full incidence matrix including the slack/source bus column
  - line resistance array indexed by fed bus
  - line reactance array indexed by fed bus
  - optional physical resistance/reactance/inductance arrays

Run:

```bash
python load_ieee123_network.py
```
