from pathlib import Path
import pickle as pk

import numpy as np


def save_result_bundle(output_root, run_name, arrays=None, metadata=None, pickles=None):
    """Save a simulation result bundle that notebooks can reload."""
    output_root = Path(output_root)
    result_dir = output_root / run_name
    result_dir.mkdir(parents=True, exist_ok=True)

    arrays = {} if arrays is None else arrays
    metadata = {} if metadata is None else metadata
    pickles = {} if pickles is None else pickles

    if arrays:
        np.savez_compressed(result_dir / "arrays.npz", **arrays)

    with open(result_dir / "metadata.pkl", "wb") as f:
        pk.dump(metadata, f)

    for name, obj in pickles.items():
        with open(result_dir / f"{name}.pkl", "wb") as f:
            pk.dump(obj, f)

    return result_dir


def load_result_bundle(result_dir):
    """Load a result bundle created by save_result_bundle."""
    result_dir = Path(result_dir)
    out = {"result_dir": result_dir}

    arrays_path = result_dir / "arrays.npz"
    if arrays_path.exists():
        with np.load(arrays_path, allow_pickle=True) as data:
            out.update({key: data[key] for key in data.files})

    metadata_path = result_dir / "metadata.pkl"
    if metadata_path.exists():
        with open(metadata_path, "rb") as f:
            out["metadata"] = pk.load(f)

    for path in result_dir.glob("*.pkl"):
        if path.name == "metadata.pkl":
            continue
        with open(path, "rb") as f:
            out[path.stem] = pk.load(f)

    trials_dir = result_dir / "trials"
    if trials_dir.exists() and (
        "mode_trial_rec" not in out or "temp_trial_rec" not in out
    ):
        trial_paths = sorted(trials_dir.glob("trial_*.npz"))
        if trial_paths:
            metadata = out.get("metadata", {})
            num_groups = int(metadata.get("NUM_GROUPS", 0))
            if num_groups <= 0:
                with np.load(trial_paths[0], allow_pickle=False) as data:
                    num_groups = sum(
                        1 for key in data.files if key.startswith("mode_")
                    )

            mode_trial_rec = []
            temp_trial_rec = []
            for trial_path in trial_paths:
                with np.load(trial_path, allow_pickle=False) as data:
                    mode_trial_rec.append([
                        data[f"mode_{group}"]
                        for group in range(num_groups)
                    ])
                    temp_trial_rec.append([
                        data[f"temp_{group}"]
                        for group in range(num_groups)
                    ])

            out.setdefault("mode_trial_rec", mode_trial_rec)
            out.setdefault("temp_trial_rec", temp_trial_rec)
            out["trial_files"] = trial_paths

    return out
