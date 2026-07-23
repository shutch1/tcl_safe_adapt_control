import numpy as np

from tcl_safe_adapt.io.results import load_result_bundle, save_result_bundle


def test_result_bundle_round_trip(tmp_path):
    result_dir = save_result_bundle(
        tmp_path,
        "demo",
        arrays={"x": np.array([1.0, 2.0, 3.0])},
        metadata={"name": "round-trip"},
        pickles={"payload": {"ok": True}},
    )

    loaded = load_result_bundle(result_dir)

    np.testing.assert_allclose(loaded["x"], np.array([1.0, 2.0, 3.0]))
    assert loaded["metadata"] == {"name": "round-trip"}
    assert loaded["payload"] == {"ok": True}
