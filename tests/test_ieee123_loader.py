from tcl_safe_adapt.grid.ieee123 import load_ieee123


def test_ieee123_loader_shapes():
    data = load_ieee123()

    assert data["slack_bus"] == 1
    assert data["incidence"].shape[0] == data["incidence"].shape[1]
    assert data["incidence"].shape[0] == len(data["fed_buses"])
    assert data["line_resistance_pu"].shape == data["line_reactance_pu"].shape
