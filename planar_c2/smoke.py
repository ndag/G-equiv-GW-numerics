"""Small solver controls used by the reproduction command."""

def smoke_check() -> dict[str, float | str]:
    import numpy as np
    from .curves import Config, make_curve_space, validate_curve
    from .gw import solve_ordinary_gw
    from .averaged_cost import solve_averaged_c2_gw

    config = Config(curves_per_type=2, points_per_curve=16, seed=31,
                    max_iterations=35, random_restarts=3, bootstrap_repetitions=100)
    curve = make_curve_space(0, "ellipse", np.random.default_rng(12), 16)
    if max(validate_curve(curve).values()) > 1e-12:
        raise ValueError("The generated smoke-test curve has invalid actions.")
    solver_config = config.solver()
    action_x, action_y = curve.actions["reflect-x"], curve.actions["reflect-y"]
    ordinary, _ = solve_ordinary_gw(curve.distance, curve.distance, solver_config)
    identical, _ = solve_averaged_c2_gw(curve.distance, curve.distance, action_x, action_x, solver_config)
    different, diagnostics = solve_averaged_c2_gw(
        curve.distance, curve.distance, action_x, action_y, solver_config)
    if ordinary > 1e-8 or identical > 1e-8 or different < 1e-3:
        raise ValueError("The solver smoke-test control distances failed.")
    coupling = diagnostics["coupling"]
    if (np.min(coupling) < -1e-12 or np.max(np.abs(coupling.sum(axis=0) - 1 / 16)) > 1e-10
            or np.max(np.abs(coupling.sum(axis=1) - 1 / 16)) > 1e-10
            or diagnostics["objective_recomputation_residual"] > 1e-10):
        raise ValueError("A smoke-test raw coupling failed marginal or objective checks.")
    return {"status": "passed", "same_carrier_ordinary_gw": ordinary,
            "identical_action_c2_gw": identical, "different_action_c2_gw": different,
            "formulation": "averaged_cost", "optimization_domain": "all_couplings"}
