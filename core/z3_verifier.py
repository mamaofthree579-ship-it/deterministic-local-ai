import z3
from sympy import sympify, lambdify

def verify_state_invariants(verified_steps: list[dict], lower_bound: float = 0.0, upper_bound: float = 1e6) -> dict:
    """
    Uses Z3 SMT solver to formally verify that evaluated simulation states
    satisfy strict mathematical invariants before committing to the block chain.
    """
    solver = z3.Solver()
    env = {}
    proof_log = []

    for step in verified_steps:
        lhs = step["lhs"]
        expr = sympify(step["sympy_eval"])

        # Substitute already-resolved variables from earlier lines
        numeric_val = float(expr.subs(env).evalf())
        env[lhs] = numeric_val

        # Declare Z3 Real variable and assert invariant bounds
        z3_var = z3.Real(lhs)
        solver.add(z3_var == numeric_val)
        solver.add(z3_var >= lower_bound)
        solver.add(z3_var <= upper_bound)

        status = solver.check()
        if status != z3.sat:
            return {
                "z3_status": "UNSAT_INVARIANT_VIOLATION",
                "failed_variable": lhs,
                "computed_value": numeric_val,
                "allowed_range": [lower_bound, upper_bound],
                "proof_log": proof_log,
            }

        proof_log.append({
            "variable": lhs,
            "verified_value": numeric_val,
            "invariant": f"{lower_bound} <= {lhs} <= {upper_bound}",
            "status": "SAT_PROVED"
        })

    return {
        "z3_status": "SAT_ALL_INVARIANTS_PROVED",
        "resolved_state": env,
        "proof_log": proof_log,
    }
