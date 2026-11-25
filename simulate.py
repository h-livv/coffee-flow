import numpy as np
import scipy.integrate
import model
import schedules

def simulate(p: model.Params):
    init_state = np.concatenate([np.zeros(p.N), np.ones(p.N), [0.0]])

    sol = scipy.integrate.solve_ivp(
        model.rhs,
        (0, p.t_end),
        init_state,
        method=p.method,
        args=(p,),
        rtol=p.rtol,
        atol=p.atol,
        t_eval=np.linspace(0, p.t_end, 201),
    )

    if sol.success == False:
        raise RuntimeError(sol.message)

    return sol

if __name__ == "__main__":
    params = model.Params(schedule=schedules.constant(2.0))
    solution = simulate(params)
