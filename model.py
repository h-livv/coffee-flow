import numpy as np
from dataclasses import dataclass
from collections.abc import Callable

@dataclass(frozen=True)
class Params:
    schedule: Callable[[float], float] 
    Da: float = 15
    r: float = 0.3
    phi_s: float = 0.7
    N: int = 100
    t_end: float = 15
    method: str = "RK45"
    rtol: float = 1e-8
    atol: float = 1e-10

    @property
    def dz(self) -> float:
        return 1 / self.N

    @property
    def gamma(self) -> float:
        return (self.r*(1 - self.phi_s))/self.phi_s

    @property
    def n_state(self) -> int:
        return 2*self.N + 1

def rate(c, s, r):
    return s*(s - r*c)*(1-c)

def rhs(t, y, p):
    c = y[0:p.N]
    s = y[p.N:2*p.N]
    M = y[2*p.N]
    Q = p.schedule(t)

    F = np.empty(p.N + 1)

    F[0] = 0

    F[1:] = Q * c

    dc_dt = -(F[1:] - F[:-1])/(p.dz) + p.Da * rate(c, s, p.r)

    ds_dt = - (p.gamma * p.Da * rate(c, s, p.r))

    dM_dt = F[p.N]

    dy_dt = np.concatenate((dc_dt, ds_dt, [dM_dt]))

    return dy_dt


