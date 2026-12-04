"""Independent joint and separable solvers for the declared source family.

The small linear amplitude problem is solved by enumerating its box faces.
Outer geometry derivatives include the response of all free amplitudes.
No observations outside the supplied training vector enter either solver.
"""
from itertools import product
import time

import numpy as np
from scipy.optimize import least_squares, differential_evolution

SCALE = np.array([8., 8., 160., 160., 160.])
PRIOR = np.array([4., 2., 60., 60., 60.])
LOWER = np.array([.05, 0., 0., 20., 20.])
UPPER = np.array([8., 8., 160., 180., 180.])


def bump_derivative(s):
    inside = np.abs(s) < 1
    b = np.where(inside, np.cos(np.pi*s/2)**2, 0.)
    derivative = np.where(inside, -np.pi/2*np.sin(np.pi*s), 0.)
    return b, derivative


def source_jacobian(x, theta):
    """Analytic derivative with respect to stored m/km parameters."""
    ap, an, d, wp, wn = theta
    sp = (x/1000-d)/wp
    sn = (x/1000+d)/wn
    bp, dp = bump_derivative(sp)
    bn, dn = bump_derivative(sn)
    return np.column_stack((bp, -bn, -ap*dp/wp-an*dn/wn,
                            -ap*dp*sp/wp, an*dn*sn/wn))


def box_linear(matrix, target, lower, upper):
    """Global box-constrained LS in one or two variables, including fixed ones."""
    states = [(0,) if lo == hi else (-1, 0, 1) for lo, hi in zip(lower, upper)]
    best = None
    for face in product(*states):
        # State zero is free unless that coordinate has equal bounds.
        free = np.array([s == 0 and lo < hi for s, lo, hi in zip(face, lower, upper)])
        a = np.array([hi if s == 1 else lo for s, lo, hi in zip(face, lower, upper)])
        rhs = target-matrix[:, ~free]@a[~free]
        if np.any(free):
            a[free] = np.linalg.lstsq(matrix[:, free], rhs, rcond=None)[0]
        if np.any(a < lower-1e-9) or np.any(a > upper+1e-9):
            continue
        a = np.clip(a, lower, upper)
        residual = matrix@a-target
        value = float(residual@residual)
        if best is None or value < best[0]:
            best = (value, a)
    if best is None:
        raise RuntimeError('No feasible amplitude face')
    return best[1]


class SourceInverse:
    def __init__(self, x, receiver, observed, signed, lam=.001, prior=None,
                 negative_upper=8., fixed_negative=None):
        self.x = np.asarray(x)
        self.K = np.asarray(receiver)
        self.y = np.asarray(observed)
        self.signed = signed
        self.lam = float(lam)
        self.prior = PRIOR.copy() if prior is None else np.array(prior, float)
        self.lower, self.upper = LOWER.copy(), UPPER.copy()
        self.upper[1] = negative_upper
        if fixed_negative is not None:
            self.lower[1] = self.upper[1] = fixed_negative
        self.active = np.array([0, 1, 2, 3, 4] if signed else [0, 2, 3])
        self.amplitude = np.array([0, 1] if signed else [0])
        self.geometry = np.array([2, 3, 4] if signed else [2, 3])
        self._cached_q = None
        if not np.isfinite(lam) or lam < 0:
            raise ValueError('Regularisation must be finite and nonnegative')

    def expand(self, coordinates):
        theta = self.prior.copy()
        theta[self.active] = coordinates*SCALE[self.active]
        if not self.signed:
            theta[1] = 0.
        return theta

    def residual(self, theta):
        from extended_models import source_field
        return np.r_[self.K@source_field(self.x, theta)-self.y,
                     np.sqrt(self.lam)*(theta[self.active]-self.prior[self.active])/SCALE[self.active]]

    def data_jacobian(self, theta):
        return (self.K@source_jacobian(self.x, theta))[:, self.active]*SCALE[self.active]

    def joint_jacobian(self, coordinates):
        return np.vstack((self.data_jacobian(self.expand(coordinates)),
                          np.sqrt(self.lam)*np.eye(len(self.active))))

    def projected(self, coordinates):
        if self._cached_q is not None and np.array_equal(coordinates, self._cached_q):
            return self._cached_projection
        theta = self.prior.copy()
        theta[self.geometry] = coordinates*SCALE[self.geometry]
        if not self.signed:
            theta[1] = 0.
        _, _, d, wp, wn = theta
        sp, sn = (self.x/1000-d)/wp, (self.x/1000+d)/wn
        bp, dp = bump_derivative(sp)
        bn, dn = bump_derivative(sn)
        if self.signed:
            fields = np.column_stack((bp, -bn))
            changes = [np.column_stack((-dp/wp, -dn/wn)),
                       np.column_stack((-dp*sp/wp, np.zeros_like(sp))),
                       np.column_stack((np.zeros_like(sn), dn*sn/wn))]
        else:
            fields = bp[:, None]
            changes = [(-dp/wp)[:, None], (-dp*sp/wp)[:, None]]
        count = len(self.amplitude)
        matrix = np.vstack((self.K@fields,
                            np.diag(np.sqrt(self.lam)/SCALE[self.amplitude])))
        target = np.r_[self.y, np.sqrt(self.lam)*self.prior[self.amplitude]/SCALE[self.amplitude]]
        amplitude = box_linear(matrix, target, self.lower[self.amplitude], self.upper[self.amplitude])
        theta[self.amplitude] = amplitude
        residual = matrix@amplitude-target
        free = ((amplitude > self.lower[self.amplitude]+1e-7) &
                (amplitude < self.upper[self.amplitude]-1e-7))
        columns = []
        for index, change in zip(self.geometry, changes):
            derivative = np.vstack((self.K@change*SCALE[index], np.zeros((count, count))))
            column = derivative@amplitude
            if np.any(free):
                normal = matrix[:, free].T@matrix[:, free]
                rhs = -(derivative[:, free].T@residual + matrix[:, free].T@column)
                response = np.linalg.lstsq(normal, rhs, rcond=None)[0]
                column = column+matrix[:, free]@response
            columns.append(column)
        penalty = np.sqrt(self.lam)*(theta[self.geometry]-self.prior[self.geometry])/SCALE[self.geometry]
        jacobian = np.vstack((np.column_stack(columns), np.sqrt(self.lam)*np.eye(len(self.geometry))))
        result = (theta, np.r_[residual, penalty], jacobian)
        self._cached_q = np.array(coordinates, copy=True)
        self._cached_projection = result
        return result

    def solve(self, start, method='projected', max_nfev=600):
        start_time = time.perf_counter()
        indices = self.active if method == 'joint' else self.geometry
        q = np.clip(np.asarray(start)[indices], self.lower[indices]+1e-9,
                    self.upper[indices]-1e-9)/SCALE[indices]
        if method == 'joint':
            fun = lambda z: self.residual(self.expand(z))
            jac = self.joint_jacobian
        else:
            fun = lambda z: self.projected(z)[1]
            jac = lambda z: self.projected(z)[2]
        answer = least_squares(fun, q, jac=jac, bounds=(self.lower[indices]/SCALE[indices],
                              self.upper[indices]/SCALE[indices]),
                              xtol=1e-10, ftol=1e-10, gtol=1e-8, max_nfev=max_nfev)
        theta = self.expand(answer.x) if method == 'joint' else self.projected(answer.x)[0]
        residual = self.residual(theta)
        return dict(theta=theta.tolist(), objective=float(residual@residual),
                    data_SSE=float(residual[:len(self.y)]@residual[:len(self.y)]),
                    success=bool(answer.success), status=int(answer.status),
                    optimality=float(answer.optimality), nfev=int(answer.nfev),
                    elapsed_s=time.perf_counter()-start_time, method=method)

    def global_search(self, seed, maxiter=100):
        bounds=list(zip(self.lower[self.geometry]/SCALE[self.geometry],
                        self.upper[self.geometry]/SCALE[self.geometry]))
        start_time=time.perf_counter()
        def objective(q):
            r=self.projected(q)[1]
            return float(r@r)
        search=differential_evolution(objective,bounds,seed=seed,popsize=10,
                                      maxiter=maxiter,tol=1e-8,atol=1e-10,polish=False)
        theta=self.projected(search.x)[0]
        result=self.solve(theta)
        result.update(method='global_projected',global_evaluations=int(search.nfev),
                      global_budget_converged=bool(search.success),
                      elapsed_s=time.perf_counter()-start_time)
        return result
