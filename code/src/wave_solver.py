"""Centred second differences and common integrators for every grid test."""
import numpy as np

METHODS = ("Leapfrog", "RK4")

def evolve(method, u0, v0, dx, dt, steps, speed=1., periodic=False, observe=None,
           edge_q=None, forcing=None):
    u, v = u0.copy(), v0.copy()
    scale = (speed/dx)**2
    def acceleration(z, time):
        if edge_q is not None:
            if periodic:
                flux = edge_q*(np.roll(z,-1)-z)/dx
                a = (flux-np.roll(flux,1))/dx
            else:
                flux = edge_q*np.diff(z)/dx
                a = np.zeros_like(z)
                a[1:-1] = np.diff(flux)/dx
        elif periodic:
            a = scale*(np.roll(z, 1) - 2*z + np.roll(z, -1))
        else:
            assert z[0] == z[-1] == 0
            a = np.zeros_like(z)
            a[1:-1] = scale*(z[:-2]-2*z[1:-1]+z[2:])
        if forcing is not None:
            a = a + forcing(time)
        return a
    previous = u
    for j in range(steps):
        a = acceleration(u,j*dt)
        if method == "Leapfrog":
            nxt = u+dt*v+0.5*dt**2*a if j == 0 else 2*u-previous+dt**2*a
            previous, u = u, nxt
            # LF has a natural half-step velocity. Never return the unchanged v0.
            v = (u-previous)/dt
        elif method == "RK4":
            vb = v+dt*a/2
            ab = acceleration(u+dt*v/2,(j+.5)*dt)
            vc = v+dt*ab/2
            ac = acceleration(u+dt*vb/2,(j+.5)*dt)
            vd = v+dt*ac
            ad = acceleration(u+dt*vc,(j+1)*dt)
            u, v = u+dt*(v+2*vb+2*vc+vd)/6, v+dt*(a+2*ab+2*ac+ad)/6
        else:
            raise ValueError(method)
        if observe is not None:
            observe(j+1,u,v,previous)
    return u,v
