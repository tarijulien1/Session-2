import numpy as np
import matplotlib.pyplot as plt

L = 1.0
v = 1.0
nu = 0.01
lam = 1.0

def u_ex(s):
    return np.exp(-10.0 * (s - L/2.0)**2)

def ux_ex(s):
    return -20.0 * (s - L/2.0) * np.exp(-10.0 * (s - L/2.0)**2)

def uxx_ex(s):
    return (-20.0 + 400.0 * (s - L/2.0)**2) * np.exp(-10.0 * (s - L/2.0)**2)

def f_phys(s):
    return v * ux_ex(s) - nu * uxx_ex(s) + lam * u_ex(s)


def L2_norm(vec, dx):
    return np.sqrt(np.sum(vec**2) * dx)

def H1_seminorm(vec, dx):
    n = vec.size
    grad = np.zeros_like(vec)
    grad[1:-1] = (vec[2:] - vec[:-2]) / (2*dx)
    grad[0] = (vec[1] - vec[0]) / dx
    grad[-1] = (vec[-1] - vec[-2]) / dx
    return np.sqrt(np.sum(grad**2) * dx), grad


def solve_ADR_explicit(NX, CFL=0.4, tol=1e-8, max_steps=200000, plot_progress=False):
   
    x = np.linspace(0.0, L, NX)
    dx = x[1] - x[0]

    f_h = f_phys(x)

    u = u_ex(x).copy()

    u[0] = u_ex(0.0)

    # CFL condition (chap 10): dt <= CFL * min(dx/|v|, dx^2/(2*nu))
    if abs(v) > 1e-14:
        dt_adv = dx / abs(v)
    else:
        dt_adv = np.inf
    if nu > 0:
        dt_diff = dx**2 / (2.0 * nu)
    else:
        dt_diff = np.inf
    dt = CFL * min(dt_adv, dt_diff)
    dt = min(dt, 0.01)

    hist = []
    norm0 = None
    n = 0
    converged = False

    while n < max_steps:
        n += 1
        u_old = u.copy()

        
        ux = np.zeros_like(u)
        if v >= 0:
            ux[1:] = (u[1:] - u[:-1]) / dx
            ux[0] = ux[1]  
        else:
            ux[:-1] = (u[1:] - u[:-1]) / dx
            ux[-1] = ux[-2]

        u_ghost_R = u[-2]
        u_pad = np.concatenate(([u[0]], u, [u_ghost_R]))  
        uxx = np.zeros_like(u)
        uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        
        uxx[-1] = (u_ghost_R - 2*u[-1] + u[-2]) / dx**2
        uxx[0] = (u[2] - 2*u[1] + u[0]) / dx**2 if NX>2 else 0.0

        rhs = - v * ux + nu * uxx - lam * u + f_h
        u = u + dt * rhs

        u[0] = u_ex(0.0)                
        u[-1] = u[-2]

        diff = u - u_old
        norm_diff = L2_norm(diff, dx)
        norm_u = L2_norm(u_old, dx)
        norm_ratio = norm_diff / (norm_u + 1e-16)
        hist.append(norm_ratio)

        if norm0 is None:
            norm0 = norm_ratio if norm_ratio>0 else 1.0

        if n % 5000 == 0 and plot_progress:
            print(f"iter {n}, rel change {norm_ratio:.3e}, dt={dt:.3e}")

        if norm_ratio < tol:
            converged = True
            break

    info = {
        'NX': NX, 'dx': dx, 'dt': dt, 'steps': n, 'converged': converged
    }
    return x, u, hist, f_h, info


NX_fixed = 100
x100, u100, hist100, f100, info100 = solve_ADR_explicit(NX_fixed, CFL=0.4, tol=1e-9, max_steps=200000, plot_progress=True)
print("Info run NX=100:", info100)

plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.plot(x100, u_ex(x100), label='u_exact (manufactured)')
plt.plot(x100, u100, '--', label='u_num steady')
plt.title(f'Solution steady NX={NX_fixed}')
plt.xlabel('s'); plt.ylabel('u(s)'); plt.legend(); plt.grid(True)

plt.subplot(1,2,2)
hist_arr = np.array(hist100)
plt.semilogy(np.arange(1, hist_arr.size+1), hist_arr / (hist_arr[0] if hist_arr.size else 1.0))
plt.title('Convergence temporelle (||u^{n+1}-u^n||/||u^0||) - NX=100')
plt.xlabel('time step'); plt.ylabel('normalized L2 change'); plt.grid(True)
plt.tight_layout()
plt.show()

dx100 = x100[1]-x100[0]
err_vec = u100 - u_ex(x100)
L2_err_100 = L2_norm(err_vec, dx100)
H1_semi_100, _ = H1_seminorm(u100 - u_ex(x100), dx100)
print(f"NX={NX_fixed}: L2 error = {L2_err_100:.6e}, H1 semi-norm = {H1_semi_100:.6e}")


N_list = [3, 7, 15, 31, 63]  
L2_errors = []
H1_errors = []
hs = []
steps_info = []

for NX in N_list:
    x, u_num, hist, f_h, info = solve_ADR_explicit(NX, CFL=0.35, tol=1e-8, max_steps=200000, plot_progress=False)
    dx = x[1]-x[0]
    hs.append(dx)
    err = u_num - u_ex(x)
    L2_e = L2_norm(err, dx)
    H1_semi, _ = H1_seminorm(err, dx)
    L2_errors.append(L2_e)
    H1_errors.append(H1_semi)
    steps_info.append(info)
    print(f"NX={NX:3d}, dx={dx:.3e}, steps={info['steps']}, conv={info['converged']}, L2={L2_e:.3e}, H1={H1_semi:.3e}")

fig = plt.figure(figsize=(12,5))

ax1 = fig.add_subplot(1,3,1)
x_fin, u_fin, _, _, info_fin = solve_ADR_explicit(N_list[-1], CFL=0.35, tol=1e-8, max_steps=200000)
ax1.plot(x_fin, u_ex(x_fin), label='u_exact')
ax1.plot(x_fin, u_fin, '--', label=f'u_num NX={N_list[-1]}')
ax1.set_title('Ex.: exact vs numeric (finest mesh)')
ax1.set_xlabel('s'); ax1.set_ylabel('u'); ax1.legend(); ax1.grid(True)

ax2 = fig.add_subplot(1,3,2)
ax2.loglog(hs, L2_errors, 'o-', label='L2 error')
ax2.set_xlabel('h'); ax2.set_ylabel('L2 error')
ax2.set_title('L2 error vs h (log-log)')
ax2.grid(True, which='both')

ax3 = fig.add_subplot(1,3,3)
ax3.loglog(hs, H1_errors, 'o-', label='H1 semi-norm')
ax3.set_xlabel('h'); ax3.set_ylabel('H1 semi-norm')
ax3.set_title('H1 semi-norm error vs h (log-log)')
ax3.grid(True, which='both')

plt.tight_layout()
plt.show()

logh = np.log(hs)
logL2 = np.log(L2_errors)
logH1 = np.log(H1_errors)
if len(hs) >= 2:
    slope_L2 = np.polyfit(logh, logL2, 1)[0]
    slope_H1 = np.polyfit(logh, logH1, 1)[0]
    print(f"Estimated convergence orders: L2 ~ h^{slope_L2:.2f}, H1 ~ h^{slope_H1:.2f}")

