import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

L = 1.0
V = 1.0
K = 0.1
lam = 1.0

def u_ex(x):
    return np.exp(-20*(x-0.5)**2)

def ux_ex(x):
    return -40*(x-0.5)*np.exp(-20*(x-0.5)**2)

def uxx_ex(x):
    return (-40 + 1600*(x-0.5)**2) * np.exp(-20*(x-0.5)**2)

def f_ex(x):
    return V*ux_ex(x) - K*uxx_ex(x) + lam*u_ex(x)

def solve_ADRS(NX, tol=1e-8, max_steps=200000):
    x  = np.linspace(0, L, NX)
    dx = x[1]-x[0]
    dt = dx**2/(V*dx + 4*K + dx**2)   

    u  = np.zeros_like(x)            
    f  = f_ex(x)
    res_hist = []
    for n in range(max_steps):
        u_old = u.copy()
        rhs   = np.zeros_like(u)
        for j in range(1,NX-1):
            xnu = K + 0.5*dx*abs(V)
            ux  = (u[j+1]-u[j-1])/(2*dx)
            uxx = (u[j-1]-2*u[j]+u[j+1])/dx**2
            rhs[j] = dt * (-V*ux + xnu*uxx - lam*u[j] + f[j])
        u[1:-1] += rhs[1:-1]
        res = np.linalg.norm(u-u_old,2)*np.sqrt(dx)
        if n==0: res0=res
        res_hist.append(res/res0)
        if res/res0 < tol: break
    return x, u

N_list = [5,9,17,33,65]
L2_err, H1_err, H2_semi, hs = [], [], [], []

for NX in N_list:
    x,u_num = solve_ADRS(NX)
    dx = x[1]-x[0]
    u_exact = u_ex(x)

    e = u_num - u_exact
    L2  = np.sqrt(np.sum(e**2)*dx)

    grad_num = np.gradient(u_num, dx)
    grad_ex  = ux_ex(x)
    H1  = np.sqrt(L2**2 + np.sum((grad_num - grad_ex)**2)*dx)

    H2  = np.sqrt(np.sum(uxx_ex(x)**2)*dx)

    L2_err.append(L2)
    H1_err.append(H1)
    H2_semi.append(H2)
    hs.append(dx)

hs = np.array(hs)
L2_err = np.array(L2_err)
H2_semi = np.array(H2_semi)
Y = np.log(L2_err / H2_semi)
X = np.log(hs)

def model_logh(h, logC, k):
    return logC + k * np.log(h)

popt, _ = curve_fit(lambda h, logC, k: logC + k*np.log(h), hs, np.log(L2_err/H2_semi))
logC_opt, k_opt = popt
C_opt = np.exp(logC_opt)

print(f"Paramètres optimaux : C = {C_opt:.3e}, k = {k_opt:.2f}")

plt.figure(figsize=(7,5))
plt.loglog(hs, L2_err/H2_semi, 'o-', label=r'$||u-u_h||_{0,2}/||u||_{2,2}$')
plt.loglog(hs, C_opt*hs**k_opt, '--', label=fr'$C h^{k_opt:.2f}$ (fit)')
plt.loglog(hs, C_opt*hs**(k_opt+1), ':', label=fr'$C h^{k_opt+1:.2f}$')
plt.xlabel('h'); plt.ylabel(r'Erreur normalisée')
plt.title('Identification des paramètres C, k')
plt.legend(); plt.grid(True,which='both')
plt.show()
