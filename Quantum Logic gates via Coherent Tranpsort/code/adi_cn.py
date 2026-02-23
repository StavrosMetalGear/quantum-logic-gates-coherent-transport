import numpy as np

def thomas_solve(a, b, c, d):
    """Tridiagonal solver (Thomas algorithm), complex dtype."""
    n = len(b)
    cp = np.empty(n-1, dtype=complex)
    dp = np.empty(n, dtype=complex)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n-1):
        denom = b[i] - a[i-1] * cp[i-1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i-1] * dp[i-1]) / denom

    dp[n-1] = (d[n-1] - a[n-2] * dp[n-2]) / (b[n-1] - a[n-2] * cp[n-2])

    x = np.empty(n, dtype=complex)
    x[-1] = dp[-1]
    for i in range(n-2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i+1]
    return x

def adi_cn_step(psi, V_eff, dx, dy, dt, *, hbar=1.0, m=1.0):
    """
    Peaceman–Rachford ADI Crank–Nicolson step for:
      iħ dψ/dt = [-(ħ²/2m)(∂xx+∂yy) + V_eff] ψ
    Potential split half/half across the two half-steps.
    """
    Nx, Ny = psi.shape
    psi = psi.astype(complex, copy=False)

    kx = (hbar**2) / (2.0*m*dx**2)
    ky = (hbar**2) / (2.0*m*dy**2)
    alpha = 1j * dt / (2.0*hbar)
    Vh = 0.5 * V_eff

    ax = (-alpha*kx) * np.ones(Nx-1, dtype=complex)
    cx = (-alpha*kx) * np.ones(Nx-1, dtype=complex)
    ay = (-alpha*ky) * np.ones(Ny-1, dtype=complex)
    cy = (-alpha*ky) * np.ones(Ny-1, dtype=complex)

    psi_star = np.zeros_like(psi, dtype=complex)

    # Half-step 1: implicit in x
    for j in range(1, Ny-1):
        rhs = psi[:, j].copy()
        Ay = -ky * (psi[:, j+1] - 2.0*psi[:, j] + psi[:, j-1])
        rhs = rhs - alpha*(Ay + Vh[:, j]*psi[:, j])
        b = 1.0 + alpha*(2.0*kx) + alpha*Vh[:, j]
        psi_star[1:-1, j] = thomas_solve(ax[1:-1], b[1:-1], cx[1:-1], rhs[1:-1])

    # Dirichlet boundaries
    psi_star[:, 0] = psi_star[:, -1] = 0.0
    psi_star[0, :] = psi_star[-1, :] = 0.0

    psi_next = np.zeros_like(psi, dtype=complex)

    # Half-step 2: implicit in y
    for i in range(1, Nx-1):
        rhs = psi_star[i, :].copy()
        Ax = -kx * (psi_star[i+1, :] - 2.0*psi_star[i, :] + psi_star[i-1, :])
        rhs = rhs - alpha*(Ax + Vh[i, :]*psi_star[i, :])
        b = 1.0 + alpha*(2.0*ky) + alpha*Vh[i, :]
        psi_next[i, 1:-1] = thomas_solve(ay[1:-1], b[1:-1], cy[1:-1], rhs[1:-1])

    psi_next[:, 0] = psi_next[:, -1] = 0.0
    psi_next[0, :] = psi_next[-1, :] = 0.0

    return psi_next
