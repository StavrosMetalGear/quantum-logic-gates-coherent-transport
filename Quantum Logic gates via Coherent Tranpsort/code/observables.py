import numpy as np

def gaussian_wavepacket(X, Y, *, x0, y0, sigx, sigy, k0):
    env = np.exp(-0.5*((X-x0)/sigx)**2 - 0.5*((Y-y0)/sigy)**2)
    phase = np.exp(1j * k0 * (Y - y0))
    return env * phase

def normalize(psi, dx, dy):
    norm = np.sqrt(np.sum(np.abs(psi)**2) * dx * dy)
    return psi / norm

def populations_lr_split(psi, X, dx, dy):
    # Simple wire-region proxy: x>0 and x<0
    mask0 = X > 0.0
    mask1 = X < 0.0
    P0 = np.sum(np.abs(psi[mask0])**2) * dx * dy
    P1 = np.sum(np.abs(psi[mask1])**2) * dx * dy
    return P0, P1

def y_center_of_mass(psi, y, dx, dy):
    rho = np.abs(psi)**2
    total = np.sum(rho) * dx * dy
    y_mean = np.sum(rho * y[np.newaxis, :]) * dx * dy / total
    return y_mean, total
