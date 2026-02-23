import numpy as np

def smooth_window(y, y1, y2, s):
    return 0.5*(np.tanh((y - y1)/s) - np.tanh((y - y2)/s))

def double_well_potential(x, a=1.3, V0=5.0, beta=8.0, sig_b=0.6):
    # Quartic double well + Gaussian barrier
    return V0 * ((x**2 / a**2) - 1.0)**2 + beta * np.exp(-x**2 / (2.0*sig_b**2))

def build_V(x, y, y1, y2, *, beta_high=10.0, beta_low=0.05, s_edge=2.0, a=1.3, V0=5.0, sig_b=0.6):
    W = smooth_window(y, y1, y2, s_edge)
    beta_y = beta_high - (beta_high - beta_low)*W
    V = np.zeros((x.size, y.size), dtype=float)
    for j in range(y.size):
        V[:, j] = double_well_potential(x, a=a, V0=V0, beta=beta_y[j], sig_b=sig_b)
    return V

def complex_absorber(y, y_min, y_max, *, width=8.0, strength=5e-4):
    cap = np.zeros_like(y, dtype=float)
    maskL = y < (y_min + width)
    cap[maskL] = ((y_min + width - y[maskL]) / width)**2
    maskR = y > (y_max - width)
    cap[maskR] = ((y[maskR] - (y_max - width)) / width)**2
    return strength * cap