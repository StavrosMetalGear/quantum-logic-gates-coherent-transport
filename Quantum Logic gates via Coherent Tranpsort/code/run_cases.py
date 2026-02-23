import os
import numpy as np
import matplotlib.pyplot as plt

from config import *
from potential import build_V, complex_absorber
from adi_cn import adi_cn_step
from observables import gaussian_wavepacket, normalize, populations_lr_split, y_center_of_mass

def save_density(psi, x, y, fname, title=""):
    plt.figure()
    plt.imshow(np.abs(psi)**2, origin="lower",
               extent=[y.min(), y.max(), x.min(), x.max()],
               aspect="auto")
    plt.xlabel("y"); plt.ylabel("x")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, dpi=250)
    plt.close()

def run_and_save_case(LW, label, *, snap_targets=(35.0, 55.0)):
    os.makedirs("figures", exist_ok=True)

    # Grid
    x = np.linspace(-LX, LX, NX)
    y = np.linspace(0.0, LY, NY)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing="ij")

    y2 = Y1 + LW
    V = build_V(x, y, Y1, y2, beta_high=BETA_HIGH, beta_low=BETA_LOW, s_edge=S_EDGE, a=A_WELL, V0=V0, sig_b=SIG_B)
    cap_y = complex_absorber(y, 0.0, LY, width=CAP_WIDTH, strength=CAP_STRENGTH)
    V_eff = V.astype(complex) - 1j * cap_y[np.newaxis, :]

    psi = gaussian_wavepacket(X, Y, x0=+A_WELL, y0=Y0, sigx=SIGX, sigy=SIGY, k0=K0)
    psi = normalize(psi, dx, dy)
    psi0 = psi.copy()

    got_before = False
    got_inside = False
    target_before, target_inside = snap_targets

    for n in range(MAX_STEPS):
        psi = adi_cn_step(psi, V_eff, dx, dy, DT, hbar=HBAR, m=MASS)
        ymean, total = y_center_of_mass(psi, y, dx, dy)

        if (not got_before) and (ymean >= target_before):
            save_density(psi, x, y, f"figures/{label}_before.png", f"{label}: before window (y_mean={ymean:.1f})")
            got_before = True

        if (not got_inside) and (ymean >= target_inside):
            save_density(psi, x, y, f"figures/{label}_inside.png", f"{label}: inside window (y_mean={ymean:.1f})")
            got_inside = True

        if ymean > (y2 + EXIT_MARGIN):
            break

    save_density(psi, x, y, f"figures/{label}_after.png", f"{label}: after window (y_mean={ymean:.1f})")

    P0, P1 = populations_lr_split(psi, X, dx, dy)
    ymean, total = y_center_of_mass(psi, y, dx, dy)
    return dict(LW=LW, P0=P0, P1=P1, ymean=ymean, total=total, steps=n)

def main():
    res_split = run_and_save_case(20, "splitter_LW20")
    print("Splitter:", res_split)

    res_not = run_and_save_case(34, "notlike_LW34")
    print("NOT-like:", res_not)

if __name__ == "__main__":
    main()
