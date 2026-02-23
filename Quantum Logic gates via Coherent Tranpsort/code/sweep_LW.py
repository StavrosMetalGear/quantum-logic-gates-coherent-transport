import os
import numpy as np
import matplotlib.pyplot as plt

from config import *
from potential import build_V, complex_absorber
from adi_cn import adi_cn_step
from observables import gaussian_wavepacket, normalize, populations_lr_split, y_center_of_mass

def run_case_until_exit(LW):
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

    for n in range(MAX_STEPS):
        psi = adi_cn_step(psi, V_eff, dx, dy, DT, hbar=HBAR, m=MASS)
        ymean, total = y_center_of_mass(psi, y, dx, dy)
        if ymean > (y2 + EXIT_MARGIN):
            break

    P0, P1 = populations_lr_split(psi, X, dx, dy)
    ymean, total = y_center_of_mass(psi, y, dx, dy)
    return LW, P0, P1, ymean, total, n

def main():
    os.makedirs("figures", exist_ok=True)

    results = []
    for LW in LW_LIST:
        out = run_case_until_exit(LW)
        results.append(out)
        print("FINAL:", out)

    LW_vals = np.array([r[0] for r in results], dtype=float)
    P1_vals = np.array([r[2] for r in results], dtype=float)

    plt.figure()
    plt.plot(LW_vals, P1_vals, marker="o")
    plt.xlabel(r"$L_W$")
    plt.ylabel(r"Final $P_1$")
    plt.title(r"$P_1$ vs $L_W$ sweep")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig("figures/P1vsLw.png", dpi=300)
    plt.show()
    print("Saved: figures/P1vsLw.png")

if __name__ == "__main__":
    main()
