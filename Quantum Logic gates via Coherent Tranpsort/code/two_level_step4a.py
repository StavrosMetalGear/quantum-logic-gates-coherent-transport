import os
import numpy as np
import matplotlib.pyplot as plt

def S_matrix(u: float) -> np.ndarray:
    # Global phase omitted (doesn't affect probabilities)
    c = np.cos(u / 2.0)
    s = np.sin(u / 2.0)
    return np.array([[c, 1j * s],
                     [1j * s, c]], dtype=complex)

def main():
    u_vals = np.linspace(0.0, 2.0 * np.pi, 600)
    psi_in = np.array([1.0, 0.0], dtype=complex)  # |0>

    P0 = np.zeros_like(u_vals, dtype=float)
    P1 = np.zeros_like(u_vals, dtype=float)

    for i, u in enumerate(u_vals):
        psi_out = S_matrix(u) @ psi_in
        P0[i] = np.abs(psi_out[0])**2
        P1[i] = np.abs(psi_out[1])**2

    os.makedirs("figures", exist_ok=True)

    plt.figure()
    plt.plot(u_vals, P0, label=r"$P_0$")
    plt.plot(u_vals, P1, label=r"$P_1$")
    plt.xlabel(r"$u$")
    plt.ylabel("Probability")
    plt.xlim(0, 2*np.pi)
    plt.ylim(0, 1)
    plt.legend()
    plt.tight_layout()
    plt.savefig("figures/P0P1_vs_u.png", dpi=300)
    plt.show()
    print("Saved: figures/P0P1_vs_u.png")

if __name__ == "__main__":
    main()
