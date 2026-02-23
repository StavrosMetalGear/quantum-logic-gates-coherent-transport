# Centralized parameters for the simulations

import numpy as np

# Units (dimensionless for this project)
HBAR = 1.0
MASS = 1.0

# Spatial domain and grid (fast default; increase for nicer figures)
LX = 6.0
LY = 120.0
NX = 120
NY = 300

# Time step (smaller is more accurate, slower)
DT = 0.02

# Window start
Y1 = 45.0

# Potential parameters
A_WELL = 1.3        # well separation (x ~ ±a)
V0 = 5.0
SIG_B = 0.6
BETA_HIGH = 10.0
BETA_LOW = 0.05
S_EDGE = 2.0

# Absorbing boundary (CAP)
CAP_WIDTH = 8.0
CAP_STRENGTH = 5e-4

# Wavepacket parameters
Y0 = 20.0
SIGX = 0.5
SIGY = 4.0
K0 = 0.4            # injection momentum (slower => more interaction time)

# Exit criterion
EXIT_MARGIN = 15.0
MAX_STEPS = 8000

# Sweep list for LW
LW_LIST = [8, 12, 16, 20, 24, 28, 32, 34, 36, 40]
