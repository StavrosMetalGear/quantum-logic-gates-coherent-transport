# Quantum Logic Gates via Coherent Transport (Bertoni et al., PRL 84, 5912 (2000))

This repository contains a lightweight numerical reproduction of key single-electron results from:
A. Bertoni et al., *Phys. Rev. Lett.* **84**, 5912 (2000).

## What is included
- Step 4A: 2-level effective gate model validation (`P0P1_vs_u.png`)
- Step 4B: 2D wavepacket propagation using an ADI Crank–Nicolson solver
- Window-length sweep to identify 50/50 splitter and NOT-like transfer settings

## Setup
```bash
pip install -r requirements.txt