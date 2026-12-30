# Rotated Surface Code QEC & Exact Edmonds Blossom MWPM

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-2563eb?style=flat-square)](https://psreek-ai.github.io/surface-code-mwpm/)
[![C++17](https://img.shields.io/badge/C%2B%2B-17_%2B_OpenMP-00599C?style=flat-square)](surface_code.cpp)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero-059669?style=flat-square)](surface_code.cpp)
[![License: MIT](https://img.shields.io/badge/License-MIT-f59e0b?style=flat-square)](LICENSE)

A **zero-dependency C++17 + OpenMP** rotated planar surface code Quantum Error Correction (QEC) simulator and **exact general-graph Minimum-Weight Perfect Matching (MWPM)** decoder implementing **Edmonds' primal-dual weighted Blossom algorithm** from scratch — accompanied by an interactive browser visualizer on GitHub Pages.

**[Launch Interactive Surface Code Decoder &rarr; https://psreek-ai.github.io/surface-code-mwpm/](https://psreek-ai.github.io/surface-code-mwpm/)**

![Rotated Surface Code Threshold Curve and d=7 MWPM Decoding](assets/threshold_curve.png)

---

## Key Features

- **Rotated Planar Surface Codes (`d = 3, 5, 7, 9, 11`)**: `d²` data qubits on a `d × d` lattice, `(d² − 1) / 2` Z-stabilizers (weight-4 interior plaquettes + weight-2 smooth top/bottom boundary plaquettes) detecting `X` errors, and open rough left/right `X`-boundaries supporting horizontal logical `X_L` chains of weight `d`.
- **Exact General-Graph MWPM from Scratch**: Pure C++17 `O(V³)` Edmonds' primal-dual weighted Blossom solver (`qec::BlossomMWPM`) with exact integer slack arithmetic and zero external libraries (no Blossom V, NetworkX, or PyMatching bindings).
- **Exact Mirrored Boundary-Twin Reduction**: For `k` active Z-syndrome defects, constructs the exact `2k`-vertex matching graph pairing each defect `i` to a mirrored boundary twin `i'` at edge weight `dist_boundary(i)` (computed by multi-source BFS to the nearest rough boundary), with all boundary twins mutually connected at weight `0` and defect pairs weighted by exact interior shortest-path distance.
- **Built-in Mathematical Self-Verification**:
  - **200 / 200** random weighted graphs (`n = 6, 8, 10`) verified against exact `O(n · 2^n)` bitmask dynamic programming (`0` discrepancies).
  - **60 / 60** sparse mirrored boundary-twin graphs (`n = 6..12`) verified against exact bitmask DP (`0` discrepancies).
  - **100.00% exhaustive recovery** for all error patterns of weight `t ≤ ⌊(d − 1) / 2⌋` on `d = 3` (9 cases), `d = 5` (325 cases), and `d = 7` (19,649 cases), plus 2,000 random max-weight cases each on `d = 9` (`t = 4`) and `d = 11` (`t = 5`).
- **Interactive Web App (`index.html`)**: Click individual data qubits to toggle `X` errors, inject random i.i.d. noise, watch Z-stabilizer plaquettes light up live, run an exact JavaScript port of the Edmonds Blossom MWPM decoder, inspect degenerate stabilizer-equivalent recovery, and explore the verified C++ Monte Carlo threshold curves.

---

## Verified Console Output

Compiled with `g++ -O3 -std=c++17 -fopenmp -Wall -Wextra -march=native` and executed for **20,000 shots per `(d, p)`** (700,000 total exact Blossom MWPM decodings across 4 OpenMP threads in **3.15 seconds**):

```text
=======================================================================
  Rotated Surface Code QEC Simulator & Exact Edmonds Blossom MWPM
  C++17 | Zero External Dependencies | OpenMP (4 threads)
=======================================================================

[1/3] Running Mathematical Self-Verification Suite...
  [PASS] Exact Blossom MWPM vs Bitmask DP (200 random weighted graphs, n=6,8,10): 0 discrepancies
  [PASS] Boundary-Twin Reduction vs Bitmask DP (60 sparse graphs, n=6..12): 0 discrepancies
  [PASS] Distance d=3 (t <= 1 errors, exhaustive, 9 cases): 0 failures (100.00% recovery)
  [PASS] Distance d=5 (t <= 2 errors, exhaustive, 325 cases): 0 failures (100.00% recovery)
  [PASS] Distance d=7 (t <= 3 errors, exhaustive, 19649 cases): 0 failures (100.00% recovery)
  [PASS] Distance d=9 (t <= 4 errors, random, 2000 cases): 0 failures (100.00% recovery)
  [PASS] Distance d=11 (t <= 5 errors, random, 2000 cases): 0 failures (100.00% recovery)

[2/3] Running Monte Carlo Code-Capacity Threshold Sweep (20000 shots per (d, p))...

  p \ d         d=3 (9q)     d=5 (25q)     d=7 (49q)     d=9 (81q)   d=11 (121q)
  ------------------------------------------------------------------------------
  0.040           0.0253        0.0132        0.0073        0.0041        0.0026
  0.060           0.0506        0.0406        0.0288        0.0238        0.0159
  0.080           0.0861        0.0766        0.0694        0.0641        0.0541
  0.095           0.1065        0.1074        0.1112        0.1112        0.1111
  0.103           0.1258        0.1335        0.1349        0.1398        0.1434
  0.115           0.1434        0.1665        0.1706        0.1918        0.1967
  0.130           0.1792        0.2021        0.2216        0.2461        0.2629

[3/3] Threshold Analysis & Export
  Pairwise crossings: d=(5,7) -> 0.0898 | d=(7,9) -> 0.0950 | d=(9,11) -> 0.0952
  Estimated threshold p_th = 9.3321% (literature MWPM code-capacity p_th ≈ 10.3%)
  Total runtime: 3.15 s | Wrote: threshold_results.json
```

Below threshold (`p = 4.0%`), increasing distance from `d = 3` to `d = 11` suppresses the logical error rate by nearly an order of magnitude (`2.53% → 0.26%`). Above threshold (`p = 13.0%`), increasing distance degrades logical fidelity (`17.92% → 26.29%`).

---

## Noise Model Caveats: Code-Capacity vs. Circuit-Level Noise

To avoid conflating ideal theoretical benchmarks with hardware fault-tolerance requirements, note the exact noise model simulated here:

| Noise Model | What Fails | Decoding Graph | MWPM Threshold `p_th` |
| :--- | :--- | :--- | :--- |
| **Code-Capacity (this repo)** | Independent i.i.d. data-qubit `X` errors; ideal syndrome extraction | 2D spatial lattice | **~10.3% asymptotic** (`~9.5%` finite-`d` rotated crossing; ~10.9% optimal ML) |
| **Phenomenological** | Data-qubit errors + noisy stabilizer readouts | 3D `(2+1)D` spacetime lattice | ~2.9% |
| **Circuit-Level Depolarizing** | Noisy 2-qubit CNOT/CZ gates, prep, measurement, idling, hook errors | Weighted 3D detector graph with diagonal hook edges | ~0.5% – 1.0% |

**Why finite rotated patches (`d = 5..11`) cross near `~9.5%` rather than `10.31%`:**
Although the bulk decoding graph of the rotated surface code is a 45°-rotated 2D square lattice (sharing the same `d → ∞` percolation / random-bond Ising threshold `p_th ≈ 10.31%` as the unrotated toric/planar code), open rough boundaries on the rotated lattice admit exponentially many (`~2^{d-1}`) diagonal minimum-weight logical operators of weight `d` (versus `d` straight chains on the unrotated lattice). This boundary entropy shifts finite-size crossings downward at small `d`, converging monotonically upward toward `10.31%` as `d → ∞`.

---

## Build & Run

```bash
# 1. Compile the zero-dependency C++17 + OpenMP simulator
make build

# 2. Run self-verification + 20,000-shot Monte Carlo threshold sweep
make run
# Or customize shot count:
# ./surface_code --shots 50000 --out threshold_results.json

# 3. Regenerate publication-quality threshold & d=7 lattice figure (requires Python + matplotlib)
make plot

# 4. Clean compiled binary
make clean
```

---

## Repository Structure

```text
├── surface_code.cpp        # Pure C++17 + OpenMP rotated surface code & exact Edmonds Blossom MWPM
├── threshold_results.json  # Verified 20,000-shot Monte Carlo dataset & d=7 showcase snapshot
├── plot_threshold.py       # Publication-quality matplotlib script -> assets/threshold_curve.png
├── assets/
│   └── threshold_curve.png # Threshold sweep (log scale) + d=7 rotated lattice MWPM recovery diagram
├── index.html              # Standalone interactive GitHub Pages visualizer (exact JS Blossom MWPM)
├── Makefile                # Build, run, plot, and clean targets
├── .gitignore              # Ignores compiled binaries and temporary caches
└── LICENSE                 # MIT License (Copyright (c) 2026 psreek-ai)
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
