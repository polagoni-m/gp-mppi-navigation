# GP-MPPI Navigation in Unknown Cluttered Environments

[![CI](https://github.com/polagoni-m/gp-mppi-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/gp-mppi-navigation/actions/workflows/ci.yml)

> A solo implementation of **Gaussian Process-guided Model Predictive Path Integral** control for navigation through unknown obstacle fields. A Gaussian Process occupancy map, learned online from 2D LiDAR, supplies the collision cost that MPPI plans against, so the robot navigates without a prior map.

**Course:** EECE 5550 — Mobile Robotics (Spring 2025, Northeastern University)
**Author:** Mayank Goud Polagoni *(solo project)*

Based on the algorithm proposed by Mohamed et al., *"GP-MPPI: A Gaussian Process Guided Model Predictive Path Integral Controller for Unknown Cluttered Environments"* (2023).

---

## What problem does this solve?

Vanilla MPPI is a powerful sampling-based motion planner — it generates thousands of candidate trajectories at each timestep, scores them with a cost function, and takes a weighted average to produce the next control. It works beautifully in open environments.

**It fails in cluttered environments**, especially around concave obstacles and narrow passages, because its limited planning horizon can't see around corners. The robot gets stuck in local minima — repeatedly trying to push directly toward the goal even when that path is blocked.

**GP-MPPI** removes the need for a prior map. Each LiDAR scan adds free and occupied points to a Gaussian Process occupancy model (scikit-learn's full `GaussianProcessRegressor`, RBF + white-noise kernel, trained on a FIFO buffer of at most 750 points with 20% subsampling per scan). MPPI then scores every sampled trajectory by the GP's predicted **mean** occupancy along it, plus goal, heading and control-effort terms. The GP also returns a standard deviation, but the planner's cost uses only the mean.

The vanilla MPPI baseline (`main_mppi.py`, and the MPPI arm of `comparison_script.py`) checks collisions against the **ground-truth obstacle map** (an oracle, with a 0.1 m safety margin). GP-MPPI only knows what its LiDAR has seen.

---

## Architecture

```
                ┌───────────────────────────────────────────────────┐
                │                  TurtleBot Robot                   │
                │            (differential-drive model)             │
                └───────────────────────────┬───────────────────────┘
                                            │
                ┌───────────────────────────▼───────────────────────┐
                │              2D LiDAR Sensor (sensor.py)          │
                └───────────────────────────┬───────────────────────┘
                                            │ scan
                ┌───────────────────────────▼───────────────────────┐
                │            GP Occupancy Mapper                    │
                │   (gp_mapper.py, sklearn GaussianProcessRegressor)│
                │   → mean occupancy μ(x) (std also available)      │
                └───────────────────────────┬───────────────────────┘
                                            │ μ
                ┌───────────────────────────▼───────────────────────┐
                │  Trajectory cost: Σ μ along rollout + goal,       │
                │  heading and control-effort terms                 │
                └───────────────────────────┬───────────────────────┘
                                            ▼
                ┌───────────────────────────────────────────────────┐
                │  GP-MPPI Planner  (main_gpmppi.py)                │
                │   → samples K trajectories, weights by cost,      │
                │     picks next u via softmax-weighted average     │
                └───────────────────────────────────────────────────┘
```

---

## Highlights

| Metric | Value |
|---|---|
| Method | Gaussian Process-guided MPPI |
| Sensor | 2D LiDAR |
| Occupancy model | Full GP regression (scikit-learn), ≤750 training points |
| Number of evaluation environments | 3 maps (varying clutter density) |
| Solo project | ✓ |
| Reference paper | Mohamed et al., 2023 |

---

## Repository layout

```
gp-mppi-navigation/
├── scripts/
│   ├── main_gpmppi.py        # GP-MPPI main run (entry point for GP-MPPI)
│   ├── main_mppi.py          # Vanilla MPPI baseline (ground-truth map)
│   ├── mppi_planner.py       # Core MPPI sampling and weighting logic
│   ├── gp_mapper.py          # GP occupancy mapper (mean + std prediction)
│   ├── environment.py        # Map definitions and obstacle layouts
│   ├── robot.py              # TurtleBot kinematic model
│   ├── sensor.py             # 2D LiDAR simulation
│   ├── visualization.py      # Trajectory animation + static plot rendering
│   └── comparison_script.py  # Side-by-side GP-MPPI vs MPPI evaluation
├── results/                  # Saved trajectory plots, animations, metrics
└── report/
    ├── Final_Report.pdf
    └── Mid-Way_Report.pdf
```

---

## Running the code

### Prerequisites

```bash
pip install numpy matplotlib torch scikit-learn pillow
```

### Run GP-MPPI

```bash
cd scripts
python main_gpmppi.py
```

Outputs: `gp_mppi_final_path.png` (trajectory) and `gp_mppi_animation.gif` (animation).

### Run vanilla MPPI baseline

```bash
python main_mppi.py
```

### Side-by-side comparison

```bash
python comparison_script.py
```

---

## Key parameters

| Parameter | Value | Notes |
|---|---|---|
| Time step `DT` | 0.1 s | Simulation timestep |
| Simulation steps | 600 | Max steps per run (400 in `main_mppi.py`) |
| Goal threshold | 0.3 m | Distance for goal-reach success (0.35 m in `comparison_script.py`) |
| MPPI rollouts (K) | 1000–1500 | Sampled trajectories per timestep |
| GP type | Full GP (`GaussianProcessRegressor`) | RBF + white-noise kernel; FIFO buffer of ≤750 points, 20% of each scan kept |

(Full parameter list in `main_gpmppi.py` and the report.)

---

## Results summary

GP-MPPI reaches the goal in all three environments while building its map online from LiDAR (final-path plots and animations in `results/`). In the single-trial comparison (`results/Tables/5. MPPI vs GP-MPPI.png`), both controllers reach the goal without collision. GP-MPPI, which does not have the ground-truth map, takes 406 steps vs 324, a 15.38 m path vs 13.72 m, and keeps a minimum obstacle clearance of 0.164 m vs 0.255 m for the oracle-map MPPI baseline. Average computation time per step is 3.70 s for GP-MPPI (0.98 s of it in the GP map update) vs 2.42 s for MPPI (`results/Tables/6`).

See `report/Final_Report.pdf` for the write-up and parameter tables.

---

## Tests

```bash
pip install -r requirements-dev.txt   # CPU-only PyTorch
pytest                                # run from the repository root
```

The suite runs on CPU in under a minute (no GPU or display needed).

- `tests/test_environment.py`: circle/rectangle/boundary collision checks and obstacle distances (hand-computed cases)
- `tests/test_robot.py`: the differential-drive model (Euler step, control clipping, heading wrap-around)
- `tests/test_sensor.py`: LiDAR ray casting and the free/occupied points passed to the GP
- `tests/test_gp_mapper.py`: GP fitting and prediction on known functions, uncertainty away from data, the training buffer and subsampling
- `tests/test_mppi.py`: noise sampling statistics, rollout shapes and dynamics consistency, exponential weighting (hand-computed weights, temperature limits, cost-offset invariance) and the warm-start shift
- `tests/test_costs.py`: goal, heading, control-effort, collision and GP-occupancy cost terms
- `tests/test_closed_loop.py`: MPPI and GP-MPPI driving to a goal in an empty map with a small sample budget (smoke test, not a reproduction of the reported results)

CI (GitHub Actions) runs `ruff` (error-level rules only) and `pytest` on Python 3.12.

---

## References

- Mohamed et al. (2023). *GP-MPPI: A Gaussian Process Guided Model Predictive Path Integral Controller for Unknown Cluttered Environments.*
- Williams et al. (2017). *Information Theoretic MPC for Model-Based Reinforcement Learning.*

---

## Author

**Mayank Goud Polagoni**
M.S. Robotics, Northeastern University
[mayankpolagoni.space](https://mayankpolagoni.space) · [linkedin.com/in/mayank-goud](https://linkedin.com/in/mayank-goud) · polagoni.m@northeastern.edu
