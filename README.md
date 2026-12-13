# GP-MPPI Navigation in Unknown Cluttered Environments

[![CI](https://github.com/polagoni-m/gp-mppi-navigation/actions/workflows/ci.yml/badge.svg)](https://github.com/polagoni-m/gp-mppi-navigation/actions/workflows/ci.yml)

> A solo implementation of **Gaussian Process-guided Model Predictive Path Integral** control for navigation through unknown obstacle fields. A full GP occupancy model with a 750-point online buffer, learned from LiDAR, supplies MPPI's collision cost. Using GP uncertainty to pick subgoals that help MPPI escape local-minima traps is proposed but not implemented in this code.

**Course:** EECE 5550 — Mobile Robotics (Spring 2025, Northeastern University)
**Author:** Mayank Goud Polagoni *(solo project)*

Based on the algorithm proposed by Mohamed et al., *"GP-MPPI: A Gaussian Process Guided Model Predictive Path Integral Controller for Unknown Cluttered Environments"* (2023).

---

## What problem does this solve?

Vanilla MPPI is a powerful sampling-based motion planner — it generates thousands of candidate trajectories at each timestep, scores them with a cost function, and takes a weighted average to produce the next control. It works beautifully in open environments.

**It fails in cluttered environments**, especially around concave obstacles and narrow passages, because its limited planning horizon can't see around corners. The robot gets stuck in local minima — repeatedly trying to push directly toward the goal even when that path is blocked.

**GP-MPPI addresses this** by adding a learned Gaussian Process map of the environment's occupancy: a full GP (scikit-learn `GaussianProcessRegressor`) trained on a 750-point online buffer of LiDAR points. The GP gives *both* an occupancy estimate *and* an uncertainty estimate; the MPPI cost in this code uses the occupancy mean. Turning high-uncertainty regions into **subgoals**, so the planner explores there instead of fixating on an unreachable goal, is proposed but not implemented in this code.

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
                │  GP Occupancy Mapper (full GP, 750-pt buffer)     │
                │              (gp_mapper.py)                       │
                │   → mean μ(x) + variance σ²(x) over the map       │
                └─────┬───────────────────────┬─────────────────────┘
                      │ μ                     │ σ²
                      ▼                       ▼
                ┌──────────────┐    ┌──────────────────────┐
                │  Cost map    │    │  Uncertainty subgoals│
                │  (occupancy) │    │  (not implemented)   │
                └──────┬───────┘    └──────────┬───────────┘
                       │                       │
                       └───────┬───────────────┘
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
| Number of evaluation environments | 3 maps (varying clutter density) |
| Solo project | ✓ |
| Reference paper | Mohamed et al., 2023 |

---

## Repository layout

```
gp-mppi-navigation/
├── scripts/
│   ├── main_gpmppi.py        # GP-MPPI main run (entry point for GP-MPPI)
│   ├── main_mppi.py          # Vanilla MPPI baseline
│   ├── mppi_planner.py       # Core MPPI sampling and weighting logic
│   ├── gp_mapper.py          # Full GP occupancy + uncertainty mapper (750-point buffer)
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
| Simulation steps | 600 | Max steps per run |
| Goal threshold | 0.3 m | Distance for goal-reach success |
| MPPI rollouts (K) | 1000+ | Sampled trajectories per timestep |
| GP type | Full GP, 750-point online buffer | scikit-learn `GaussianProcessRegressor`; a sparse GP with inducing points is future work |

(Full parameter list in `main_gpmppi.py` and the report.)

---

## Results summary

In the report's runs, baseline MPPI sometimes stalled in local minima in the maze-like environment. In the logged head-to-head trial (report Table 5) both controllers reached the goal without collision; the trade-off: GP-MPPI took slightly longer paths (e.g., 15.4 m vs 13.7 m on one trial) and slightly lower minimum obstacle clearance (0.16 m vs 0.26 m on the same trial), reflecting that it explores more aggressively to escape traps.

See `report/Final_Report.pdf` for the full quantitative comparison across all three environments and a detailed cost-shaping breakdown.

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
