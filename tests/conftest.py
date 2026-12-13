"""Shared test setup: headless matplotlib, seeded RNGs and a batched dynamics wrapper."""

import os

os.environ.setdefault("MPLBACKEND", "Agg")
# Small problems: one BLAS/OpenMP thread avoids oversubscribing CPU-limited CI
# runners (the GP fit was ~70x slower with 12 threads on a 4-CPU quota).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from robot import TurtleBot  # noqa: E402

# The planner works on many tiny tensors; extra intra-op threads only add overhead
# (and oversubscribe CPU-limited CI runners). This does not change any results.
torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _seed_everything():
    np.random.seed(0)
    torch.manual_seed(0)


def batched_dynamics(robot):
    """Same per-sample wrapper the main scripts pass to MPPI (TurtleBot.dynamics row by row)."""

    def step(state_tensor, control_tensor, dt):
        s = state_tensor.cpu().numpy()
        u = control_tensor.cpu().numpy()
        nxt = np.array([robot.dynamics(s[i], u[i], dt) for i in range(s.shape[0])])
        return torch.tensor(nxt, dtype=torch.float32, device=state_tensor.device)

    return step


@pytest.fixture
def robot():
    return TurtleBot()


@pytest.fixture
def dynamics(robot):
    return batched_dynamics(robot)
