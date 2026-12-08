# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for tools/physics_dataset_utils.py (no simulator needed)."""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import physics_dataset_utils as U  # noqa: E402

ASSET = Path(__file__).resolve().parents[1] / "data/assets/mjcf/smpl_mor/female_093098f0_smpl.xml"
BODIES = ["Pelvis", "L_Hip", "L_Knee", "L_Ankle", "L_Toe", "R_Hip", "R_Knee", "R_Ankle", "R_Toe",
          "Torso", "Spine", "Chest", "Neck", "Head", "L_Thorax", "L_Shoulder", "L_Elbow", "L_Wrist",
          "L_Hand", "R_Thorax", "R_Shoulder", "R_Elbow", "R_Wrist", "R_Hand"]


def test_pd_torque_ignores_exp_map_branch():
    axis = torch.tensor([0.0, 0.6, 0.8])
    q = 0.3 * axis
    q_other_branch = (0.3 - 2 * math.pi) * axis  # same rotation
    target = 0.35 * axis
    ones = torch.ones(3)
    t1, _ = U.pd_torque(target, q, torch.zeros(3), 800 * ones, 80 * ones, 500 * ones)
    t2, _ = U.pd_torque(target, q_other_branch, torch.zeros(3), 800 * ones, 80 * ones, 500 * ones)
    assert torch.allclose(t1, t2, atol=1e-3)
    assert torch.allclose(t1, 800 * 0.05 * axis, atol=1e-3)


def test_pd_torque_matches_plain_pd_for_small_errors_and_clips():
    g = torch.Generator().manual_seed(0)
    q = 0.5 * torch.randn(10, 6, generator=g)
    target = q + 0.01 * torch.randn(10, 6, generator=g)
    vel = torch.randn(10, 6, generator=g)
    kp, kd, lim = torch.full((6,), 800.0), torch.full((6,), 80.0), torch.full((6,), 500.0)
    tau, sat = U.pd_torque(target, q, vel, kp, kd, lim)
    plain = kp * (target - q) - kd * vel
    rel = (tau - plain).abs().max() / plain.abs().max()
    assert rel < 0.1
    big, sat = U.pd_torque(q + 1.0, q, torch.zeros_like(q), kp, kd, lim)
    assert big.abs().max() <= 500 + 1e-4 and sat.any()


def test_rotational_jerk_is_branch_free():
    t = torch.linspace(0, 2, 61)
    axis = torch.tensor([1.0, 0.0, 0.0])
    angle = 0.5 * torch.sin(3 * t)
    e = angle[:, None] * axis
    flipped = e.clone()
    flipped[30:40] = (angle[30:40, None] - 2 * math.pi) * axis  # branch jump, same rotations
    q1 = U.exp_map_to_quat(e)[None, :, None]
    q2 = U.exp_map_to_quat(flipped)[None, :, None]
    j1, j2 = U.rotational_jerk(q1, 1 / 30), U.rotational_jerk(q2, 1 / 30)
    assert torch.allclose(j1, j2, rtol=1e-4)
    # analytic: |d3/dt3 0.5 sin 3t| = 13.5 |cos 3t|, mean over [0, 2] about 8.6
    assert 6 < float(j1) < 11


def test_geometry_lowest_point_and_contact_split():
    pts, rad = U.load_body_geoms([ASSET], BODIES)
    assert pts.shape == (1, 24, 8, 3) and rad.shape == (1, 24)
    # Put the L_Ankle body frame so its box rests on z = 0: lowest corner of the box at 0.
    ankle = BODIES.index("L_Ankle")
    rot = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(1, 1, 24, 4)
    pos = torch.zeros(1, 1, 24, 3)
    pos[..., 2] = 1.0
    pos[0, 0, ankle, 2] = -pts[0, ankle, :, 2].min()
    low = U.lowest_geom_points(pos, rot, pts, rad)
    assert abs(float(low[0, 0, ankle, 2])) < 1e-6
    # Self-contact pair (Torso/Chest) plus ground contact on the ankle.
    force = torch.zeros(1, 1, 24, 3)
    force[0, 0, BODIES.index("Torso"), 2] = 3000.0
    force[0, 0, BODIES.index("Chest"), 2] = -3000.0
    force[0, 0, ankle, 2] = 400.0
    c = U.split_contacts(force, low[..., 2])
    assert c["ground_contact_flag"][0, 0].nonzero().flatten().tolist() == [ankle]
    assert c["self_contact_flag"][0, 0].sum() == 2
    assert torch.allclose(c["ground_reaction_force_N"][0, 0], torch.tensor([0.0, 0.0, 400.0]))
