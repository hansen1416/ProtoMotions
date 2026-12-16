# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the run-time PD-target filters (tools/action_filter.py) and the
filter comparison report (tools/compare_action_filters.py). No simulator needed."""
import math
import sys
from pathlib import Path

import pytest
import torch

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))
import action_filter as AF  # noqa: E402
import compare_action_filters as CMP  # noqa: E402
import physics_dataset_io as IO  # noqa: E402
import record_physics_dataset as REC  # noqa: E402

DT = 1.0 / 60.0


def test_none_is_pass_through():
    f = AF.make_filter("none")
    x = torch.randn(3, 69)
    assert torch.equal(f.step(x), x)
    assert f.describe()["kind"] == "none"


@pytest.mark.parametrize("kind", ["ema", "butter2"])
def test_starts_without_transient_and_keeps_constants(kind):
    f = AF.make_filter(kind, 6.0, DT)
    x = torch.randn(4, 69, dtype=torch.float64)
    for _ in range(50):
        y = f.step(x)
        assert torch.allclose(y, x, atol=1e-12)
    f.reset()
    x2 = torch.randn(4, 69, dtype=torch.float64)
    assert torch.allclose(f.step(x2), x2, atol=1e-12)  # reset forgets the old state


def test_ema_alpha_and_time_constant():
    fc = 4.0
    f = AF.make_filter("ema", fc, DT)
    assert f.alpha == pytest.approx(1 - math.exp(-2 * math.pi * fc * DT))
    f.reset(torch.zeros(1, dtype=torch.float64))
    tau_steps = round(1 / (2 * math.pi * fc) / DT)
    y = None
    for _ in range(tau_steps):
        y = f.step(torch.ones(1, dtype=torch.float64))
    assert 0.55 < float(y) < 0.72  # about 1 - 1/e after one time constant


@pytest.mark.parametrize("kind", ["ema", "butter2"])
def test_frequency_response(kind):
    fc = 6.0
    f = AF.make_filter(kind, fc, DT)
    assert AF.gain(f, 0.5) > 0.97                    # human motion band passes
    assert AF.gain(f, fc) == pytest.approx(math.sqrt(0.5), abs=0.08)
    assert AF.gain(f, 15.0) < (0.45 if kind == "ema" else 0.2)   # control-rate chatter is cut


def test_butter2_coefficients_have_unit_dc_gain():
    b0, b1, b2, a1, a2 = AF.butter2_coefficients(8.0, DT)
    assert (b0 + b1 + b2) / (1 + a1 + a2) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        AF.butter2_coefficients(31.0, DT)


@pytest.mark.parametrize("kind", ["ema", "butter2"])
def test_filter_removes_control_step_chatter(kind):
    """30 Hz targets that alternate step to step (held for 2 substeps), on top of slow motion."""
    n = 600
    t = torch.arange(n, dtype=torch.float64) * DT
    slow = 0.5 * torch.sin(2 * math.pi * 0.8 * t)
    chatter = 0.1 * torch.tensor([1.0 if (i // 2) % 2 == 0 else -1.0 for i in range(n)], dtype=torch.float64)
    x = (slow + chatter)[:, None]
    f = AF.make_filter(kind, 6.0, DT)
    y = torch.stack([f.step(x[i]) for i in range(n)])[:, 0]

    def accel_rms(s):
        return float(((s[2:] - 2 * s[1:-1] + s[:-2]) / DT ** 2).pow(2).mean().sqrt())

    # First order is gentler: about 0.41x for ema, about 0.1x for butter2 here.
    assert accel_rms(y) < (0.5 if kind == "ema" else 0.25) * accel_rms(x[:, 0])
    assert float((y - slow)[100:].abs().max()) < 0.12  # slow motion kept (small lag)


def test_make_filter_errors():
    with pytest.raises(ValueError):
        AF.make_filter("ema")
    with pytest.raises(ValueError):
        AF.make_filter("box", 6.0, DT)


def test_recorder_cli_accepts_filter_flags():
    args = REC.parser().parse_args(["--checkpoint", "c.ckpt", "--motion-file", "a.pt", "--output-dir", "o",
                                    "--action-filter", "butter2", "--filter-cutoff-hz", "8",
                                    "--pd-target-max-accel", "0.1"])
    assert (args.action_filter, args.filter_cutoff_hz, args.pd_target_max_accel) == ("butter2", 8.0, 0.1)
    assert REC.parser().parse_args(["--checkpoint", "c", "--motion-file", "a", "--output-dir", "o"]).action_filter == "none"


def test_compare_reports_jerk_drop_and_success(tmp_path):
    """Baseline has two jerky bodies and one failure; the 'filtered' run has neither jerk nor the failure."""
    runs = []
    for name, jerky, fail in (("none", (1, 2), (3,)), ("butter2_6", (), ())):
        for clip in ("000201", "000202"):
            F, C, ctx = IO.synthetic_recording(clip, num_variants=5, num_substeps=120, jerky=jerky, fail=fail)
            IO.finalize_clip(F, C, ctx, tmp_path / name / clip)
        runs.append((name, str(tmp_path / name)))
    res = CMP.compare(runs, hf_hz=6.0)
    base, filt = res
    assert base["pairs"] == filt["pairs"] == 10
    assert base["success_0p5m_pct"] == 80.0 and filt["success_0p5m_pct"] == 100.0
    assert filt["gained_vs_baseline"] == 2 and filt["lost_vs_baseline"] == 0
    assert filt["rot_jerk_vs_baseline_p50"] <= 1.0
    assert filt["hf_share"] < base["hf_share"]
    md = CMP.markdown(res, 6.0)
    assert "butter2_6" in md and md.count("\n") == 4
    CMP.main(["--run", "none=%s" % runs[0][1], "--run", "f=%s" % runs[1][1], "--out", str(tmp_path / "rep")])
    assert (tmp_path / "rep.json").is_file() and (tmp_path / "rep.md").is_file()
