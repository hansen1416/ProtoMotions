# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The ProtoMotions Developers
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Causal low-pass filters for PD targets, applied at run time (option A of the chatter fix).

The frozen MorphMimic policy was trained with tracking rewards only, and its
PD targets chatter from one 30 Hz control step to the next (pilot, 2026-12-16:
recorded joint jerk is a median 6.4x the reference). These filters smooth the
targets *before* PhysX sees them, so the recorded motion is still a physics
simulation: nothing is smoothed after the fact.

The recorder runs the filter once per physics substep (60 Hz) on the latest
policy target, so it also smooths the 30 Hz zero-order hold. Filters are causal
(they can only add lag), work on [N, D] tensors, and start from the first target
they see, so there is no start-up transient.

Kinds:
- none:    pass-through.
- ema:     first-order low-pass y += a * (x - y), a = 1 - exp(-2*pi*fc*dt).
- butter2: second-order Butterworth low-pass (bilinear transform with
           pre-warping), unity gain at DC, -3 dB at fc. Steeper than ema above
           fc, with a little overshoot on steps (about 4%).

Pure torch, no simulator imports (CPU-testable).
"""
import math

import torch

KINDS = ("none", "ema", "butter2")


class _Filter:
    kind = "none"

    def __init__(self, cutoff_hz=None, dt=None):
        self.cutoff_hz, self.dt = cutoff_hz, dt
        self.ready = False

    def reset(self, x0=None):
        """Forget the state; the next step() (or x0 here) initialises it."""
        self.ready = False
        if x0 is not None:
            self._init(x0)

    def _init(self, x):
        self.ready = True

    def step(self, x):
        if not self.ready:
            self._init(x)
        return x

    def describe(self):
        return dict(kind=self.kind, cutoff_hz=self.cutoff_hz, dt_s=self.dt)


class EMAFilter(_Filter):
    kind = "ema"

    def __init__(self, cutoff_hz, dt):
        super().__init__(cutoff_hz, dt)
        self.alpha = 1.0 - math.exp(-2.0 * math.pi * cutoff_hz * dt)

    def _init(self, x):
        self.y = x.clone()
        self.ready = True

    def step(self, x):
        if not self.ready:
            self._init(x)
            return self.y.clone()
        self.y = self.y + self.alpha * (x - self.y)
        return self.y.clone()

    def describe(self):
        return dict(super().describe(), alpha=self.alpha)


def butter2_coefficients(cutoff_hz, dt):
    """(b0, b1, b2, a1, a2) of a 2nd-order Butterworth low-pass, a0 normalised to 1."""
    fs = 1.0 / dt
    if not 0 < cutoff_hz < fs / 2:
        raise ValueError("cutoff must be between 0 and the Nyquist rate (%.1f Hz)" % (fs / 2))
    k = math.tan(math.pi * cutoff_hz / fs)
    q = 1.0 / math.sqrt(2.0)
    norm = 1.0 / (1.0 + k / q + k * k)
    b0 = k * k * norm
    return b0, 2.0 * b0, b0, 2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm


class Butter2Filter(_Filter):
    kind = "butter2"

    def __init__(self, cutoff_hz, dt):
        super().__init__(cutoff_hz, dt)
        self.b0, self.b1, self.b2, self.a1, self.a2 = butter2_coefficients(cutoff_hz, dt)

    def _init(self, x):
        # Steady state for a constant input x (direct form II transposed): y = x.
        self.z1 = x * (1.0 - self.b0)
        self.z2 = x * (self.b2 - self.a2)
        self.ready = True

    def step(self, x):
        if not self.ready:
            self._init(x)
        y = self.b0 * x + self.z1
        self.z1 = self.b1 * x - self.a1 * y + self.z2
        self.z2 = self.b2 * x - self.a2 * y
        return y

    def describe(self):
        return dict(super().describe(), b=[self.b0, self.b1, self.b2], a=[1.0, self.a1, self.a2])


def make_filter(kind, cutoff_hz=None, dt=None):
    if kind in (None, "none"):
        return _Filter()
    if cutoff_hz is None or dt is None:
        raise ValueError("Filter %r needs cutoff_hz and dt." % kind)
    if kind == "ema":
        return EMAFilter(cutoff_hz, dt)
    if kind == "butter2":
        return Butter2Filter(cutoff_hz, dt)
    raise ValueError("Unknown filter kind %r (choose from %s)" % (kind, ", ".join(KINDS)))


def gain(filt, freq_hz, steps=2000):
    """Measured steady-state amplitude gain of `filt` for a sine at freq_hz (for tests and docs)."""
    t = torch.arange(steps, dtype=torch.float64) * filt.dt
    x = torch.sin(2 * math.pi * freq_hz * t)[:, None]
    filt.reset(torch.zeros(1, dtype=torch.float64))
    y = torch.stack([filt.step(x[i]) for i in range(steps)])[:, 0]
    tail = y[steps // 2:]
    return float(tail.abs().max())
