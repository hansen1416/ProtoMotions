"""Smallest Isaac Lab physics check: drop a 1 kg ball from 2 m on GPU PhysX, print where it lands.

Run: scripts/artemis/pm_isaaclab.sh scripts/artemis/isaaclab_hello.py
Pass: prints "PASS" with the ball resting at z ~= 0.10 m after 2 s.
"""
import time

from isaaclab.app import AppLauncher

t0 = time.time()
app = AppLauncher(headless=True, device="cuda:0").app
print(f"[hello] Isaac Sim app started in {time.time() - t0:.1f} s")

import torch  # noqa: E402  (after AppLauncher, as Isaac Lab requires)
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObject, RigidObjectCfg  # noqa: E402

print(f"[hello] torch {torch.__version__}, cuda {torch.version.cuda}, device {torch.cuda.get_device_name(0)}, "
      f"capability {torch.cuda.get_device_capability(0)}")

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 120.0, device="cuda:0"))
ground = sim_utils.GroundPlaneCfg()
ground.func("/World/ground", ground)
ball = RigidObject(RigidObjectCfg(
    prim_path="/World/ball",
    spawn=sim_utils.SphereCfg(
        radius=0.1,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 2.0)),
))
sim.reset()
dt = sim.get_physics_dt()
t1 = time.time()
for _ in range(240):
    sim.step()
    ball.update(dt)
z = float(ball.data.root_pos_w[0, 2])
print(f"[hello] 240 steps in {time.time() - t1:.2f} s, physics device {sim.device}, ball z = {z:.3f} m")
print("[hello] PASS" if 0.05 < z < 0.15 else "[hello] FAIL: ball did not land where expected")
app.close()
