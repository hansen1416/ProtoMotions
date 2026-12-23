#!/usr/bin/env bash
# Run on a brighton GPU node (inside srun or the Slurm job). Each step prints === STEP n ===.
set -uo pipefail
HERE=$(dirname "$(readlink -f "$0")")
source "$HERE/env.sh"
RUN="$HERE/pm_isaaclab.sh"
cd "$PM_REPO"

echo "=== STEP 1: host GPU and driver (Isaac Sim 5.1 wants driver >= 580.65.06) ==="
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
apptainer --version

echo "=== STEP 2: GPU visible inside the container ==="
apptainer exec --nv "$PM_SIF" nvidia-smi -L
apptainer exec --nv "$PM_SIF" cat /opt/protomotions/BUILD_INFO
apptainer exec --nv "$PM_SIF" sh -c 'ls /etc/vulkan/icd.d /usr/share/vulkan/icd.d 2>/dev/null'

echo "=== STEP 3: torch on the GPU ==="
"$RUN" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); x = torch.randn(4096, 4096, device='cuda'); print('matmul ok', float((x @ x).abs().mean()))"

echo "=== STEP 4: Isaac Lab GPU PhysX (ball drop) ==="
"$RUN" scripts/artemis/isaaclab_hello.py

echo "=== STEP 5: ProtoMotions on Isaac Lab (pretrained G1 tracker, 16 envs, 3 min) ==="
# Isaac Gym-trained checkpoint run in Isaac Lab (ProtoMotions sim2sim). Exit code 124 = stopped by timeout = OK.
timeout 180 "$RUN" protomotions/inference_agent.py \
    --checkpoint data/pretrained_models/motion_tracker/g1-bones-deploy/last.ckpt \
    --motion-file data/motion_for_trackers/g1_bones_seed_mini.pt \
    --simulator isaaclab --headless --num-envs 16
echo "inference_agent exit code: $? (124 = ran until the 3 min timeout, which is fine)"
