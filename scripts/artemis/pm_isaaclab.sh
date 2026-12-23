#!/usr/bin/env bash
# Run Isaac Sim's Python inside the Isaac Lab image with the ProtoMotions repo from Lustre.
#   scripts/artemis/pm_isaaclab.sh protomotions/inference_agent.py --simulator isaaclab --headless ...
#   scripts/artemis/pm_isaaclab.sh -c "import torch; print(torch.cuda.is_available())"
# PM_SHELL=1 scripts/artemis/pm_isaaclab.sh     -> interactive shell in the same container setup
set -euo pipefail
source "$(dirname "$(readlink -f "$0")")/env.sh"
[ -f "$PM_SIF" ] || { echo "Image not found: $PM_SIF" >&2; exit 1; }

args=(exec --nv --writable-tmpfs
      --home "$PM_HOME:$HOME"
      -B /mnt/lustre
      -B "$PM_CACHE/kit:/isaac-sim/kit/cache"
      --pwd "$PM_REPO"
      --env "PYTHONPATH=$PM_REPO")
# If the image has no NVIDIA Vulkan ICD, borrow the host's (Isaac Sim needs Vulkan even headless).
for icd in /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json; do
    [ -f "$icd" ] && { args+=(-B "$icd:/etc/vulkan/icd.d/nvidia_icd_host.json"); break; }
done

if [ "${PM_SHELL:-0}" = 1 ]; then
    exec apptainer "${args[@]}" "$PM_SIF" bash
fi
exec apptainer "${args[@]}" "$PM_SIF" /isaac-sim/python.sh "$@"
