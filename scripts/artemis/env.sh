# Shared paths for the Artemis scripts. Source it: `source scripts/artemis/env.sh`.
# Everything heavy lives on Lustre, not in $HOME. Override any PM_* variable before sourcing if needed.
_lustre_user=$(ls -d /mnt/lustre/users/*/"$USER" 2>/dev/null | head -1)
_lustre_scratch=$(ls -d /mnt/lustre/scratch/*/"$USER" 2>/dev/null | head -1)
if [ -z "$_lustre_user" ]; then
    echo "env.sh: can't find /mnt/lustre/users/<dep>/$USER; set PM_ROOT yourself" >&2
fi
export PM_ROOT=${PM_ROOT:-$_lustre_user/morphgen}
export PM_SCRATCH=${PM_SCRATCH:-$_lustre_scratch/morphgen}
export PM_REPO=${PM_REPO:-$PM_ROOT/ProtoMotions}
export PM_SIF=${PM_SIF:-$PM_ROOT/images/protomotions_isaaclab_2.3.0.sif}
export PM_HOME=${PM_HOME:-$PM_ROOT/isaac_home}      # bound as $HOME inside the container (Omniverse caches, logs)
export PM_CACHE=${PM_CACHE:-$PM_ROOT/isaac_cache}   # Isaac Sim kit shader cache
export APPTAINER_CACHEDIR=${APPTAINER_CACHEDIR:-$PM_ROOT/apptainer_cache}
# Build temp space: node-local /tmp if it has >= 60 GB free, else Lustre scratch.
if [ -z "${APPTAINER_TMPDIR:-}" ]; then
    _free_gb=$(df -BG --output=avail /tmp 2>/dev/null | tail -1 | tr -dc '0-9')
    if [ "${_free_gb:-0}" -ge 60 ]; then export APPTAINER_TMPDIR=/tmp/$USER-apptainer
    else export APPTAINER_TMPDIR=$PM_SCRATCH/apptainer_tmp; fi
fi
mkdir -p "$PM_ROOT/images" "$PM_HOME" "$PM_CACHE/kit" "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$PM_ROOT/logs" 2>/dev/null
unset _lustre_user _lustre_scratch _free_gb
