#!/bin/bash
# The trace of the anchor pairs without a loop: the radius of the arcs excluded volume apart from the loop target.
# Nine runs of 5 Mb of the tools comparison, five structures, on the CPU alone beside a queue on the GPU. Run it from
# a worktree at 7cfc081.
#
#   DATA=~/gapfill-data HALVES=~/gapfill-data/_hic_halves NEW=~/3dgnome-gapfill/out/unode \
#     bash slurm/ensemble/node_radius_trace.sh
#
#   cpu      the uniform config on the numba executors, the control
#   r1       the same with `[excluded_volume] radius_arcs` 1.0, the radius of the contact arm
#   bg0      the same with `[springs] background_weight` 0: no spring at the law between two nodes without a loop,
#            under 100 kb, between the loci of 100 kb or from a contact cell
#   draw     the same with `[springs] background_draw` yes: each held pair at its distance in the start
#   clear    the control with `[simulation_arcs_smooth] start` coil_clear: the start clear of the whole block
#   cleardraw  the two together
#
# ARMS picks the arms, all six by default. The arms draw, clear and cleardraw need a commit with their keys. N sets the structures of a
# run, 5 by default, and SUFFIX is added to the folder of each arm.
set -u
cd "$(dirname "$0")/../.."
export DATA="${DATA:-data}"
HALVES="${HALVES:-$DATA/_hic_halves}"
NEW="${NEW:-out/unode}"
export CUDA_VISIBLE_DEVICES= NUMBA_NUM_THREADS="${NUMBA_NUM_THREADS:-8}"
CPU="simulation_backend.mc_executor_arcs=threaded simulation_backend.mc_executor_estimate_dist=threaded"
arm() {  # name keys...
  local name=$1
  shift
  for c in gm12878 h1esc hffc6; do
    .venv/bin/python - "slurm/ensemble/${c}_hic_uniform.ini" "slurm/ensemble/${c}_hic_unode_${name}.ini" "$@" <<'PY' || exit 1
import configparser, sys
c = configparser.ConfigParser(interpolation=None)
c.optionxform = str
c.read(sys.argv[1])
for kv in sys.argv[3:]:
    key, value = kv.split("=", 1)
    section, name = key.split(".", 1)
    c[section][name] = value
with open(sys.argv[2], "w") as fh:
    c.write(fh)
PY
  done
  INI_TAG="hic_unode_$name" SCORE_MAPS="$HALVES/b" TOOLS_RUN=ours N="${N:-5}" OUT="$NEW/$name${SUFFIX:-}" \
    REGIONS="chr1:10000000-15000000 chr1:20000000-25000000 chr1:35000000-40000000" bash slurm/ensemble/tools_trial.sh
}
ARMS="${ARMS:-cpu r1 bg0 draw clear cleardraw}"
want() { case " $ARMS " in *" $1 "*) return 0 ;; esac; return 1; }
# shellcheck disable=SC2086
want cpu && arm cpu $CPU
# shellcheck disable=SC2086
want r1 && arm r1 $CPU excluded_volume.radius_arcs=1.0
# shellcheck disable=SC2086
want bg0 && arm bg0 $CPU springs.background_weight=0
# shellcheck disable=SC2086
want draw && arm draw $CPU springs.background_draw=yes
# shellcheck disable=SC2086
want clear && arm clear $CPU simulation_arcs_smooth.start=coil_clear
# shellcheck disable=SC2086
want cleardraw && arm cleardraw $CPU simulation_arcs_smooth.start=coil_clear springs.background_draw=yes
echo "node radius trace DONE $(date)"
