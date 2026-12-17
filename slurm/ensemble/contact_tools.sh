#!/bin/bash
# Our rows of the tools comparison on the uniform chain with every kept loop at one bead,
# `[springs] loop_contact = yes`, beside the rows of redo_tools.sh. Run it from a worktree at the
# commit of those rows, 7cfc081, on the machine of the redo.
#
#   DATA=~/gapfill-data HALVES=~/gapfill-data/_hic_halves OLD=~/3dgnome-gapfill/out/utools \
#     NEW=~/3dgnome-gapfill/out/ucontact bash slurm/ensemble/contact_tools.sh
#
# The config of a cell is slurm/ensemble/<cell>_hic_uniform.ini with the key added, written to
# slurm/ensemble/<cell>_hic_ucontact.ini. Every step reruns our tool alone into NEW/<step> and links
# the structures of cudaMMC and MultiMM from OLD/<step>. A step ends with EXIT in its contact.done.
#
#   toolpage60   chr1:1-60 Mb, ten structures, three cells
#   tools20      three regions of 20 Mb, five structures, three cells
#   tools        three regions of 5 Mb, five structures, three cells
set -u
cd "$(dirname "$0")/../.."
export DATA="${DATA:-data}"
HALVES="${HALVES:-$DATA/_hic_halves}"
OLD="${OLD:-out/utools}"
NEW="${NEW:-out/ucontact}"
for c in gm12878 h1esc hffc6; do
  .venv/bin/python - "slurm/ensemble/${c}_hic_uniform.ini" "slurm/ensemble/${c}_hic_ucontact.ini" <<'PY'
import configparser, sys
c = configparser.ConfigParser(interpolation=None)
c.optionxform = str
c.read(sys.argv[1])
c["springs"]["loop_contact"] = "yes"
with open(sys.argv[2], "w") as fh:
    c.write(fh)
PY
done
export INI_TAG=hic_ucontact SCORE_MAPS="$HALVES/b" TOOLS_RUN=ours
R5="chr1:10000000-15000000 chr1:20000000-25000000 chr1:35000000-40000000"
R20="chr12:40000000-60000000 chr11:60000000-80000000 chr17:35000000-55000000"

trial() {  # step
  local out="$NEW/$1"
  mkdir -p "$out"
  for d in "$OLD/$1"/*_cudammc "$OLD/$1"/*_multimm_min "$OLD/$1"/*_multimm_md; do
    [ -d "$d" ] && [ ! -e "$out/$(basename "$d")" ] && ln -s "$(cd "$d" && pwd -P)" "$out/$(basename "$d")"
  done
  OUT="$out" bash slurm/ensemble/tools_trial.sh
  echo EXIT >> "$out/contact.done"
}

N=10 REGIONS="chr1:1-60000000" trial toolpage60
N=5 REGIONS="$R20" trial tools20
N=5 REGIONS="$R5" trial tools
echo "contact tools DONE $(date)"
