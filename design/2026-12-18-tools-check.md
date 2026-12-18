# The tools comparison checked: scores, inputs and the contacts of anchors

A report of 2026-12-18 on the comparison of 3D-GNOMEᴺᴳ with MultiMM and cudaMMC of `design/tools-comparison.md`. The
check asked three questions: is the score the SCC of hicrep, does the score read the input of a run, and on which
maps does each tool lead. It found a defect of the model on the way, anchors that no loop joins touch too rarely, and
`design/node-contacts.md` has its trace and its fix. The figures are in `design/figures/tools-check-2026-12-17/` and the
tables per run in `data/figures/hicrep-2026-12-17/`, outside git.

## Summary

1. The SCC of the battery is not the SCC of hicrep. Scored with the hicrep package, 3D-GNOMEᴺᴳ is above cudaMMC on
   every map and above MultiMM on the balanced maps of Hi-C and Micro-C. On raw maps it ties MultiMM.
2. The map of the scores, Hi-C half b, is not independent of our input. The Hi-C of the input raises the score against
   Hi-C half b by 0.04 to 0.08 and against Micro-C by nothing. On the input of MultiMM alone, the anchors and loops,
   3D-GNOMEᴺᴳ keeps its lead on balanced maps and ties on raw maps.
3. MultiMM leads on the ChIA-PET singletons. That map is a pull-down: 99 % of its PETs join two bins that hold a loop
   anchor. MultiMM builds hubs of anchors, 4 to 9 times the mean contacts, which Hi-C and Micro-C do not show.
4. The lead of MultiMM on raw Micro-C of GM12878 is the coverage of the raw map, which follows the anchors. On
   balanced Micro-C 3D-GNOMEᴺᴳ leads on all three cell lines.
5. Kept loops at one bead raise the raw scores and lower the balanced scores. They are not adopted.
6. Two anchors without a loop are in contact at 0.2 of the mean of their separation in the model against 1.0 in Hi-C
   and Micro-C. The cause is the background spring of the joint solve. `[springs] background_draw` with
   `[simulation_arcs_smooth] start = coil_clear` brings them to 1.04 on nine runs of 5 Mb at twenty structures, with
   hicrep unchanged and fewer overlaps than the control. On the 21 runs of the comparison, at five and ten structures,
   they lower hicrep on balanced maps by 0.06 to 0.17 and stay opt in.
7. On the Micro-C loops, scored loop by loop, every arm of 3D-GNOMEᴺᴳ places more loops above chance than MultiMM and
   cudaMMC on all three cell lines.

## The score

`_scc` of `legacy/validation/metrics/hic.py` is the score of `playground/ensemble_score.py`, of the battery and of the
site. It weights a diagonal by its size times the standard deviations of its raw counts and has no smoothing. The SCC
of hicrep, Yang et al. 2017, smooths both maps with a mean filter, drops the cells zero in both maps and weights a
diagonal by its size times the variance of its ranks. Raw counts fall steeply with separation, and the battery's
weight gives the first diagonals most of the score. On chr1 1 to 60 Mb the battery reads 0.43 for 3D-GNOMEᴺᴳ and 0.21
for MultiMM. hicrep reads 0.15 and 0.12.

`playground/hicrep_score.py` calls the functions of the package `hicrep` 0.2.6 on the pooled map of each tool, the bead
pairs within 1.33 bonds summed over the structures, with `dBPMax` 5 Mb. Every score below is hicrep with h 5.

## The input

The halves of a deep 4DN map are two binomial draws of its reads, `playground/thin_cooler.py`. A run of 3D-GNOMEᴺᴳ reads
the contact cells of half a and is scored against half b. No read is in both halves, but they sample one library of
one population of cells. The Hi-C singletons of the runs were thinned from the whole map before the split, and about
half of their reads are in half b. MultiMM reads the CTCF loops alone. cudaMMC reads the loops and the singletons.

Two references no tool read were added: the ChIA-PET singletons of each cell line, the PET pairs of 1 or 2 reads of the
CTCF library, and Micro-C of chr1 0 to 60 Mb, a separate experiment on the same cell lines. Micro-C agrees with Hi-C
half b at 0.78, 0.95 and 0.94 for GM12878, H1 and HFFc6.

## The tools on maps no tool read

21 runs of the comparison: chr1 1 to 60 Mb at ten structures, three regions of 20 Mb and three of 5 Mb at five, on
three cell lines. Micro-C covers the 12 runs on chr1.

![hicrep of each tool per run](figures/tools-check-2026-12-17/tools_hicrep.png)

Differences paired by run, at 25 kb, with the runs higher and the signed rank test:

| Map | 3D-GNOMEᴺᴳ against MultiMM | 3D-GNOMEᴺᴳ against cudaMMC | Loops only against MultiMM |
|---|---|---|---|
| Hi-C half b, balanced | +0.076, 19 of 21, p 2e-5 | +0.145, 21 of 21, p 1e-6 | +0.040, 15 of 21, p 0.06 |
| Hi-C half b, raw | −0.002, 11 of 21, p 0.8 | +0.097, 19 of 21, p 1e-5 | +0.008, 10 of 21, p 0.7 |
| Micro-C, balanced | +0.066, 11 of 12, p 0.003 | +0.147, 11 of 12, p 0.001 | +0.062, 8 of 12, p 0.1 |
| Micro-C, raw | −0.018, 6 of 12, p 1.0 | +0.071, 11 of 12, p 0.03 | +0.021, 6 of 12, p 0.9 |

At 100 kb on balanced Hi-C half b the leads are +0.205 against MultiMM, p 3e-4, and +0.122 with the loops alone,
p 0.03. Loops only is the uniform config without the Hi-C singletons, the contact cells and the terms that read them,
with the fallback exponent of the law, 0.285. It has the input of MultiMM. Its structures have 82 to 1,085 overlaps
of chain beads per thousand on the runs of 5 Mb and an exponent of 0.57 to 0.75 of that of Hi-C.

The Hi-C of the input, the uniform config against loops only, adds +0.036 at 25 kb and +0.083 at 100 kb on balanced
Hi-C half b, p 0.08 and 0.03, and +0.003 and +0.020 on balanced Micro-C, p 0.8 and 0.7.

## The contacts of anchors

The cells of chr1 0 to 60 Mb at 25 kb, 50 kb to 5 Mb apart, put in classes by the CTCF loops and anchors at their two
bins. A value is the mean of a class over the mean of its diagonal.

![The cells by the loops and anchors at their bins](figures/tools-check-2026-12-17/anchor_classes.png)

| Source | Loop cells | Two anchors without a loop | No anchor |
|---|---|---|---|
| ChIA-PET singletons | 14.9 | 10.5 | 0.00 |
| Hi-C half b, balanced | 1.74 | 0.99 | 1.02 |
| Micro-C, balanced | 2.10 | 0.98 | 1.01 |
| 3D-GNOMEᴺᴳ | 1.81 | 0.26 | 0.90 |
| 3D-GNOMEᴺᴳ, loops only | 1.98 | 0.73 | 1.06 |
| 3D-GNOMEᴺᴳ, kept loops at one bead | 2.82 | 0.31 | 0.80 |
| MultiMM | 7.84 | 3.80 | 0.34 |
| cudaMMC | 19.4 | 6.94 | 0.12 |

Means over the three cell lines.

- The ChIA-PET singletons hold no contact between bins without an anchor. The pull-down keeps the ligations bound by
  CTCF. A map of anchors scores the hubs of a model, not its agreement with the contacts of the nucleus.
- MultiMM keeps 0.37 of its 0.44 against the ChIA-PET singletons at 100 kb with the loop cells removed. Its lead there
  is its hubs. cudaMMC has beads at anchors alone, and its map follows the anchors by its layout.
- The raw maps carry the same pattern through their coverage. The coverage of a bin of raw Micro-C of GM12878 follows
  its anchors at a rank correlation of 0.49, and that of MultiMM at 0.69. Against balanced Micro-C, hicrep at 25 kb on
  chr1 1 to 60 Mb is 0.139 for 3D-GNOMEᴺᴳ and 0.086 for MultiMM on GM12878, 0.152 and 0.003 on H1 and 0.113 and 0.091
  on HFFc6.
- 3D-GNOMEᴺᴳ matches the maps at the loop cells and the cells without an anchor. Its anchor pairs without a loop are
  at a quarter of the maps.

## Kept loops at one bead

`[springs] loop_contact`, on the uniform config and on the loops alone, on the 21 runs. Against the uniform config it
raises the raw scores, +0.036 on Hi-C half b at 25 kb, 17 of 21, p 0.008, and lowers the balanced scores at 100 kb,
−0.083, 2 of 21, p 4e-4. On the loops alone it moves no score. Its structures have 25 to 1,827 overlaps of chain
beads per thousand on the runs of 5 Mb and an exponent of 0.44 to 0.91 of that of Hi-C. Its loop cells read 2.8
against 1.7 to 2.1 in the maps.

## Anchors that no loop joins

`design/node-contacts.md` has the trace, the design and the trials. Nine runs of 5 Mb of the comparison.

![The trace of the anchor pairs without a loop](figures/tools-check-2026-12-17/node_trace.png)

- The radius of the excluded volume of the joint solve at one bead leaves the anchor pairs at 0.14 against 0.19.
- Without the background spring, `background_weight` 0, they rise to 0.66. The spring holds the pairs closer than
  100 kb, the pairs of loci and the pairs of a contact cell at their mean distance with no spread, and a contact needs
  the short tail.
- `background_draw` holds each such pair at its distance in the maximum entropy start of the structure. The pairs rise
  to 0.82 and the overlaps of chain beads from 13 to 93 per thousand. The chain between two touching nodes starts on
  crossed bridges.
- `coil_clear` grows each bead of the start clear of every bead of the block. With `background_draw` the pairs reach
  1.04, hicrep moves by −0.017 and −0.014, 5 of 9 higher, p 0.91 and 1.0, and the overlaps fall to 9.0 per thousand.

![The overlaps of the chain by stage](figures/tools-check-2026-12-17/overlap_stages.png)

On the 21 runs of the comparison both keys lower hicrep against the uniform config: −0.058 on balanced Hi-C half b and
−0.071 on balanced Micro-C at 25 kb, p 3e-4 and 0.009, and −0.141 and −0.174 at 100 kb. Against MultiMM they tie on
every map, and against cudaMMC they keep the lead. The runs have five structures at 5 and 20 Mb and ten at 60 Mb, and
the spread that the draw gives each structure is noise in a pooled map of so few. On chr1 1 to 60 Mb the overlaps
across blocks rise from 1.9 to 33 per thousand beads, and the clear start does not see the other blocks.
`design/node-contacts.md` has the tables.

![The change of the SCC with both keys per run](figures/tools-check-2026-12-17/both_keys.png)

## The Micro-C loops

Loops called on Micro-C of chr1 0 to 60 Mb, a signal floor of 15, scored loop by loop against pairs at the same
separation, `playground/rnapii/microc_loop_compare.py`. A loop is placed when its ends are at 0.8 of the distance of
its controls or closer. The value is the share placed above the share of the same loops moved 30 bins along the
diagonal.

![The Micro-C loops placed by each tool](figures/tools-check-2026-12-17/microc_loops.png)

| Source | GM12878 | H1 | HFFc6 |
|---|---|---|---|
| cudaMMC | 0.14 | 0.21 | 0.16 |
| MultiMM | 0.25 | 0.16 | 0.15 |
| 3D-GNOMEᴺᴳ | 0.28 | 0.53 | 0.51 |
| 3D-GNOMEᴺᴳ, both keys | 0.35 | 0.53 | 0.56 |
| 3D-GNOMEᴺᴳ, loops only | 0.35 | 0.49 | 0.56 |
| 3D-GNOMEᴺᴳ, loops only, both keys | 0.41 | 0.52 | 0.60 |

MultiMM places 0.48 to 0.57 of the loops and 0.32 to 0.35 of the moved loops. Its hubs bring many pairs of anchors
close, with or without a loop.

## What changes in the published claims

- The tools headline of the Results page and of `design/tools-comparison.md` reads the battery SCC against Hi-C half b.
  It is restated on hicrep against balanced Hi-C half b and balanced Micro-C, with the raw maps beside them.
- The site and the paper call the battery score SCC and cite hicrep. Either the score is hicrep or it has its own name.
- The comparison on the input of MultiMM is stated beside the comparison on the uniform config.

## Open

- `background_draw` and `coil_clear` at twenty structures a run, and a start clear of the other blocks.
- The Hi-C singletons of a run thinned from half a alone.
- The structures of the loops alone: their overlaps and their exponent.
- The Micro-C loops placed by each tool, scored loop by loop, on the arms of this report.

## Files

- `playground/hicrep_score.py`: hicrep against Hi-C half b, the ChIA-PET singletons and Micro-C.
- `slurm/ensemble/contact_tools.sh`, `slurm/ensemble/arm_tools.sh`: the arms on the 21 runs.
- `slurm/ensemble/node_radius_trace.sh`: the arms on the nine runs of 5 Mb.
- `playground/overlap_stages.py`: the overlaps by stage.
- `playground/figures/tools_check_figures.py`: the six figures.
