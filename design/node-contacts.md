# Anchors without a loop: drawn targets of the background spring

A design of 2026-12-17 for the arcs stage of the uniform chain. Two anchors that no loop joins touch less often in
the model than two chain beads at the same separation, and less often than Hi-C and Micro-C show. This note states
the measurement, the cause found by a trace, the rule of the change and the trial that decides it. The rule is built
under `[springs] background_draw`, off by default. Off, the uniform chain of `playground/parity_dump.py --uniform` is
byte identical to the commit before it.

## The measurement

Pooled ensembles of chr1 1 to 60 Mb, ten structures, from the tools comparison of 2026-11-23. The cells of the map at
25 kb, 50 kb to 5 Mb apart, are put in classes by the CTCF loops and anchors at their two bins. A value is the mean of
the cells of a class over the mean of their diagonal. The two values are GM12878 and H1.

| Cells | Hi-C half b, balanced | Micro-C, balanced | Uniform chain |
|---|---|---|---|
| a loop | 1.58, 1.51 | 1.87, 1.82 | 1.68, 1.60 |
| two anchors with a shared loop partner | 0.97, 1.09 | | 0.59, 0.54 |
| two anchors, otherwise | 0.95, 1.02 | | 0.52, 0.12 |
| two anchors without a loop, both classes | | 0.99, 1.01 | 0.55, 0.20 |
| no anchor | 1.04, 0.99 | 1.01, 1.00 | 1.00, 1.08 |

Hi-C and Micro-C put two anchors without a loop at the mean of their separation. The model puts them at a fifth to
a half of it. The loops and the cells without an anchor match.

The same structures pair by pair, bead pairs of GM12878. An anchor pair has both beads in a CTCF anchor and no loop
cell within one bin. The chain pairs are random pairs of beads at the same separations. The distances are in bonds.

| Separation | Median distance, chain pairs | Median distance, anchor pairs | Anchor pairs in contact over chain pairs in contact |
|---|---|---|---|
| 50 to 100 kb | 4.12 | 4.06 | 0.31 |
| 100 to 300 kb | 5.06 | 5.72 | 0.16 |
| 300 kb to 1 Mb | 7.59 | 7.63 | 0.13 |
| 1 to 3 Mb | 12.65 | 11.99 | 0.30 |

The two kinds of pair have the same median and the anchor pairs lack the short distances.

## The cause

The trace, `slurm/ensemble/node_radius_trace.sh`, ran the nine runs of 5 Mb of the tools comparison at five
structures on the numba executors. The readout is the class table above at 25 kb on each run, and hicrep with h 5 at
25 kb against balanced Hi-C half b and balanced Micro-C. Means over the nine runs:

| Arm | Loop cells | Two anchors without a loop | No anchor | Hi-C half b | Micro-C |
|---|---|---|---|---|---|
| control | 2.21 | 0.19 | 0.56 | 0.218 | 0.214 |
| `radius_arcs` 1.0 | 2.38 | 0.14 | 0.54 | 0.196 | 0.190 |
| `background_weight` 0 | 2.13 | 0.66 | 0.91 | 0.192 | 0.183 |

Against the control, `background_weight` 0 raises the anchor pairs without a loop on 9 runs of 9, by 0.47, p 0.004 by
the signed rank test. The two hicrep scores move by −0.027 and −0.032, p 0.65 and 0.36. The cells without an anchor
read below one on the runs of 5 Mb: the bins between two blocks hold no bead.

The radius of the excluded volume of the arcs stage is not the cause. The background spring is. It holds three groups
of node pairs without a loop:

- the pairs closer than `background_range_bp`, at the background of the law, `nodes.node_targets`;
- every pair of the nodes of the 100 kb loci up to 5 Mb and the pairs on the ladder beyond, at the background,
  `components`;
- the pairs of a contact cell, at the background times the ratio of the cell to the minus third, `cells`.

The joint solve is a minimisation. It puts each of these pairs at its target with no spread over the structures. A
contact needs the short tail of the distances, and Hi-C and Micro-C count that tail. A chain bead gets its spread
from the Monte Carlo of the smooth stage. A node keeps the distance of the solve.

`background_weight` 0 is not the fix. It drops the contact cells, the input of the run from Hi-C, and the law between
the loci. On H1 chr1 10 to 15 Mb it lowers hicrep to −0.07 and leaves 3.5 overlaps per thousand across blocks.

## The rule: a drawn target per structure

A pair that the background spring holds gets a target per structure drawn from a distribution whose mean is the
target of today. The loop dropout makes the presence of a loop a draw per structure. This rule makes the distance of
a pair without a loop a draw per structure. The pooled ensemble then has the spread of the draw and its short tail.

The joint solve builds the target matrix of the nodes, the cells and the loci, draws its start from the maximum
entropy Gaussian of that matrix, `maxent.anchor_draw`, and minimises from the start towards the matrix. The start
realises the targets at a median of 1.00 and is a draw per structure already. The minimisation removes its spread.

The rule takes the draw from the start. A held pair takes as its target its distance in the start of the
structure. The draws of all pairs come from one embedding and fit together in three dimensions. The distance of a pair
in a Gaussian embedding has the shape of the distance of an ideal chain. The rule adds no constant and no stream of
random numbers. The fit of the start stays the fit of the mean targets and its cache holds.

Under the shape of the ideal chain the share of pairs at the law's mean closer than 1.33 bonds is 0.028 at 75 kb,
0.010 at 200 kb, 0.0034 at 600 kb and 0.0010 at 2 Mb, with the exponent of GM12878. The chain pairs of the model have
0.023, 0.011, 0.0019 and 0.00003. The ideal chain is wider than the model beyond 500 kb.

### Rules

| Part | Rule |
|---|---|
| the pairs drawn | every pair whose target the kernels score with the background spring, an entry of the target matrix at or below −0.75 |
| the distribution | the distance of the pair in the maximum entropy start of the structure |
| the bounds | the drawn target is clipped to one bead and to `distance_heatmap_stretching` backgrounds, the bounds of a contact cell today |
| the seed | the seed of the start. The draw does not depend on the executor or on the thread count |
| the start | the maximum entropy start reads the mean targets, as today |
| the gyration term | unchanged. Its windows hold the size of the law |
| the excluded volume | unchanged |
| the loops | unchanged. A kept loop holds the target of the law for its strength, or one bead under `loop_contact` |
| the smooth stage and the relaxation | unchanged |

### Cases

| Case | Rule |
|---|---|
| a pair closer than `background_range_bp` | drawn around the background |
| a pair of loci | drawn around the background, or around the background times `exp(-affinity / 3)` with `[data] components` |
| a pair of a contact cell | drawn around the target of the cell |
| a pair with a loop that the dropout removed | held as a pair without a loop. Drawn when it is closer than `background_range_bp`, a pair of loci or a pair of a cell |
| a pair without a spring, an entry of −0.5 | not drawn. It has the repulsion of the stage |
| a target of one bead | drawn. A draw under one bead is clipped to one bead |
| `background_weight` 0 | nothing is drawn |
| the default chain | not changed. The rule needs `[main] uniform_chain` |

### The key

`[springs] background_draw`, a bool, default no, opt in while it is measured. Off, a run is byte identical to the
commit before it by `playground/parity_dump.py --uniform`. A row in `SETTINGS.md`.

### The code

The draw is one function on the target matrix of a structure in `skeleton.py`, after the start and before the
joint solve. It reads the matrix and the start and writes the drawn targets into a copy of the matrix. The kernels of
the solve read the matrix as today. The numba and JAX kernels do not change. The rule needs `arcs_start = maxent`, the start of
the uniform config, and a run with another start refuses the key.

## Alternatives

| Alternative | State | Reason against |
|---|---|---|
| `background_weight` 0 | measured on 2026-12-17 | The anchor pairs rise to 0.66. The contact cells and the law between the loci go with it. |
| a smaller radius of the arcs excluded volume | measured on 2026-12-17, 2026-11-25 and 2026-11-20 | No gain for the anchor pairs, 0.14 against 0.19. The ends of a region overlap at one bead. |
| an independent draw per pair, the length of a Gaussian vector with `sigma = t * sqrt(pi / 8)` | decided against on 2026-12-17 | The draws of two pairs that share a node do not fit together. The solve finds a compromise between them, narrower than the draw. |
| two points per node, a blob and a locus | designed and decided on 2026-12-17, withdrawn after the trace | It answers the excluded volume, which is not the cause. |
| a spring that holds a pair no farther than its target | not measured | The pairs are free to collapse. The excluded volume and the gyration term alone hold the size. |
| a squeeze side that does not grow as the pair closes | not measured | The minimum stays at the target with no spread. |
| kept loops at one bead | measured on 2026-12-17 | 1,464 overlaps of chain beads per thousand against 107 and an exponent of 0.57 of Hi-C against 0.93. The loop cells rise above Hi-C. |

## The trial

The first arm is the nine runs of 5 Mb at five structures on the numba executors beside the control of the trace.
The second is the 21 runs of the tools comparison with the uniform config and with the config of the loops alone.

The decision reads, on counts no run read:

1. Two anchors without a loop: the mean over their diagonal against balanced Micro-C and balanced Hi-C half b. Today
   0.1 to 0.6 against about 1.0.
2. The loop cells: today 1.6 to 2.2 against 1.5 to 2.1. They must not rise above the maps.
3. The SCC of hicrep against balanced Micro-C and balanced Hi-C half b, paired by run.
4. The ends of a region overlapping, `playground/uniform_ends_check.py`. Today 1 structure of 360.
5. The overlaps of the battery and the exponent of the decay.

## The first trial

`slurm/ensemble/node_radius_trace.sh` at 48cc891, arms `cpu` and `draw` with `N=20`, the nine runs of 5 Mb of the tools
comparison at twenty structures on the numba executors, one workstation with an RTX 3090 and 36 cores. The readout of
the section on the cause. The overlaps are the battery's pairs closer than 0.7 of a bond per thousand beads, inside a
block and across blocks. Means over the nine runs, and the paired difference with the signed rank test:

| Readout | Control | Drawn targets | Difference | Runs higher | p |
|---|---|---|---|---|---|
| two anchors without a loop | 0.22 | 0.82 | +0.60 | 9 of 9 | 0.004 |
| no anchor | 0.72 | 1.01 | +0.29 | 9 of 9 | 0.004 |
| loop cells | 2.28 | 2.02 | −0.26 | 2 of 9 | 0.03 |
| hicrep against balanced Hi-C half b | 0.225 | 0.197 | −0.029 | 4 of 9 | 0.43 |
| hicrep against balanced Micro-C | 0.219 | 0.196 | −0.022 | 4 of 9 | 0.65 |
| overlaps inside a block | 13.0 | 93.2 | | | |
| overlaps across blocks | 0.0 | 1.3 | | | |

- The anchor pairs without a loop reach 0.82 of their diagonal mean against about 1.0 in the maps.
- hicrep does not move significantly. At five structures it moved by −0.06 and −0.07 on 3 runs of 9 higher. Part of
  that loss was the noise of five draws.
- hicrep falls on chr1 10 to 15 Mb in all three cells, by 0.09 to 0.22, and rises on chr1 20 to 25 Mb in GM12878 and
  HFFc6 by 0.09 to 0.20. The overlaps across blocks are on chr1 10 to 15 Mb alone, 6.8, 5.2 and 0.1 per thousand.
- The overlaps inside a block rise 2 to 11 times on every run. At five structures the two beads of an overlap were a
  median of 150 kb apart, against 90 kb in the control, and fewer of them were next to an anchor.
- The exponent of the decay falls by 0.04 to 0.12 of that of Hi-C.

The drawn targets fix the anchor pairs and cost overlaps. The rule is not adopted. Open: the cause of the overlaps
inside a block and of the overlaps across blocks on chr1 10 to 15 Mb.

## Trace of the overlaps

`playground/overlap_stages.py` records every call of the numba smooth kernel with its chain before and after, on the
uniform config of GM12878 with the contact cells of half a, four structures, on the numba executors. An overlap is a
pair of beads that are not chain neighbours closer than 0.7 of the median bond, per thousand beads. A close node pair
is two nodes that are not neighbours in the order of the nodes, closer than 1.33 bonds at the start of the stage, per
thousand nodes. The last column is the share of the overlaps at the end of the stage between two stretches of chain
whose end nodes are within three bonds of each other at its start.

| Region | Arm | Stage | Overlaps at the start | Overlaps at the end | Close node pairs | Overlaps between stretches with close ends |
|---|---|---|---|---|---|---|
| chr1 20 to 25 Mb | control | smooth | 1,988 | 835 | 304 | 0.88 |
| | | relax | 1,041 | 47 | 443 | 0.75 |
| | drawn targets | smooth | 2,411 | 1,127 | 873 | 0.89 |
| | | relax | 1,446 | 199 | 669 | 0.77 |
| chr1 10 to 15 Mb | control | smooth | 1,515 | 469 | 115 | 0.93 |
| | | relax | 569 | 8 | 677 | 0.81 |
| | drawn targets | smooth | 1,796 | 615 | 298 | 0.93 |
| | | relax | 772 | 36 | 618 | 0.58 |

The relaxation with every bead free to move, `local_window` −1, ends chr1 20 to 25 Mb at 39 in the control and 157
with the drawn targets, against 47 and 199.

- The overlaps are made at the start of the smooth stage. The chain between two nodes starts on a bridge, and the
  bridges of stretches whose nodes are close cross. The smooth stage removes half of them and the relaxation most of
  the rest.
- Three quarters of the overlaps left at the end join two stretches whose end nodes are within three bonds.
- The drawn targets put two to three times as many node pairs in contact at the start of the smooth stage. This is
  the purpose of the rule. The chain around two touching nodes is left overlapping.
- A relaxation that moves every bead removes a fifth of what is left. The nodes do not move under the centre of mass
  rule, and the stretches at two touching nodes stay crossed.

## Design: a start of the smooth stage clear of the block

Decided by the maintainer on 2026-12-17 after the trace of the overlaps, over free nodes in the relaxation and over
accepting the overlaps.

The coil start of the smooth stage, `start.coil_start`, grows the stretch of chain between two consecutive nodes as a
random bridge at the bond targets. A bead takes, of twenty draws, the one nearest the midpoint of its stretch that is
clear of the beads already placed in the same stretch and its two nodes. It does not see the other stretches. Two
stretches whose nodes the arcs stage placed close are grown through each other, and the trace finds three quarters of
the overlaps that the relaxation leaves between such stretches.

The rule: a bead of the start is clear of every node of the block and of every bead placed before it in the block.

| Part | Rule |
|---|---|
| clearance | every node of the block, and every bead of any stretch or tail of the block placed before it, at the radius of today, `exclusion_radius_smooth` or `exclusion_auto_factor_smooth` times the mean bond target |
| order | the stretches in the order of the chain, then the tail after the last node, then the tail before the first, as today |
| the draws | twenty per bead from the generator of the problem, in the order of today. The rule changes which draw a bead takes, not the draws |
| the choice | the clear draw nearest the midpoint of the stretch, or nearest its node for a tail. A bead without a clear draw takes the draw farthest from every placed bead, as today |
| the end of a bridge | the residual to the second node is spread along the stretch, as today |
| other blocks | not seen. The blocks start in parallel. The relaxation separates two blocks |
| the default chain | the same rule over its anchors |
| the key | a value of `[simulation_arcs_smooth] start`, `coil_clear`, opt in while it is measured. `coil` is not changed and stays byte identical |
| the log | the beads of the block without a clear draw, per block |

The search for the nearest placed bead runs on a hash grid of cells at the radius of clearance, in the numba kernel of
the bridge. A block of 15,000 beads takes 300,000 lookups.

The trial is the nine runs of 5 Mb at twenty structures: `coil` and `coil_clear`, each with and without
`background_draw`, against the readouts of the first trial and the overlaps at the start, after the smooth stage and
after the relaxation of `playground/overlap_stages.py`.

## The trial of the clear start

`slurm/ensemble/node_radius_trace.sh` at 4db26df, arms `clear` and `cleardraw` with `N=20`, beside `cpu` and `draw` at
twenty structures of the first trial, the nine runs of 5 Mb on the numba executors. Means over the nine runs, and the
paired difference from the control with the signed rank test:

| Readout | Control | Drawn targets | Clear start | Clear start and drawn targets |
|---|---|---|---|---|
| two anchors without a loop | 0.22 | 0.82, p 0.004 | 0.24, p 0.43 | 1.04, 9 of 9 higher, p 0.004 |
| loop cells | 2.28 | 2.02, p 0.03 | 2.75, p 0.004 | 2.51, p 0.03 |
| hicrep against balanced Hi-C half b | 0.225 | 0.197, p 0.43 | 0.215, p 0.43 | 0.208, 5 of 9 higher, p 0.91 |
| hicrep against balanced Micro-C | 0.219 | 0.196, p 0.65 | 0.210, p 0.50 | 0.205, 5 of 9 higher, p 1.0 |
| overlaps of chain beads inside a block, per thousand | 13.0 | 93.2 | 3.9 | 9.0 |
| overlaps of anchors inside a block, per thousand | 0.58 | 2.47 | 0.17 | 0.63 |
| overlaps across blocks, per thousand | 0.00 | 1.34 | 0.00 | 0.62 |
| exponent of the decay over that of Hi-C | 0.99 | 0.93 | 0.97 | 0.90 |

On chr1 20 to 25 Mb of GM12878, four structures, `playground/overlap_stages.py`: the clear start begins the smooth
stage with 1,100 overlaps per thousand beads against 1,988 and ends the relaxation with 4.8 against 47. With the drawn
targets it ends with 20.7 against 199. Between 1 and 5 % of the beads of a block find no clear draw.

![The overlaps by stage](figures/tools-check-2026-12-17/overlap_stages.png)

- The clear start with the drawn targets puts the anchor pairs without a loop at 1.04 of their diagonal mean, the
  value of Hi-C and Micro-C, on all nine runs.
- hicrep does not move against either map. Five runs of nine are higher.
- The overlaps of chain beads inside a block fall below the control, 9.0 against 13.0. Overlaps across blocks appear at
  0.62 per thousand on chr1 10 to 15 Mb.
- The exponent falls from 0.99 to 0.90 of that of Hi-C.
- The clear start alone lowers the overlaps of chain beads to 3.9 per thousand and raises the loop cells from 2.28 to
  2.75.

Open: the 21 runs of the tools comparison under both keys, the uniform config and the config of the loops alone.

## The 21 runs under both keys

`slurm/ensemble/arm_tools.sh` at 4db26df with `background_draw` and `coil_clear`, arm `dc` on the uniform config and arm
`loopsdc` on the loops alone, the 21 runs of the comparison on the GPU executors of the redo. hicrep with h 5,
differences paired by run, signed rank test.

![The change of the SCC with both keys per run](figures/tools-check-2026-12-17/both_keys.png)

| Map, 25 kb | Both keys against the uniform config | Both keys against MultiMM | Both keys against cudaMMC |
|---|---|---|---|
| Hi-C half b, balanced | −0.058, 3 of 21, p 3e-4 | +0.018, 11 of 21, p 0.4 | +0.086, 17 of 21, p 0.002 |
| Hi-C half b, raw | −0.023, 6 of 21, p 0.1 | −0.024, 10 of 21, p 0.4 | +0.074, 15 of 21, p 0.01 |
| Micro-C, balanced | −0.071, 3 of 12, p 0.009 | −0.006, 7 of 12, p 0.9 | +0.076, 8 of 12, p 0.2 |
| Micro-C, raw | −0.027, 5 of 12, p 0.6 | −0.045, 4 of 12, p 0.3 | +0.044, 10 of 12, p 0.1 |

At 100 kb on balanced maps the loss is −0.141 on Hi-C half b, p 5e-5, and −0.174 on Micro-C, p 0.007. On the loops alone
both keys move the balanced scores by −0.030 and −0.020, p 0.1 and 0.8.

- On chr1 1 to 60 Mb both keys put the anchor pairs without a loop at 1.03 of their diagonal mean against 0.99 in
  Hi-C half b, and the loop cells at 2.21 against 1.74 and 2.10 in the maps.
- The runs of 5 Mb and 20 Mb have five structures and the run of 60 Mb ten. The draw gives each structure a spread,
  and a pooled map of five structures carries it as noise. At twenty structures the runs of 5 Mb lost 0.017, p 0.91.
- The clear start does not see the other blocks. On chr1 1 to 60 Mb the overlaps across blocks rise from 1.9 to 33
  per thousand beads and those inside blocks from 54 to 93.
- The Micro-C loops placed above the share of moved loops rise from 0.28, 0.53 and 0.51 to 0.35, 0.53 and 0.56 for
  GM12878, H1 and HFFc6. MultiMM places 0.25, 0.16 and 0.15 and cudaMMC 0.14, 0.21 and 0.16.

Both keys stay opt in. They give the contacts of anchors of Hi-C and lower the agreement of a pooled map of five to ten
structures. Open: the trial at twenty structures a run, and a start clear of the other blocks of the chromosome.

## Decisions of 2026-12-17

The maintainer chose the drawn target per structure on 2026-12-17, over a one sided spring and a squeeze side that
does not grow, and the distance of the pair in the start as the source of the draw, over an independent draw per
pair. After the trace of the overlaps the maintainer chose a start of the smooth stage clear of the block, over free
nodes in the relaxation and over accepting the overlaps.

The design of two points per node, decided earlier the same day, is withdrawn: the trace found the background spring
and not the excluded volume.
