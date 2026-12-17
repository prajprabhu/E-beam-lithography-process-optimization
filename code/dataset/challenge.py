"""The TwinLitho challenge benchmark set (slides 8 and 9; Challenge_statement/TwinLitho_Challenge.ipynb cells 16 to 18).

Three conditions:
  * Held-out layouts : lines, dots, rings with seeds 100-103 (12 layouts), nominal process
  * Unseen bowties   : bowtie seeds 200-207 (8 layouts), nominal process
  * Process shift    : the same 12 layouts, planned with the nominal process and scored with a
                       shifted one (core 1.35 nm, gain 0.87, drift (4, 0) px)
Nominal process = SEM PMMA/Si with drift (2, -1) px.
"""
from dataclasses import replace

import numpy as np

from twinlitho.config import CHALLENGE_DIR, PITCH, SIZE
from twinlitho.sim import Process, geometry

TEST_CASES = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
UNSEEN_CASES = [('bowtie', s) for s in range(200, 208)]
CONDITIONS = ('Held-out layouts', 'Unseen bowties', 'Process shift')
CONDITION_CASES = {'Held-out layouts': TEST_CASES, 'Unseen bowties': UNSEEN_CASES, 'Process shift': TEST_CASES}
NOMINAL = Process(pitch=PITCH, dx=2, dy=-1)                       # SEM PMMA/Si, challenge cell 4
SHIFTED = replace(NOMINAL, dx=4, dy=0, gain=0.87, core=1.35)      # challenge cell 18
CHALLENGE_CSV = CHALLENGE_DIR / 'Baseline_results' / 'benchmark.csv'       # the 128 records behind slide 9


def challenge_target(family, seed, size=SIZE, pitch=PITCH):
    """Binary 80 x 80 target mask of one benchmark layout (same generator and seed as the notebook)."""
    return geometry(family, seed, size, pitch).astype(float)


def challenge_targets(condition=None):
    """{(family, seed): target} for one condition, or for all 20 distinct layouts if condition is None."""
    cases = CONDITION_CASES[condition] if condition else TEST_CASES + UNSEEN_CASES
    return {(f, s): challenge_target(f, s) for f, s in cases}


def condition_process(condition):
    """Process the layouts of a condition are scored with."""
    return SHIFTED if condition == 'Process shift' else NOMINAL


if __name__ == '__main__':
    for cond in CONDITIONS:
        t = challenge_targets(cond)
        print(f'{cond:17s}: {len(t)} layouts, mean {np.mean([m.sum() for m in t.values()]):.0f} target px, '
              f'process {condition_process(cond)}')
