# Agent instructions

Read [PROJECT_STATE.md](PROJECT_STATE.md) before doing anything. It holds the scoreboard, the evaluation rules, the environment pitfalls and the list of experiments already tried.

The rules that matter most:
- Make every choice on validation using molecule-grouped folds. Run the Table 3 `paper` stage once, after freezing, and never tune on it.
- On this Windows ARM64 machine, set `NUMBA_CPU_NAME=generic` before importing numba.
- Never edit existing `results/*.json` and never delete `../../work` caches.
- After finishing an experiment, update PROJECT_STATE.md and commit negative results too.
