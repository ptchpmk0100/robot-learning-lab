# robot-learning-lab

Breadth-first extension of [teleop-il](https://github.com/ptchpmk0100/webcam-teleop-imitation), which is **finished and
frozen**. It lives here as the git submodule `vendor/teleop-il`, pinned to one commit, installed editable
(`uv sync`). Never edit, commit or push inside `vendor/teleop-il`; to take a newer teleop-il, Khoi asks for a bump of
the submodule pointer. Its assets are a symlink to `/home/pmkhoi/webcam-teleop-imitation/assets` (gitignored there).

New code goes in `src/` (package to be created by the first ticket) and `tests/`; import the foundation as
`teleop_il` (Env, evaluation harness, expert, policies, dataset, controller).

## Contracts (inherited from teleop-il; they win over any default)
- Success is read from simulator state, never from a program's status output. A check must fail loudly.
- Seeds: demos and training below 10000; held-out 10000-10099 scored only at named checkpoints (once per chosen
  configuration, never used to choose); development seeds 20000-20099 for everything else. Any new seed block must not
  overlap these and gets a test that says so.
- Every stage writes a new folder under `runs/`; no `rm`, no overwrite in place.
- Every reported number cites the command that prints it; claims are labelled `verified (command, exit N)` or
  `claim (source)`. A claim that rests on a scratch script keeps that script and its command in the repo, or is dropped.
  A number in a commit message is copied from a command run just before the commit; one found wrong is corrected in a new
  commit, not by rewriting history (N1: a quantile gap and a slow-test count were typed from memory).
- Null checks (do-nothing 0/100, random at most 2/100) must pass wherever a new scoring path is added.
- Python commands run as `env -u PYTHONPATH uv run ...`. Local GPU is a GTX 1650 (4 GB): real training goes to free
  Kaggle or Colab (each upload is a fresh ask). No paid compute, no hardware purchase.
- Lint with `env -u PYTHONPATH uv run ruff check src tests scripts` before a commit (ruff is a dev dependency; it found an
  unused import in F1 that reading had missed). Recent code passes; older files may not, so check what you changed.
- A margin or threshold chosen from trials is chosen on its own seed block below 10000 (like `ESTIMATOR_TUNE_SEEDS`), never on the
  seeds that score it; a trial run says so in its result and cannot pass (`--trial N`, J1).
- A diagnostic whose numbers go into the README is kept in `scripts/` with its command in its docstring, not left in a scratch
  folder (see the contract on scratch scripts above).
- A new randomised axis (a stress or physics condition) gets a test that its range changes something measured: values at the ends
  of the range and the default do not all give the same result, or the README says which part of the range does nothing (L1: softness
  below 1 equalled 1.0 at the frozen timestep, found by review, not by the tests; the diagnostic is `scripts/physics_softness_effect.py`).
- A check that reads a file (a sidecar, a manifest, a result) prints FAIL and exits 1 on a malformed file, never a traceback; its
  tests include a malformed-file case (K1: a null entry crashed `check`) for the files it compares against as well as the one it checks (O2: a list as a seed and a seed missing from a fixture both crashed `compare`, found by review). Below the `<!-- label-check -->` line in the README,
  `scripts/check_readme_runs.py` fails a "verified" without `(command, exit N)`. Every field such a check reads is compared with
  an independent source, or the plan says why not (N1: the sidecar's `task` was read and never compared).
- `tools/lerobot_check` is a separate uv project (LeRobot 0.7.0 needs numpy < 2.3, the main env has 2.5): run it with
  `env -u PYTHONPATH uv run --project tools/lerobot_check ...` and never import `lerobot` in the main env.

## Working method
Autopilot, one slice at a time, in this order: A1 stress suite, B2, C1, D2, E1, F1, G1, H1, I1, J1, K1, L1, N1, O2,
P1 (M1 later), then depth. Run `/autopilot` from this folder for each slice; it grills, writes the plan, builds
tests-first, reviews, and stops at its gates. Plans, PRDs, tickets and drafts stay local (`docs/research/` is
gitignored) until Khoi says otherwise. Commit only code, tests, results, models and README.

## Commits
One meaningful commit per logical change (a fix with its test, a new module, a README section), tests green first,
pushed to the working branch as it is made, so the GitHub history reads as what was found and fixed. Never one big
upload. No AI attribution anywhere: no `Co-Authored-By`, no `Claude-Session`, no "Generated with". Before a push run
`git log @{u}..HEAD --format=%B | grep -iE '^co-authored-by|^claude-session|generated with'` and expect no output (match
trailers, not the word "claude": the filename `CLAUDE.md` appears in honest subject lines). Ask first before a force-push, a merge into `main`, or deleting a branch
or repo.
