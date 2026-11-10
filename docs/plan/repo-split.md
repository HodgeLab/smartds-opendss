# Plan: split into a base library and per-study repos

**Status:** planned and done 2026-10-02. Decisions: Rob.

## Goal

The SMART-DS/OpenDSS machinery becomes a library the lab can install on its own:
`smartds-opendss`. Each study gets its own repo and imports it. The EV hosting capacity
study (`smartds-ev-hc`) is first. DWC (`dwc-smart-ds`) comes later.

## Decisions

| Item | Decision |
|---|---|
| Base name | `smartds-opendss` (repo and distribution), `smartds_opendss` (import) |
| Base repo | Rename `HodgeLab/dwc-smart-ds` in place. History, branches and issues stay with it |
| Distribution | Git tags only: `pip install "smartds-opendss @ git+ssh://git@github.com/HodgeLab/smartds-opendss@v0.1.0"`. No PyPI |
| Visibility | Private for now (HodgeLab). Going public is a separate decision for later |
| EV-HC repo | `HodgeLab/smartds-ev-hc`, import `smartds_ev_hc`, private |
| DWC repo | `HodgeLab/dwc-smart-ds`, created only once there is DWC code. This ends GitHub's redirect from the old name, so every clone must point at `smartds-opendss` first (Task 5) |
| Customer registry (v2 Task 2.1) | Base: it's dataset knowledge (center-tap partner rule) |
| Indices (v2 Task 3.1) | Base, next to `violations.py` |
| EV loads (v2 Task 2.2) | Split: base gets a generic `add_loads` (adds `Load` elements, tagged with a `load_class`). EV-HC keeps the L1/L2 connection rules |
| Test fixtures | Each repo copies `tests/conftest.py`. The base exports no testing API |
| Merging the substation level | Through a PR into `main`, before anything else |

The split itself writes none of the v2 modules. It only decides which repo they are built in.

**No base change is needed for EV or DWC load.** `circuit.solve_timeseries` accepts any
`Load` in the circuit as long as `LoadSetpoints` has a column for it. A study adds its
elements after `load_feeder` and extends the setpoint frames.

## Tasks

One at a time, reviewed between each.

### Task 1: Substation level onto `main`
- PR #5 (`feature/substation-level` → `main`) is already open, current with the branch
  (`cbbc98d`, 11 commits) and mergeable. Merge it.
- Delete the four remote branches already merged into `main`: `feature/summarize-feeder`,
  `fix/coordinates-behind-open-ties`, `fix/disabled-elements-and-islands`, `v1-library`.
- `docs/plan/v2-ev-hosting-capacity.md`, `scripts/substation_headroom.py` and this plan
  are untracked. They stay on disk until Tasks 2 and 4, so nothing may run `git clean`.

**Verify:** full `pytest` on `main` with the dataset mounted.

**Done 2026-10-02.** PR #5 merged (`f58b5c2`) and the merged branches deleted. Verified by
tree identity instead of a test run: `main` had no commits since the branch split, and
`f58b5c2` and the tested `cbbc98d` share tree `cb29403`, so the code is byte-identical.
The full data-dependent suite runs in Task 2, where the rename touches every import.
Only one test is marked `slow`; most of the run time is in `needs_data` tests that
solve circuits.

### Task 2: Rename the package
- `git mv src/dwc_smart_ds src/smartds_opendss`, then update every import and
  `:mod:`/`:func:` reference in `src/`, `tests/` and `scripts/` (27 files).
- `pyproject.toml`: name, description, URLs. Drop `ipykernel`, which a library
  shouldn't force on its users.
- **Cache location** ([circuit.py:34-35](../../src/smartds_opendss/circuit.py)):
  `DWC_SMART_DS_CACHE` → `SMARTDS_OPENDSS_CACHE`, `~/.cache/dwc-smart-ds` →
  `~/.cache/smartds-opendss`. No guard for the old variable: Alpine has never run this
  repo and nothing local sets it (decided 2026-10-02).
- README: retitle, describe the repo as the base library, remove the DWC section, add
  install-from-tag instructions. Update the paths in `.claude/CLAUDE.md` and
  `docs/plan/v1-library.md` (keep the latter's title, which is historical).
- `.claude/CLAUDE.md` stays untracked (decided 2026-10-02). Its paths are updated
  locally only.
- Commit this plan here: it records how the base came to exist.

**Verify:** full `pytest` passes. `grep -rI "dwc_smart_ds\|dwc-smart-ds\|DWC_SMART_DS"`
finds only the historical title and this plan.

**Done 2026-10-02.** 258 of 262 tests pass: 198 pure-logic tests (2 s) and 60
`needs_data` tests (14 before the run was stopped, 46 in a rerun of 22.6 min). The 4
tests in `TestEveryScenarioRuns` (`slow`) were skipped by choice: they re-check numbers
the rename can't change. The colormap names `dwc_*` also became `smartds_*`; only
`.name` changes, since they aren't registered with matplotlib. `altdss`, `scipy` and
`fastparquet` have no importers but stay for now (Rob). The old 419 MB cache at
`~/.cache/dwc-smart-ds` is left in place; the new location rebuilds from scratch.

### Task 3: Rename the repo and tag `v0.1.0`
- Rename `HodgeLab/dwc-smart-ds` → `HodgeLab/smartds-opendss` (Rob, or `gh repo rename`
  once Rob confirms).
- Right away, `git remote set-url origin git@github.com:HodgeLab/smartds-opendss.git`
  on every clone. Rename the local directory too.
- Replace the local virtualenv `dwc-smart-ds-env` with `smartds-opendss-env`
  (`pyenv local` it, then `pip install -e ".[dev]"`). `.python-version` is gitignored,
  so this is local only.
- Tag `v0.1.0` on `main` and push the tag.

**Verify:** in a fresh venv, `pip install "smartds-opendss @ git+ssh://…@v0.1.0"`, then
`import smartds_opendss` and a `run_feeder.py --peak-snapshot` smoke run against the
installed copy, not the checkout.

**Done 2026-10-02.** Repo renamed (still
private), remote on SSH (`git@github.com:HodgeLab/smartds-opendss.git`; Rob's GitHub key
is `~/.ssh/id_ed25519`). Version bumped to 0.1.0 (`816bd53`), tagged `v0.1.0` and
pushed. A fresh venv installed it from the tag over SSH and reported version 0.1.0 from
site-packages. Run from outside the checkout, `run_feeder.py --peak-snapshot` on
`p31udt6339` at `solar_high_batteries_none` reproduced the documented deviation
(circuit power +6.910%, losses −5.854%) in 36 s, which includes building the new cache.
Local directory renamed, `dwc-smart-ds-env` replaced by `smartds-opendss-env` with an
editable install, and Claude's per-project memory copied to the new path.

### Task 4: Create `smartds-ev-hc`
- New private repo with `pyproject.toml` depending on `smartds-opendss @ …@v0.1.0`,
  plus `src/smartds_ev_hc/`, `scripts/`, `tests/` (with the copied `conftest.py`) and
  an untracked `.claude/CLAUDE.md`.
- Dev setup: `pip install -e ../smartds-opendss` on top, so base changes are picked up
  without retagging. Any run whose numbers go into the paper uses a pinned tag.
- Move in `docs/plan/v2-ev-hosting-capacity.md` and `scripts/substation_headroom.py`
  (switch its imports to `smartds_opendss`).
- Rewrite the v2 plan's §3 architecture table to show which repo each module lands in,
  per the decisions above.
- Its CLAUDE.md points to the base README's dataset gotchas instead of restating them.

**Verify:** `substation_headroom.py` from the new repo reproduces
`results/p15uhs0_1247/headroom_analysis/` exactly.

**Done 2026-10-02.** `HodgeLab/smartds-ev-hc` created (private) at
`~/projects/smartds-ev-hc`, first commit `e71ddee`. Its venv `smartds-ev-hc-env`
installed the base from the `v0.1.0` tag, then the editable `../smartds-opendss` over it.
Run from the new repo, `substation_headroom.py` wrote `headroom.csv` and `taps.csv`
byte-identical to the reference (2 min 56 s). The reference folder's third file,
`p15udt24_distribution_transformers.csv`, came from a later, separate analysis, not
this script. The two moved files were removed here. The v2 plan's §3 marks
`SubstationCase` and `attribution.py` as already done in the base. VS Code activates
the base's venv in its terminals ahead of pyenv's shims, so `.python-version` in the
new repo is ignored there: call `smartds-ev-hc-env`'s Python by path, or open the new
repo in its own window.

### Task 5 (later, before creating `dwc-smart-ds`)
- `git remote -v` on every clone (laptop, Alpine): none may still say `dwc-smart-ds`.
- Then create the DWC repo the same way as Task 4.

**Done 2026-10-02**, as scaffolding ahead of any DWC code (Rob). No clone on the laptop
has a remote on `dwc-smart-ds`, no file outside the split repos names it, and no pyenv
env still has the old package installed; Alpine has no clone (Rob). `HodgeLab/dwc-smart-ds`
created (private) at `~/projects/dwc-smart-ds`, first commit `3e2697d`: the Task 4
layout, an empty `src/dwc_smart_ds/` (the old base import name, reused on purpose) and
the `v0.1.0` pin. Its venv `dwc-smart-ds-env` installed the base from the tag, then the
editable checkout over it. DWC load profiles will come from `HodgeLab/ctm-for-dwc`.

## Ongoing

- The base follows semver 0.x. Bump the minor version whenever a change breaks a
  consumer.
- A change a study needs in the base: commit and test it in the base, tag it, bump the
  study's pin.
