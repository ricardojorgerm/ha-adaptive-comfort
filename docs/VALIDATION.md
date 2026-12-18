# Live validation checklist

Use this after installing via HACS or manual copy on your Home Assistant instance.

## Install

- [ ] Integration appears in HACS (or manual copy under `custom_components/adaptive_comfort`)
- [ ] Restart completes without errors in the log
- [ ] **Settings → Devices & services → Add integration → Adaptive Comfort** opens the house setup form

## House setup

- [ ] Grid power sensor selected; entry creates successfully
- [ ] House device appears with climate entity and diagnostic sensors
- [ ] `sensor.*_outdoor_effective` shows a value (sensor, weather, or `climatology` source attribute)

## Zones

- [ ] Add zone subentry with 1–3 climate heads
- [ ] Per-head room areas step appears (not a single summed area)
- [ ] Zone device created; entities linked to zone subentry device
- [ ] AC heads receive commands when house climate mode is set to cool/heat/auto

## Unconditioned room

- [ ] Add bathroom (wet room) with optional temp sensor
- [ ] Aux sensor contributes to mode selection (check `sensor.*_dominant_mode` attribute `source` includes fallback when models are cold)

## Multi-split behaviour

- [ ] All heads switch to the same mode (never heat + cool simultaneously)
- [ ] Fan assist: when one room is cold during house cooling, fan-only may run on that head (after coil dry period)
- [ ] **Fan assist** switch disables fan-only commands

## Open windows (optional)

- [ ] Enable **Suggest opening windows** switch
- [ ] With presence on and indoor > outdoor + 2 K: `binary_sensor.*_window_suggestion` turns on
- [ ] Cooling for that zone pauses ~15 min, then resumes
- [ ] Automation from `examples/dashboard.yaml` fires notification (if configured)

## Power shedding

- [ ] Simulate or wait for grid power above 92% of contracted limit
- [ ] `binary_sensor.*_shedding_active` turns on; zones shed in priority order
- [ ] AC restores when power drops below restore threshold

## Diagnostics

- [ ] With two independent room sensors, leave one zone off for 45 minutes. While only the other zone heats or cools with steady compression, check that **House mixing constant k** gains an `exchange_evidence` sample after a full interval with fresh readings. Verify the sign of `last_sibling_minus_room_k` against the room temperatures.
- [ ] Verify that `thermal_intervals.counts.sibling_only` grows independently of the passive count. After restart the closed exchange windows survive and the local off timer begins again.
- [ ] Check the `exchange_estimate` attribute on **House mixing constant k**. Sparse or confounded observations must leave the published rate alone. A validated proposal still needs a later block of quiet readings.
- [ ] After a short, measured whole-house stop, check `learning.joint.cycles` separately from `raw_progress_pct`. A usable trajectory can advance the first counter with no settled intervals. Check retention across restart, door separation and expiration at 14 days.
- [ ] After 12 qualifying shutdowns check `learning.joint.status`, the four later shutdown scores summarized by `wins` and `holdout_skill`, and `confidence_withheld`. Verify that ambiguous decay stays provisional. A validated joint fit may supply passive rates while settled validation is pending. It cannot alone enable COP, moisture learning or predictive actions.
- [ ] After a normal heating or cooling stop, check the per-room decay diagnostics and passive count. A fast decay may allow learning within a 30-minute off cycle. Check `thermal_intervals.last_release` for a settled interval with a residual bound at or below 0.1 K/h. Confirm `settled_released` increases and a later independent shutdown can advance validation. A running compressor, ambiguous head state or a gap in the readings must never qualify a partial interval.
- [ ] In **Automatic**, check that **Predictive readiness** enables only capabilities supported by the current evidence. Switch to **Shadow only** and verify that the next sample shows no enabled capabilities even when some are ready.
- [ ] Reload and confirm the selected mode survives. On upgrade, the former **Efficiency timing** becomes **Automatic**. Partial approvals and **Shadow only** restore to **Shadow only**.
- [ ] Compare **Daily comfort score** with the observed minutes and minutes outside the band. Check energy source and coverage before comparing kWh across days.
- [ ] With the house tracker away, one occupied room sample leaves automatic Away in place. Two consecutive samples in that room clear it. Check the **House occupied** source and the five-minute release.
- [ ] Download diagnostics from integration page; JSON includes `runtime`, `subentries`, model state

## Cold start (first 24 h)

- [ ] Rooms move toward comfort band without manual intervention
- [ ] No rapid head cycling (on periods ≥ configured min-on, default 20 min)
- [ ] Dominant mode reasonable for season (cool on hot day, heat on cold night)

## Log watch

```text
# No recurring errors expected; filter:
logger: custom_components.adaptive_comfort
```

## Release matrix

Every pull request and push to `main` runs `.github/workflows/ci.yml`; a release needs all four green:

| Job | Command |
|---|---|
| lint | `ruff check .` and `ruff format --check .` |
| tests | Python 3.13, `pip install -r requirements_test.txt`, `pytest tests -q` |
| hassfest | `home-assistant/actions/hassfest` |
| HACS | `hacs/action`, category `integration` |

Minimums: Python 3.13 (`pyproject.toml`), Home Assistant 2025.4.0 (`hacs.json`).
`tests/test_architecture.py` enforces the import layers in CI: no Home Assistant import under `core/`, no model module reaching the planner, and no assessment module reaching a command path. Any new core module has to be assigned a layer.

## Reference fixtures

- `tests/fixtures/store_<rev>.json` is the store written by each released revision whose layout changed. Each one was produced by running that revision's `_persist()` on a synthetic one-head zone, so none of them contains field data. `tests/test_store_migrations.py` restores every fixture and checks the documented migrations, including:
  - legacy COP kept for audit only, with bare keys migrated to `cool|…`;
  - removal of charge-inclusive baselines and isolation of anomalous signed slots;
  - legacy fits used only as prior centres, moved to the open regime when the zone has no door sensor;
  - weak legacy drift;
  - settings and guard clocks preserved.

  The same file also tests downgrade from a future checkpoint or section schema.
  `store_b37ae5c.json` exercises the baseline upgrade from schema 2 to 3 with one
  isolated high half hour. The other 47 slots survive. On downgrade, the old reader
  accepts the signed slots and leaves withheld slots empty. Saving in the old version
  drops the quarantine history and pending rises.
  `store_da07833.json` holds a passive fit before the settling-sample bias check. It
  restores with an empty check. The old reader ignores `settling_check`, so a downgrade
  loses the check and proposal metadata.
  `store_46eb4cb.json` contains a previously validated fit with corrected intervals.
  Where the old bias check recorded early samples, their contribution cannot be
  separated from the raw statistics. Retain the combined history with at most one
  provisional observation’s weight, clear dependent delivery, moisture and transient
  summaries, and rebuild validation from raw data. Fits without recorded early samples
  retain their statistics. Downgrading drops the separate response proposal, its prior
  centre and shutdown scores. The previous reader can still solve the raw fit. If
  it saves new mixed history, upgrading again repeats the provisional migration.
  `store_8660015.json` predates the optional `shutdowns` history. Its settled fits and
  proposals survive unchanged. Older aggregate counts cannot reconstruct trajectories.
  The older reader ignores this section and drops it on save. A damaged history resets
  only the affected room and door history. Recompute the estimate from measurements
  on the next sample after restore.
- Before a change to any persisted format ships, add the outgoing release's fixture plus a migration and downgrade test. Never build fixtures from field exports.
- Physics and planning tests use synthetic trajectories (`core/simulator.py`, `tests/thermal_fixtures.py`, `tests/planning_oracle.py`).

## Rollback

Roll back immediately on any of these:

- a missed explicit Off;
- an action taken under Manual;
- conflicting head commands;
- a corrupt fit reaching control;
- a large unexpected temperature excursion;
- an overdue urgent action;
- repeated delivery timeouts.

1. **Disable predictive decisions.** Set **Predictive control** to **Shadow only**. The planner continues scoring and the standard controller handles every action. Manual, hub Off, direction interlocks, timing guards and shedding keep their usual behaviour. The selection survives a restart. A downgrade to `4a76476` reads an unfamiliar `automatic` value as its default **Shadow only**.
2. **Preserve the trace before you restart.** Download the diagnostics. `runtime.operations.trace` holds the last 64 decisions (revision, mode, want, commanded action, pending reason, rollback reason, shed) along with p95/p99 timings. It is kept in memory only.
3. **Leave the rest alone.** Settings, guard clocks and frozen hold references survive restarts. The store keeps a `previous` checkpoint, and a build that finds a newer checkpoint schema falls back to it while keeping the latest user settings (including Off and Manual). Do not roll back to a release with a known broken dispatch path.

Without any user action, predictive stages also withdraw for a tick when any of these holds:

- outdoor or room evidence is untrusted;
- electrical evidence is unqualified;
- the model reports reasons;
- a command is still awaiting acknowledgement.

Manual and Off skip the planner completely. While shedding (or with any other sample fault, such as an unqualified meter or untrusted ambient) the plan is still made and recorded, but every stage is withheld, so commands come from the conservative path. A planning job that runs longer than 2.5 s or fails is discarded and that tick uses the baseline decision. Inference jobs are bounded the same way, and either kind of failure is recorded in `predictive.rollback_reason`.

## Supported diagnostics

The supported export is **Download diagnostics** on the integration entry. It contains:

- `entry_data` and `subentries`, limited to an allow-list of configuration keys;
- `runtime`: settings, power and electrical evidence, COP ledgers (legacy tables labelled audit-only), per-zone model, drift, park and predictor state, actuation status, the assessment and timer advice, and the operations trace.

Before export, `diagnostics.py`:

- drops coordinates, time zone, names and titles, device, unique, area and installation ids, serial numbers, presence configuration, and occupancy or presence history;
- replaces the entry id with `hub`, subentry ids and titles with `room_N`, and every entity id with `entity_N`. The aliases are consistent within one dump, so joins between sections still work, but they do not carry over between dumps.

## Support limits

- With **multi-split** on (the default), all heads in an entry share one compressor direction. A zone that needs the opposite direction gets fan-only at most.
- A grid power sensor is required. Compression is inferred from power, never from `hvac_action`.
- **Automatic** is the default on new installations. Each capability needs per-zone evidence from at least 12 independent events over 4 distinct days, plus bias, skill and calibration checks. A season without that evidence keeps conservative control.
- Hardware assessment and timer advice are read-only: they never send a command, edit a timer or change a decision.
- COP estimates depend on the heat capacity assumed from room volume.
- **Equipment alert** mirrors current assessment findings. Stale or insufficient evidence produces `unknown`. Only a fresh assessment with no detected change produces `off`.

Report issues at https://github.com/ricardojorgerm/ha-adaptive-comfort/issues with diagnostics attached.
