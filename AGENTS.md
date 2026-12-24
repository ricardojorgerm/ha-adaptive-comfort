# AGENTS.md — working on ha-adaptive-comfort

Guide for AI agents (and humans in a hurry) contributing to this codebase.

## What this is

A Home Assistant custom integration (`custom_components/adaptive_comfort/`) that acts as a
self-learning whole-home thermostat for multi-split AC systems. It learns each room's passive
thermal rates (1R1C fits with outdoor + house-mixing coupling), runs them inside one coupled RC
house model that forecasts, scores its own forecasts, disaggregates AC power from a
whole-house meter, and coordinates AC heads for comfort and efficiency.

## Architecture — the one invariant that matters

**`core/` is pure Python. Everything else is the HA adapter layer.**

- `core/` imports nothing from Home Assistant and must stay that way. All physics, estimation,
  and decision logic lives here so it can be unit-tested without an HA harness.
- `tests/test_architecture.py` enforces core layers (Map headings) over the **transitive**
  import graph: model never reaches planner or assessment; assessment never reaches planner or
  actuator, nor names `Command`/`tick`/…. A new core module must be added to `LAYERS`.
- `coordinator.py` (the runtime) samples, learns, persists and owns the one control entry,
  delegating inference/scoring to `prediction.py`, advisories to `advisory.py` and head I/O to
  `actuation.py`. Every 60 s it builds a `HouseSnapshot`, calls `controller.tick`, and
  delivers the returned `Command`s.
- Entity platforms (`sensor.py`, `binary_sensor.py`, `switch.py`, `number.py`, `select.py`,
  `climate.py`) are thin views over the runtime's state; they contain no logic.

If you find yourself importing `homeassistant.*` inside `core/`, you are in the wrong layer.

## Resilience to disturbances

Assume **any sensor** can be noisy, biased, delayed, stale, unavailable or wrong.
Design every feature to degrade gracefully. Isolate unreliable inputs, preserve valid
history and keep independent work running. A single suspect reading should not restart
a whole learning window or control cycle. Carry forward established state only while it
remains credible. Never treat missing data as a measurement or mask a real change.
When uncertainty grows, fall back conservatively, keep safety protections intact and
recover automatically when reliable evidence returns. Make degraded behavior visible
and test both disruption and recovery.

## Core truths of control

The owner's rules. `tests/test_core_truths.py` enforces them; do not trade them away.

1. **Position in the band drives output.** Leaning to the under-conditioned edge raises it,
   leaning to the other lowers it. One rule for every running head, one writer (`tracker`).
2. **Run on while it can, else cycle.** Cycling follows from a *proven* lowest output that
   still over-conditions the room, or from measured cost (`strategy`).
3. **Start gently, step up by room latency**, only while the room does not answer.
4. **A gentle request is not a gentle start.** Start draw and usable depths are measured.
5. **Efficiency is Wh per room-hour inside the band**, restarts included. Never assume a COP.
6. **Reversing is the last resort. A power limit is a pause**, not a decision to stop.
7. **Rooms state need (`need`), the house resolves it (`house`)**: the fewest heads that keep
   the rooms comfortable. An empty room may run on past its edge when that saves a restart.
8. **Fans share before heads start**, only from a source known to help, and only while the
   room measurably gains.

## Map

| Path | What lives there |
|---|---|
| **core: model layer** | |
| `core/model.py` | The single forward model: air + storage nodes, room links, aux boundaries, delivery paths, moisture, state filter. `observe` (only learner) / `forecast` (pure) / `passive_drift` (diagnostic) share one step. Passive rates come from `ThermalModel` (`PassiveRates.from_thermal`), never re-fit here. |
| `core/rc_network.py` | Exact propagator for a symmetric thermal RC network. |
| `core/linalg.py` | Small dense kernels (eigh, phi-functions, Cholesky, bounded LM MAP). |
| `core/stats.py` | Bounded, exponentially forgotten sufficient statistics. |
| `core/thermal.py` | Per-zone `ThermalModel`: a `PassiveFit` per door regime, `free_float_rate`, `sensible_power_w`, `q_transient`, solar/rain `q_eff`, `outdoor_airflow_m3h`, prior `c_eff_wh_per_k`, delivery evidence, zone COP. Qualified intervals enter `observe`. Whole quiet curves enter `ShutdownFit.observe`. |
| `core/passive_fit.py` | Passive 1R1C parameters: regularized fit, held-out promotion, validation, quarantine; `confidence()` / `stage` = fit maturity. |
| `core/learning.py` | Owner-facing `LearningMonitor`: why passive learning is waiting (`LearningState`), validation progress, and `Attention` only for persistent actionable faults (15 min input dwell, repeated rejections, 24 h without quiet periods). Read-only; never feeds control or learning. |
| `core/thermal_intervals.py` | `ZoneIntervalBuilder` classifies ~5 min intervals as `PASSIVE`, `SIBLING`, `DELIVERY`, `TAIL` or `UNSUPPORTED`. |
| `core/tail_decay.py` | Per-room step response after verified compressor shutdown: fast coil + slow fabric residual, settle verdict (withdrawn by a later slow tail), `residuals()` corrections for passive training. |
| `core/shutdown_fit.py` | Per-door passive and two-mode decay estimation across whole quiet curves, tested on later shutdowns. |
| `core/exchange.py` | `ExchangeHistory` keeps up to 288 paired observations per off zone while one other zone conditions. |
| `core/mixing.py` | Per-door mixing estimates from paired histories, checked on later runs before quiet validation. |
| `core/delivery.py` | Sign-checked AC response per interval, mode-split episode ledgers, prior-scaled `CopEstimate`. |
| `core/response.py` | Delivery path (delay, ramp, coil store, duty), timing posteriors, episodes; owns `Direction` / `ZoneMode`. |
| `core/moisture.py` | Zone moisture balance; indoor generation learned on qualified passive intervals (outdoor ACH only). |
| `core/predictor.py` | `PredictorScorer`, the one forecast-skill pipeline: factual scores per (zone, `Phase`, direction, horizon) vs persistence; `late` / `missing` / `interrupted` / `counterfactual` / … counted, never scored. |
| `core/cop.py` | House COP windows (`CopAccumulator`), mode-split `CopLedgers` (`by_band` is the only part that decides); legacy tables audit-only. |
| `core/power.py` | `signed_load_w`, compression evidence (`ElectricalTracker`), `StartCounter` (starts and their peak draw), `EnergyMerge`, `BaselineModel`, `DrawEstimator`, allocation, shedding math, `outdoor_band()`. |
| `core/ambient.py` | Ambient vs equipment-biased outdoor (Kalman over the outdoor-unit probe's bias and weather), forecast prior, unconditioned-room boundaries. |
| `core/source.py` | Source validity (`Observation` + `Quality`) and age / cadence (`SourceTracker`). |
| `core/room_evidence.py` | `RoomEvidence` per zone (runtime, not persisted): distinct report times only, isolated-spike suspects, `EvidenceView.level` (control reading), `crossing()` confirmation, Theil-Sen `trend()` with sigma. Per-source history survives switches and dropouts. |
| `core/presence.py` | Room debounce and house presence. Two consecutive occupied samples in one room can override tracker Away until vacancy. |
| `core/park.py` | Learned positive-depth ("parked") behavior per direction (`ModeParks`). Two axes: thermal class from extraction (`idle` ≤25 W, `residual` ≥60 W, else `unknown`; not fan watts) and electrical (below `fan_floor_w(N)` = fan-type, no compression). |
| `core/drift.py` | Per-head internal-sensor offset by state and phase; room-reading fusion; *fallback* translation. |
| `core/rls.py`, `core/series.py`, `core/psychro.py` | RLS + box-ridge solver; time-series ring buffer; psychrometrics. |
| `core/persisted.py` | Section-wise decode helpers for learner state. |
| **core: planner layer** | |
| `core/controller.py` | `tick(snapshot, state, planner=None) → Decision`: phase order only. `settle_context` → hands off (Manual / Off) → regime, windows, shedding → `house.decide` → `consult_planner` → `share_fans` → direction → `_emit_zone`. Also `enter_manual`, `disable_zone`. Import every other name from the module that owns it. |
| `core/election.py` | Comfort bands, `_confirm_crossings`, house direction election (`settle_context`). |
| `core/need.py` | `Need`: one room against its band in one coordinate for heat and cool (`level`, `under`, `over`, `aim`); `wants_run`: observed need or a trusted forecast. |
| `core/house.py` | House level: who runs, each `Run`'s aim, when a run ends (`_stop_reason`), cycling, handing over, covering, the empty-room allowance, resuming after a power limit. |
| `core/tracker.py` | Room level: the only code that moves a running head. `lean` (the step rule), `response` (evidence since the change), `lowest_output`, cutoff memory, start depths, refresh. |
| `core/fan_sharing.py` | Fan-only on a switched-off head, from its own warm (measured-cold) coil or the house air. |
| `core/night.py` | Night noise per room: `quieter` (bank, wider band) and `silent` (never at night). |
| `core/strategy.py` | `StrategyLedger`: always-on record of Wh per comfortable room-hour by weather and strategy; picks the day's strategy. |
| `core/plan_seam.py` | Where `planning.py` may replace the first run / stop action. |
| `core/windows.py`, `core/shedding.py` | Window suggestions and their grace; contracted-power shedding. |
| `core/tick_context.py` | `Context` / `Bands` settled once per tick and the `Dispatch` command collector. |
| `core/planning.py` | Receding-horizon planner over `model.forecast` (`PlanReview`); gates `skill_gate` / `passive_gate` / `zone_gates` / `enabled_stages`; never mutates state. |
| `core/comfort.py` | Bands, presets, envelope, demand setpoints, `effective_zone_occupied`, `forecast_trusted`, mode arbitration (`dominant_mode`). |
| `core/cop_timing.py` | COP-timed efficiency-band widen (center fixed): *learned* band COP vs forecast, hysteretic `cop_widen_k`, Boost stretches only the conditioning edge. No assumed COP. |
| `core/regime.py` | Operating regime: `ventilate` / `continuous` / `cycling`, 15 min dwell, night-ventilate gating. |
| `core/advice.py` | Diagnostic min-time advice: re-plans with one user timer relaxed; cannot command. |
| `core/daily.py` | Read-only daily zone-minutes, AC energy and Wh per comfortable room-hour. Uses the controller's base bands and `comfort.path_excursion`. |
| **core: actuator, assessment, kernel** | |
| `core/plant.py` | The one owner of timing guards: plant run clock / `plant_min_on`, per-zone start / stop legality. |
| `core/heads.py` | `house_action`, the `Delivery` state machine (waiting → pending → confirmed / mismatch / timed_out / rejected), `direction_interlock`. |
| `core/direction.py` | Shared-compressor direction reconciliation (switch / stop / hold) and `hub_off`. |
| `core/head_depth.py` | The 0.5 K depth grid and its limits; `set_depth` (called by `tracker` alone) and `release_hold`. |
| `core/assessment.py` | `PassiveAssessment`: read-only equipment assessment → findings. |
| `core/assessment_segment.py` | Episode segmentation from shared electrical evidence. |
| `core/assessment_match.py` | Covariate matching vs reference episodes, day-block bootstrap. |
| `core/assessment_integrity.py` | Meter counter / telemetry cross-checks. |
| `core/assessment_types.py`, `core/assessment_codec.py` | Assessment records and their validating JSON codec. |
| `core/types.py` | Shared dataclasses: `Settings`, `ZoneSnapshot`, `ModeInputs`, `HouseSnapshot`, `Command` (signed `head_depth_k` only — HA/COP still use the token `"park"` for d>0), `ZoneState` (one room's controller memory, incl. its `HeadSetting`), `ControllerState` (house-wide + `zones`, persistence), `HeadObservation`, `Decision`. |
| `core/numeric.py` | Finite-number guards; the one owner for every layer. |
| `core/simulator.py` | Test-only `SimHouse` (1R1C truth) and `OracleHouse` (closed-loop oracle). |
| **adapter** | |
| `coordinator.py` | Runtime: sampling, `_update_estimators`, persistence (`_persist`/`_restore`), the one control entry `_async_control_locked`, bounded executor jobs, diagnostics. |
| `prediction.py` | HA sample → model inputs; `infer` (observe + all-off forecast), scorer `score` / `register`, `passive_trusted`. |
| `advisory.py` | Runs assessment and timer advice on the 60 s sample; no path to actuator or controller state. |
| `actuation.py` | `Actuator`: per-head links (observation, `Delivery`, frozen hold reference), `Authority` (`adaptive` / `stop_only` under hub Off / `none` under Manual), stop-before-start ordering, interlocked direction starts, causal confirmation from head reports, persisted frozen refs. Never retries on its own clock. |
| `head_frame.py` | The **only** room→head setpoint translator: `translate(command, observation, frozen, limits, fallback)` → `HeadTarget` per head; `annotate` fills achieved depth / saturation / `reanchor_due`. `DeviceLimits` quantizes and clamps. |
| `intent.py` | `UserIntent` (mode + target + preset + settings edit as one revision) and `IntentQueue` (monotonic revisions; ordinary edits coalesce; hub Off is a barrier). |
| `readings.py` | The one HA state → qualified `Observation` reader. |
| `checkpoint.py` | Settings save / validated restore, section isolation, config fingerprints. |
| `storage.py` | Atomic store with a `previous` rollback checkpoint. |
| `telemetry.py` | Optional coil / compressor sensors: assessment corroboration, and `read_coils` for fan sharing. |
| `operations.py` | In-memory timings and decision trace. |
| `presence.py`, `fans.py` | HA state readers for presence and ventilation fans. |
| `diagnostics.py` | Anonymized diagnostics export. |
| `config_flow.py` | Hub entry plus zone / unconditioned-room subentries. |
| `select.py` | `predictive_control` exposes `automatic` (new-install default) and `shadow`; `night_noise` per zone. |
| `climate.py`, `sensor.py`, `binary_sensor.py`, `switch.py`, `number.py`, `entity.py` | Hub climate, sensors, switches, tunables; entity bases. |
| `__init__.py`, `const.py` | Entry setup / unload; constants. |
| `tests/` | Pytest suite. `conftest.py` loads `pytest-homeassistant-custom-component` for the whole suite; most `core/` tests do not exercise HA APIs. |

## Key semantics and unit conventions (violating these breaks physics silently)

- **Temperatures are °C; deltas are K. Power is W; energy is Wh (capacitance `c_eff_wh_per_k`).**
- **Two coordinate frames for setpoints.** The controller thinks in *room frame* (external
  sensor). Heads regulate on their *internal* sensor, which reads ~3 K low while cooling
  (supply-air contamination). Translation between frames happens **only** in
  `head_frame.translate`, once per physical head — either dynamically (signed
  head depth: cool `internal + depth`, heat `internal − depth`; negative = chase
  track, positive = hysteresis hold). **Positive depth is a frozen device SP,
  per head**: do not re-anchor `SP = internal + depth` against a falling
  supply-air reading (West 22.9 → 21.0). While depth is unchanged each head's
  emitted SP stays at *its own* last commanded value. When depth steps, each
  head moves by Δdepth from its own reference (mirrors at 20 / 24 °C + 1 K cool
  → 21 / 25 °C, never a shared zone SP). Carry the rounding remainder between
  steps so a device accepting only whole degrees can accumulate half steps.
  A clipped hold carries the unexpressed part too, so stepping back starts
  from the intended reference. The carry is saved with the frozen reference
  (optional `rounding`). After a restart, use the saved physical target as the reference. On a
  chase, quantization must stay on the demand side where the device allows.
  A reference is kept per head and mode
  only after a hold send or a no-write hold confirmation; any non-hold target
  (chase, off, other mode), a rejected send, or Manual drops it (the next hold
  re-anchors on internal). Negative depth
  re-anchors every `COMMAND_SPACING_S`, or after `HEAD_REANCHOR_MIN_S` when a
  head reports `reanchor_due` (`|device_SP − ideal| ≥ REANCHOR_EPS_K`; on a
  device coarser than that, the unquantized ideal must be a step plus
  `REANCHOR_EPS_K/2` away, so a wobbling reading never re-sends each minute).
  An unchanged hold is re-requested on spacing only after a head reports
  `delivery_failed` (timed out, rejected, contradicted); confirmed heads get
  no second write.
  `saturated` flags a target the device range clipped; a mirror's +2 and −2
  errors are reported per head and never averaged. Static
  `DriftEstimator.offset(state)` is the fallback. Never translate anywhere else.
- **One forward model.** `core/model.py` is the only forecaster; planner, mode integrals,
  scorer and assessment all consume it. `ZoneSnapshot.free_float` / `pred_60m` are its hourly
  all-off forecast (`prediction.infer`). Never add a second integrator.
- **`sensible_power_w` is signed**: negative while cooling. It is
  `c_eff · (dT/dt − free_float_rate)` with the passive rates the model forecasts with, so
  standing load / COP / park extraction agree with it. `C_eff` is a volume prior, never
  learned: derived watts are prior-scaled. Only whole-plant quiet intervals train the fit.
  Switching off is a step: a room with a residual record (`TailDecay`, from a measured
  quiet start on an external sensor) fits `drift + B·e^(−t/τ)` over its whole quiet period
  (≤ `MAX_RECORD_S`). A quiet interval on the record waits `SETTLING_RELEASE_S` or the
  record's end. At release, recheck the original settle verdict and bound residuals
  under both fast and slow decay. Measured intervals can qualify before 45 minutes
  when the residual bound is at most `RATE_TOL_K_H`. Weight them by the remaining
  uncertainty. Only without a measurable record does raw learning wait for
  `PASSIVE_SETTLE_S` or the learned coil wait if longer.
  Only raw intervals enter passive statistics, validation, moisture and `q_transient`.
  Corrected intervals inform a separate, time-weighted prior centre only. Its candidate
  uses the ordinary raw statistics and prior precision, and must win on at least two
  later measured shutdowns and across the holdout block. Once a block closes, remaining
  raw intervals on that same curve may train the next candidate but cannot score it.
  `SettlingCheck` suspends proposals when corrected and raw innovations disagree.
  Idle beside a running sibling cannot qualify.
- **Joint shutdown learning** keeps up to 36 independent whole quiet curves per door
  regime for 14 days. The optional `shutdowns` checkpoint stores compressed observations.
  Recompute fits in the bounded executor after restore or a history change. Train on
  at least eight curves, projecting out each stop’s offset and two signed amplitudes for
  every shared decay-time pair. Keep the four latest curves out of fitting. Estimate
  local residuals from each test prefix and score its remainder against the prior and
  persistence with observed boundary conditions. Unidentified or failed estimates cannot
  supply rates. A validated joint fit supplies passive parameters until the ordinary
  raw fit validates (including after a `no_skill` or revoked assessment). Keep raw statistics, delivery and COP
  gates, moisture, transient gains and forecast skill independent. Joint maturity cannot
  narrow forecast scenarios. The two decay times describe the whole room response and
  never set compressor timers or replace delivery-path constants.
  `DELIVERY`/`TAIL` become sign-checked `delivery` evidence. `q_transient` is never fit.
- **Inter-room observations** start after the local heads have been off for `PASSIVE_SETTLE_S`.
  `SIBLING` needs distinct external room sensors, stable paired observations and qualified
  compression with exactly one other zone conditioning. The optional `exchange` checkpoint
  keeps only closed windows. A validated mixing estimate can centre a challenger’s
  `k_mix` prior using the same quiet statistics as the ordinary fit. The challenger
  must beat both the incumbent and the ordinary fit on the next quiet block.
  Never add sibling rows to quiet statistics, moisture, delivery or COP.
- **Two kinds of trust — never conflate them.** Fit maturity (`ThermalModel.confidence`) is
  a diagnostic sensor only; no control path reads it. Forecast reliability is factual skill in
  `PredictorScorer` (forecasts resolve *before* estimators learn the sample), judged by
  `planning.skill_gate`. `ZoneSnapshot.free_float_trusted` = `planning.passive_gate`, read
  only via `comfort.forecast_trusted`: untrusted zones get the conservative observed-demand
  policy (no speculative starts, opposite-mode changes or fan assist).
- **Predictive capabilities require Automatic and sufficient evidence.** `automatic`
  approves all stages and `shadow` approves none. On restore only `automatic` and the old
  `efficiency_timing` allow automatic control. `planning.enabled_stages` checks `zone_gates`
  and prerequisites for each capability. Start timing and coordination independently
  require stop/hold. Efficiency timing requires both. `_planning_faults` withhold all.
  The planner runs only on a fresh 60 s sample under
  `Authority.ADAPTIVE`, on a deep-copied `ControllerState` with a 2.5 s bound (else the
  baseline tick). Every decision path works on a private copy; the state, the
  zone-disable edges and the consumed-sample marker commit together only when
  the decision is still current. The planner judges the active band (COP widen
  included); its skill gate keeps the base half-band. A first action differing from the baseline needs its `required_stage`.
  **Shadow = commands identical to the conservative path**; the plan is still recorded.
  Guards, interlock, shedding, Manual and hub Off apply downstream of any plan.
- **Multi-split constraint**: all heads share one compressor mode. Opposite-demand zones can
  only get `fan_only` (fan assist), and only after `COIL_DRY_S` — running a fan over a wet
  coil re-evaporates condensate and undoes latent work already paid for.
  The direction interlock never clears an unknown or opposing selection on a
  timeout. An unavailable head counts as clear only when its last confirmed
  selection was off, fan or the same direction, it was lost under
  `LOST_CARRY_S` ago, and no unconfirmed command was sent to it
  (`lost_compatible`). Planning a start and sending it apply the same gate.
  Every directional send is also remembered on the head link
  (`unresolved_directions`) until a later report settles it: a confirmed later
  send, the sent direction itself, or any report `ACK_TIMEOUT_S` after it.
  Manual, hub Off, a superseded target or a rejection drop the *request*,
  never this memory.
- **Door regimes**: `ThermalModel.fits[door_open]` holds separate `PassiveFit`s. A regime without
  raw samples or an active joint estimate *reports the other regime's fit* (`_fit` fallback); `fit_is_fallback()` tells you
  whether you're looking at learned or borrowed numbers. Diagnostics expose this flag —
  keep it honest. **No door sensor → assume open** (inter-room mixing by default); on
  restore, closed-fit history migrates into open when open is still empty.
- **COP is aligned ratio-of-sums windows** (`core/cop.py`): delivered thermal Wh /
  qualified electrical Wh over 10–30 min where every zone's delivery intervals and the
  electrical evidence align; otherwise discarded with a `Rejection` (idle, conflict, lag,
  wrong direction, latent unknown, `LOW_POWER` < `MIN_MEAN_POWER_W`, …), never published.
  Values are C_eff-prior-scaled estimates, not measured COP. Qualified `CopLedgers`
  (persisted as `qualified_cop`, schema 5) are **mode-split** (`cool|…` / `heat|…`) so
  seasons never mix: `heads` `"{mode}|{n}"`; `banded` `"{mode}|{n}|{band}"` with bands from
  `power.outdoor_band()` (mild/warm/hot, trusted ambient only); `state`
  `"{mode}|{conditioning|park|mixed}"` from signed depth (`depth_k ≤ 0` → conditioning,
  `> 0` → park); `depth` `"{mode}|{±0.5}"` learns chase / zero-hold / hysteresis COP on
  the continuum grid. Pre-qualification `cop_table*` (`cop_schema` ≤ 4; schema 2 bare keys
  → `cool|…`) restore **audit-only** and never decide. Band COP (`CopLedgers.by_band`, ≥
  `HINT_MIN_WINDOWS`) reaches the controller per direction as `ModeInputs`
  (`snap.inputs_for(mode)`); a direction without a record has no evidence. Windows file
  only when an active head reports the matching `hvac_action` (`cop_sample_mode`) — mode-change
  lag skips the row rather than contaminating the other season. Head count and
  weather stay confounded inside a mode (3 heads ↔ hot afternoons) — never draw
  head-count conclusions from the unbanded table alone. No head-count or
  depth COP decides anything: the fewest heads that keep the rooms comfortable run.
  Eco/Away wait
  **to start** until every zone needs conditioning (`energy_wait`); a room more than
  `OVERRIDE_DELTA_K` out does not wait. House envelope is
  `target ± (band_k + 3)` (default **18.9–26.1 °C**).
  Warning-band shed stays over `SHED_SUSTAINED_S` (30 s); critical/urgent is
  immediate.
- **Persistence**: everything that must survive a restart goes through `coordinator._persist()`
  / `_restore` and the `to_dict`/`from_dict` pairs; restore is per section
  (`checkpoint.section`, `persisted.decode`), so one corrupt section resets alone. New
  per-room controller state: a `ZoneState` field (`state.zone(zid)`), plus a `_STORED` row in
  `core/types.py` if it must survive a restart (stored as per-field `zone_*` maps). New
  house-wide state: `ControllerState` field + `to_dict` + `from_dict`. New setting: the `Settings` field
  persists automatically (`checkpoint.settings_dict`), but `checkpoint.restore_settings` only
  restores bools, `_RANGES` numbers and named cases — add a validator or it silently resets —
  plus the switch/number/select entity if user-facing. A changed config fingerprint
  (`checkpoint.fingerprints`: zone, ambient, meter) drops only the evidence tied to it, plus
  model, scorer, assessment, advice and `qualified_cop`. Before changing a stored format, add
  the outgoing release's `tests/fixtures/store_<rev>.json` with a migration + downgrade test
  (`tests/test_store_migrations.py`); `storage.py` keeps a `previous` checkpoint for
  downgrade, and `docs/VALIDATION.md` holds the release matrix and rollback. Baseline schema 3
  retains signed slots, quarantined values and pending rises. Screen schema 2 signed slots
  once for isolated highs on upgrade. Discard earlier charge-inclusive baselines.

- **Head depth is a signed 0.5 K continuum and the one control variable.**
  Cool device setpoint is `internal + head_depth_k` (heat: `internal − depth`).
  Negative = live request past the reading, `0` = at the reading (rounded to the demand
  side when the device cannot express it, or one of two mirrored heads never starts),
  positive = a frozen setpoint on the satisfied side. **The sign is not on/off**:
  crossing zero never stops a head. `tracker` owns the setting; `house` owns on/off.
  **One step at a time** (`_decide` → `lean` → `stepped`), only after a response wait
  since the last change (`ZoneState.delay_s` + trend span, 5–14 min, 8 min until learned; once
  learned, as early as 4 min for a movement 3 sigma clear of its noise: `Timing`) or since the
  compressor resumed from a pause, and only on reports that arrived since. The aim is the
  band middle (hold edges for banking, Quieter, COP timing and Away). A confirmed shortfall
  of `large_k` goes straight to the gentle request, never deeper.
  **Lowest output** (`lowest_output`) is evidence, never a prior: the deepest grid step
  (3.5 K heat, 3 K cool), a depth seen to move no heat (`park.depth_is_idle`), the owner's
  minimum draw, or the remembered *reading-to-setpoint gap* that stopped the compressor
  (`ZoneState.cutoff`, 24 h, learned solo from a settled stop within 20 min of a step down).
  The gap, not the depth: a head stops far below its setpoint and restarts much higher.
  A frozen setpoint only ever moves by the step (`HeadSetting.trim_k` carries the
  difference between depth and offset); when its head already calls, it is raised by one
  step rather than re-anchored past the reading.
  `learn_delay` reads the delay back from every real start, beside a running head too: the
  last report still on the course the room had before (level and speed at the start), so a
  neighbour's contribution is not mistaken for its own.
  **Starts** (`first_depth_k`): one rule for every start, joining or not. It opens by how short
  the room will be after one response wait (shortfall now plus its fall until then): from +2
  (`START_DEPTH_K`) when barely short to −0.5 at 0.4 K, in proportion. If nothing compresses for `START_DELAY_S` it goes
  straight to 0 and the next start tries half as deep (`start_depths`, retried deeper after
  7 days). Three
  minutes into a start the hold is anchored once more (`Command.anchor`) if its head calls
  harder than asked: the first reading was air standing in the head.
  An unchanged positive depth is re-sent only after a failed delivery, on spacing that
  doubles up to `HOLD_RETRY_MAX_S`. Same-sample callbacks (`snap.adapt` False) never step.
  After a restart the running depth is adopted and observed for one wait.
- **When a run ends** (`house._stop_reason`): never while the room falls. With another head
  running it hands over just short of its edge. Edges are judged on `outlook().off`: where
  the room ends up if stopped now, its level plus `pace × coast_h`. `coast_h` is learned
  per room and direction (`learn_coast`) only from real stops left undisturbed, read at a
  fixed `COAST_S` (never the peak), zero and negative rises included. `outlook().on` is the
  same moment if it keeps running. Never score the branch not taken (diag: `outlook`). Alone it continues while output can still go
  lower; past the edge at its lowest output it stops and the house switches to cycling
  (`ControllerState.cycling`) until a run settles for 3 h or needs a −1 K request. A cycling
  run goes to near the far edge, so pauses are long. An unoccupied room may go up to
  `vacant_allowance_k` further when a restart is expected within 2 h or someone sleeps.
- **Strategy learning** (`strategy.py`): evidence is filed on every sample with qualified
  energy while the controller is in charge (never Manual / Off), per direction, 3 °C bin of
  the 24 h mean outdoor temperature and strategy. Under 72 h of either, the less observed one
  runs that day; then the cheaper by ≥5 % if it is not less comfortable, else
  `prefer_continuous`. The other is retried after 21 days.
- **Fan sharing** (`fan_sharing.py`): another running head keeps refrigerant in switched-off
  coils. In heating an unmeasured coil counts as warm; in cooling only a coil *measured*
  ≥5 K colder than the room counts. House air needs a learned mixing link and a neighbour
  that can spare it (and is not itself past the same edge). A room at most
  0.3 K short waits for the fan's full run before its head starts (`fan_first`), unless
  every running room would reach its own edge first and strand the compressor. It starts on
  a falling trend before the edge, runs ≥20 min, is judged after 45 min against the course it began on, and
  backs off 6 h without a gain. Never in quiet hours or an empty room, and never moving
  house air over a wet coil.
- **Room evidence protects every comfort decision.** Control reads
  `EvidenceView.level` (median of the last ≤3 reports within 150 s, or the
  latest once it has stood 150 s); raw readings still feed learning and
  diagnostics (no double filtering). A band-edge crossing counts only once
  confirmed (`_confirm_crossings` holds the reading at the edge until then):
  two reports past by `large_k`, ≥3 reports spanning 180 s, or a run standing
  300 s (slow sensors are not starved). Isolated spikes are suspects until a
  second report or 300 s standing confirms them. Nothing here corrects a
  calibration offset or grants predictive authority; history is rebuilt within
  minutes after a restart (a first lone report of a breach waits for the
  second or a sustained reading). Diag: `room_evidence`, `breach_pending`, `modulation`.
- **Pauses.** `min_off` spaces stops the controller chose. A power limit's stop is recorded as a
  pause with the transition itself (`ZoneState.paused_ts`, `record_transition` its one writer):
  the run may go on after `PAUSE_REST_S`, within the hourly start budget.
- **Every start needs headroom** (`shedding.start_headroom`, in `_emit_zone` with the other
  guards): demand plus what the start adds stays under the shed threshold, judged on the tick the
  head would start and counting that tick's other starts. Leaving the shed list promises nothing.
- **Run-out.** A zone that should stop while `min_on` forbids it eases output instead
  (`Run("min_on", ease=True)`); a room still short keeps its request.
- **Manual vs HVAC Off.** Hub climate preset `manual` (mirrored switch) stops **all**
  adaptive actuation — comfort commands, fan sharing, **and contracted-power
  shedding** — and leaves heads as-is. Thermal/COP/drift estimators still run; park
  learning and park sessions are suspended. Hub HVAC **Off** still force-stops children
  even under Manual (the one exception). Clearing Manual restores the prior preset.
  Shedding while Manual is intentionally off: the user owns the plant.
  Enforcement is the actuator's `Authority`, not scattered checks: Manual refuses
  every command and drops in-flight deliveries and frozen refs; hub Off admits
  only stops (Manual or not). Takeover authority applies on receipt of the
  intent, before the lock, so a decision already in flight cannot actuate after.
  **Do not re-arbitrate `state.mode` while Manual** (`mode_source = "manual"`): a
  pulldown below the band would otherwise elect heat and latch `MODE_DWELL_S`.
  The planner never runs under Manual or hub Off (`Authority` is not `adaptive`).
- **Power is the only honest activity signal.** These heads report `hvac_action: cooling`
  through entire parks while the electrical record is bimodal (fan-only <60 W vs real
  compression >300 W) — the device cycles via an internal hysteresis around its own sensor.
  House `p_ac` is the electrical residual (`p_load − baseline`), never forced to 0 because
  `hvac_action` reports idle. **Charging is the battery branch of `signed_load_w`** (`battery_discharge_w`), not a
  known-load entity (listing it there double-subtracts). Discharge is added so AC-on-battery
  stays in `p_load`; charge is subtracted. Shed demand is
  `max(p_grid, 120s peak, max(0, known + residual_p_ac − discharge))` — not
  `max(learned, p_ac)`. Restore uses that same `p_demand`.
  Optional consumption entities are a **Wh ledger** (`EnergyMerge`, max vs sum); 0.25 kWh
  steps are not 60 s watts and never replace `p_ac` / park gating / `StartCounter`.
  Baseline learning requires ten minutes with every head confirmed off, followed by
  at least three distinct clean grid reports in the same local half hour. With no learned
  slots, collect at least three minutes of reports first. A selected idle mode,
  fan, missing, stale or conflicting report cannot establish off. Large rises need
  confirmation on another day. The cross-slot median and median absolute deviation
  screen a new baseline candidate. The median can support display and shedding,
  but cannot supply qualified watts.
  Compression has one definition
  (`power.above_compression_floor`) and one debounce (`ElectricalTracker`, settle
  `COMPRESSION_SETTLE_S`, stop `START_DEBOUNCE_S`); plant, `StartCounter`, park duty, COP and
  the assessment all read its `ElectricalEvidence`, which uses only a *learned* baseline slot
  (`fallback=False`) so cross-slot medians do not invent phantom AC. During brief meter
  skew, `phase_held` preserves an established thermal phase with unchanged heads for up to
  `START_DEBOUNCE_S` since the last qualified sample. Never infer watts, duty or a new
  compressor edge from that continuity. Shedding keeps its own
  best-effort inputs and never waits on qualification. Held observations are gated by
  `park.park_observation` (solo: settled electrical side; shared: fresh extraction only)
  and attributed only to a positive depth every configured head **confirmed**
  (`Actuator.confirmed_since`). A missing mirror, a clipped target, or a
  rounding error of at least half a depth bin withholds attribution. Wait
  `PARK_OBS_DELAY_S` after the latest change, confirmation or return to service. Extraction uses a `sensible_w` fit only when its whole
  interval ran at that depth, and each fit is consumed once (`park_sensible_used_ts`);
  zero or chase depth files nothing. `park_sample` explains the verdict.
  Never infer compression from `hvac_action`. Duty samples run on the 60 s control tick (not
  the ~5 min thermal interval). The per-margin `margin_bins`
  map charts hysteresis: `fan_type_min_margin_k()` (shallowest fan-type shelf),
  `residual_max_margin_k()` (deepest still-compressing), `residual_edge_k()` (entry
  target between them), `current_is_fan_type(margin)` (live session class);
  `cop_table_state` buckets house COP by control state **and mode** to audit
  park-hold economics (park learning itself does not read COP tables).
- **Power-react vs 60 s tick.** Meter/known-load changes run `_async_power_react`: head-state
  scan + `_sample_power` + demand finalize + `notify`. Full `controller.tick` runs on that
  path **only when shed engage/release flips**. Same-sample decisions leave
  modulation alone. The 60 s tick owns `t_rm`, diurnal, baseline
  EWMA, drift, thermal fits, moisture, park learners, the optional energy Wh ledger
  (`_sample_energy` — never on power-react, never as `p_ac`), forecast scoring/inference,
  the planner, and the read-only advisories (a failure is logged, never interrupts).
  **Three event paths, one control entry.** Ticks (`sample_id += 1`), user
  intents (`async_apply_intent`) and meter reactions all decide through
  `_async_control_locked` under `_control_lock`; intents and meter reactions
  re-evaluate the same sample (learning keys on `sample_id`, never on the intent
  revision). Meter and head-report bursts go through HA `Debouncer`s (first now,
  trailing once). A meter reaction re-checks its shed condition after taking
  the lock. Head reports only advance deliveries and release held sends — no
  decision. Never await an HA state event while holding the lock. Unload marks
  the runtime closed, shuts the debouncers, and saves under the lock.
- **Regime policy owns the macro decision.** `select_regime` picks per tick (15 min dwell):
  `ventilate` when outdoor beats the coolest target by `REGIME_VENT_MARGIN_K` (advice only:
  widens window suggestions to every warm zone; only the `window_suggest` option delays a
  start, for `WINDOW_GRACE_S`), `continuous` when aggregate
  `standing_load_w` can feed `REGIME_CONT_LOAD_FRACTION` of `REGIME_FLOOR_PER_HEAD_THERMAL_W
  × total heads` (~160 W/head — West 2-head night loads sit on this edge), else `cycling`.
  That standing load is capacity-prior-scaled. When the owner sets the outdoor unit's
  minimum continuous draw (`min_heat_draw_w` / `min_cool_draw_w`, plus
  `min_cool_draw_mild_w` at or below `cool_mild_outdoor_c` or with unknown outdoor),
  the measured 2 h mean qualified AC draw in the elected direction
  (`power.DrawAverage`, off time counts as 0 W, gaps excluded, restarts on a direction
  change) replaces it: `continuous` once it reaches the floor, else `cycling`.
  `auto_regime` off restores pre-regime semantics exactly. Heat shares the `continuous` path
  when load can feed the floor; `ventilate` remains cool-only. Opt-in `night_ventilate`
  (22:00–08:00) widens the ventilate margin to 0 K and suppresses continuous when outdoor
  is within `NIGHT_SKIP_CONT_K` of the coolest target. `t_out_synthetic` (climatology after a
  configured outdoor dropout) blocks ventilate entry and window suggestions; virgin installs
  without an outdoor entity may still use climatology. Window grace clocks survive brief
  disqualification and re-arm only after `WINDOW_GRACE_S` continuously out of the pool.
- **Latent moisture uses outdoor ACH only.** `outdoor_airflow_m3h` = `k_out × volume` (door/
  exhaust scaled); house-mixing must not couple to outdoor humidity ratio.
- **`cop_by_band` drives COP-timed widen (not precool).** When the active mode's
  outdoor-band COP now differs from a band in the forecast lookahead by
  `COP_ADVANTAGE_ENTER`, the controller sets a hysteretic `cop_widen_k` (capped
  at `COP_WIDEN_MAX_K`) and rebuilds zone bands — **center fixed**. Non-Boost
  widens both edges; **Boost stretches only the conditioning side** (cool: lower
  `lo`; heat: raise `hi`) so the far reactive edge stays put — advance
  banks deeper without letting defer float a boosted room warmer/cooler past
  the tight threshold. Timing is `advance` / `defer`; predictive horizons
  stretch/shrink accordingly. Withdraw only after the advantage falls below
  `COP_ADVANTAGE_EXIT` **and** every zone has crossed back inside the unwidened
  band on the widen side (cool-advance below tight `lo` must not snap the floor
  up and look like heat). Mode arbitration runs on the efficiency bands.
  Predictive demand stops at the far edge (cool `temp ≤ lo` / heat `temp ≥ hi`)
  so advance horizons cannot keep digging past the floor — that overshoot was
  what made a later heat flip look like the bug. Both directions require
  learned `cop_by_band`: assumed COPs once cost comfort and saved nothing. Diag: `cop_band_widen_k`, `cop_timing`. A present breach creates reactive demand in
  the elected direction. In-band demand uses `need.wants_run`.
  An ordinary predictive start needs a trusted, meaningful breach with
  onset within one response wait. Deliberate COP advance keeps its longer
  horizon. The planner can change the run or stop decision within approved,
  validated stages.
  Coil temperatures decide
  fan sharing only.
- **Cooling COP counts latent.** Delivery intervals carry `latent_w` from the moisture
  balance, and heat moved is sensible + latent; a cooling window whose latent is undefended
  is rejected (`LATENT_UNKNOWN`), never filed sensible-only — that undercounts humid-room
  cooling by 30–50% and falls below `delivery.COP_MIN`.
- **Control history is want vs action.** Zone `want` is controller desire (`off`/`demand`);
  `control_state` is action (`off`/`conditioning`/`park`/`runout`/`fan_assist`/`shed`/`manual`).
  `diag["why"]` gives the house's reason per room and `diag["modulation"]` the tracker's
  (action, reason, evidence, rate). Also chart `head_internal_temp`, `head_depth_k`,
  `operating_regime` (with `strategy`, `strategy_learning`) and `compressor_starts_per_hour`
  (with `start_draw_w`).
- **Mode integrals include on zones.** `demand_integrals` uses the model's all-off forecast
  (including while conditioning — `free_float` is the counterfactual) over `MODE_HORIZON_H`
  (8 h), with flat temperature persistence for untrusted zones (for mixed houses).
  Manufactured-side skip is **per-zone and symmetric** (`excursion_manufactured`: head in
  that direction, positive hold, or `ZoneState.last_cool`/`last_heat` within
  `MANUFACTURED_SKIP_S`) — not a house-wide `state.mode` blank. A cooling head does
  not add cold (overshoot ≠ heat demand); a heating head does not add warm. Seasonal
  present-excess, emergency override and the indoor-deviation fallback skip the
  same manufactured side. Auto's direction dwell (`last_auto_mode` /
  `last_auto_since`) holds through its own idle decisions; forced modes and hub
  Off end the automatic run. Enter cool/heat
  above `MODE_DEADBAND_KH`; hold until below `MODE_EXIT_KH` — but seasonal demotion is not
  re-promoted by the exit hold. With **no** trusted free-float yet, arbitration uses
  `fallback_mode` (outdoor season + indoor deviation), not flat persistence alone — so a
  winter sunlit room cannot command house cooling. Boost beats presence-Away and skips
  vacant band widen; Away/vacant demand setpoints hold near the band edge (not center).
  **House presence** (`presence_adaptation`): vacant house → Away preset; off disables auto-Away only.   **Zone presence**
  (`zone_presence_adaptation`, default on): vacant widen, vacant band-hold,
  no fan sharing, the run-on allowance, and unoccupied weight in mode integrals. Off treats
  zone occupancy as unknown (`effective_zone_occupied` → `None`) for those paths
  while sensors still update for diagnostics.
  **Eco vs Away** share that energy-only when/who; Eco reaches 1.5 K on the side the weather excuses, center-seek
  (occupied-house cheap), Away is +3 K band-hold (house empty). They do not
  stack; presence Away replaces Eco; vacant +1.5 K does not stack on Away.
  Edges clamp into `target ± (band_k + 3)` (18.9–26.1 at defaults).
  **Night noise** (`zone_night_noise`, per zone, 22:00–08:00): `quieter` (None
  preset only) banks to the conditioning hold edge for two hours before, then widens the
  room's band by `QUIETER_WIDEN_K` and runs it only outside that. `silent` never runs that
  room's heads at night in any preset; its need is shown but starts nothing and elects no
  direction. The store still writes `zone_quiet_night` for downgrade.
- **The band is asymmetric** (`comfort.weather_stretch`). `target ± band_k` is the owner's. The
  outdoor running mean chooses the edge that reaches further out by `weather_band_k`: the lower
  one when cold (≤11.4 °C), the upper one when hot (≥23.4 °C), balanced at 17.4 °C. Eco reaches
  1.5 K that same way instead; Boost reaches 0.7 K the *other* way, so it conditions further and
  never tolerates less. Away is ±3 K more. `band_center` is the middle of the result, so
  everything downstream stays symmetric about it. The store still writes `adaptive_blend` for
  downgrade.

## Control-loop cheatsheet (what happens each 60 s tick)

Under `_control_lock`:

1. Sample heads, power, ambient, zones; `prediction.score` resolves due forecasts **before**
   `_update_estimators` learns (intervals, park, COP window); `advisory.observe`.
2. `_async_infer` (bounded executor job): `model.observe` + all-off forecast → `free_float`.
3. `_async_control_locked`: intents → authorize → snapshot → `controller.tick` (+ planner
   when eligible) → `_async_execute` (`head_frame.translate` per head, `Actuator` delivers).
4. `prediction.register` new forecasts; `advisory.review(decision)`.

## Testing & tooling

```bash
pip install -r requirements_test.txt ruff   # conftest needs pytest-homeassistant-custom-component
pytest tests -q
ruff check . && ruff format .
```

- Core tests build zones with the `make_zone`/`make_snapshot`/`warmed_state` helpers
  (see `tests/test_controller.py`); reuse them rather than hand-rolling snapshots.
  `make_zone` defaults to `free_float_trusted=True`; pass `False` to test the conservative path.
- `warmed_state` matters: fresh `ControllerState` timers block transitions via min-off guards
  and produce confusing "nothing happened" tests.
- Physics tests use `core/simulator.py` (`SimHouse`/`SimRoom`, `OracleHouse`) and
  `tests/thermal_fixtures.py`; planning tests `tests/planning_oracle.py` /
  `planning_support.py`; model tests `model_support.py`. Prefer them over synthetic constants.
- `tests/test_architecture.py` (layers) and `tests/test_store_migrations.py` (fixtures) gate
  structural and storage changes.
- CI: ruff, hassfest, HACS validation, pytest on Python 3.13 (matrix in `docs/VALIDATION.md`).

## Gotchas learned the hard way

- Commands are fire-and-forget (`blocking=False`), so **dispatch is never success**: a
  delivery confirms only on a head report with `observed_ts ≥ issued_ts` that meets the
  target (selected mode, SP within half a device step), else it times out after
  `ACK_TIMEOUT_S` or turns `mismatch`. Re-sends happen only when the controller
  re-requests after timeout / reject / mismatch. Heads may unilaterally stop conditioning
  when their internal sensor crosses the device setpoint. Tracking control exists precisely
  because a static drift translation over-demands at run start and under-demands at run end
  (visible as sub-`min_on` hvac_action bursts in field data).
- `p_ac` near cycle edges divides small numbers: COP is a ratio of window sums, never of
  instantaneous snapshots, and windows below `cop.MIN_MEAN_POWER_W` are rejected.
- The house may have zones with multiple mirrored heads and a single sensor
  (`n_rooms > 1`): per-head power is `allocated_w / n_rooms`, and thermal totals multiply
  back by `n_rooms`. Keep the two consistent. Park learning stays in the per-head
  frame (`park_extraction_w`, residual thresholds); `standing_load_w` is zone-total, so
  compare per-head values with `standing_load_w / n_rooms`. Solo-park electrical
  gating uses `fan_floor_w(n_rooms)` (`20 + fan_floor_per_head_w × N`) so multi-head
  fan draw is not mistaken for compression. `StartCounter` uses the same floor.
  Climate entity ids can be swapped vs rooms — coil / EEV / indoor `energy_usage_total`
  follow the physical head, not the HA name. Learned mixing may cover
  a room for a bounded time (`house._covered`); a vacant sibling is not a house plant, and indoor kWh
  counters that duplicate outdoor must be merged with `max`, never summed into watts.
- Timezone: runtime uses `local_hour` for diurnal models; timestamps are epoch seconds.
