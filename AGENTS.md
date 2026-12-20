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
| `core/cop.py` | House COP windows (`CopAccumulator`), mode-split `CopLedgers` / `CopHints`; legacy tables audit-only. |
| `core/power.py` | `signed_load_w`, compression evidence (`ElectricalTracker`), `StartCounter`, `EnergyMerge`, `BaselineModel`, `DrawEstimator`, allocation, shedding math, `outdoor_band()`. |
| `core/ambient.py` | Ambient vs equipment-biased outdoor (Kalman over the outdoor-unit probe's bias and weather), forecast prior, unconditioned-room boundaries. |
| `core/source.py` | Source validity (`Observation` + `Quality`) and age / cadence (`SourceTracker`). |
| `core/room_evidence.py` | `RoomEvidence` per zone (runtime, not persisted): distinct report times only, isolated-spike suspects, `EvidenceView.level` (control reading), `crossing()` confirmation, Theil-Sen `trend()` with sigma. Per-source history survives switches and dropouts. |
| `core/presence.py` | Room debounce and house presence. Two consecutive occupied samples in one room can override tracker Away until vacancy. |
| `core/park.py` | Learned positive-depth ("parked") behavior per direction (`ModeParks`). Two axes: thermal class from extraction (`idle` ≤25 W, `residual` ≥60 W, else `unknown`; not fan watts) and electrical (below `fan_floor_w(N)` = fan-type, no compression). |
| `core/drift.py` | Per-head internal-sensor offset by state and phase; room-reading fusion; *fallback* translation. |
| `core/rls.py`, `core/series.py`, `core/psychro.py` | RLS + box-ridge solver; time-series ring buffer; psychrometrics. |
| `core/persisted.py` | Section-wise decode helpers for learner state. |
| **core: planner layer** | |
| `core/controller.py` | `tick(snapshot, state, planner=None) → Decision`: phase order only. `_settle_context` → `_select_zones` → `_consult_planner` → Manual / Off exits → regime, windows, fan assist, shedding → `_reconcile_direction` → `_emit_zone`. Also `enter_manual`, `disable_zone`. Import every other name from the module that owns it; nothing is re-exported here. |
| `core/election.py` | Comfort bands, `_confirm_crossings`, house direction election (`_settle_context`). |
| `core/selection.py` | Who runs: demand, helpers, pack, coil-loading (Tevap) extras, COP consolidation, `energy_wait`. |
| `core/demand.py` | Whether one room wants conditioning, now or by a trusted forecast. |
| `core/plan_seam.py` | Where `planning.py` may replace the first run / stop action. |
| `core/anchor.py`, `core/free_ride.py`, `core/quiet_night.py` | Prefer-continuous anchor; rooms carried by a sibling; quiet-night cover and bank. |
| `core/fan_assist.py`, `core/shedding.py` | Fan assist and window suggestions; contracted-power shedding. |
| `core/conditioning.py` | Emission for wanted rooms: target, depth bounds, command. |
| `core/holds.py`, `core/hold_limits.py` | Kept-loaded holds: enter, keep, release; learned depth ceilings and entry estimates. |
| `core/modulation.py` | Signed-depth modulation (`_response`, `_demand_step`, `_hold_step`, `_seek_lower`, `_apply_step`): one path for demand, holds, helpers and walks. |
| `core/tick_context.py`, `core/band_edges.py` | `_Context` / `_Selection` / `_Plan` passed between phases and the `_Dispatch` command collector; pure band predicates. |
| `core/planning.py` | Receding-horizon planner over `model.forecast` (`PlanReview`); gates `skill_gate` / `passive_gate` / `zone_gates` / `enabled_stages`; never mutates state. |
| `core/comfort.py` | Bands, presets, envelope, demand setpoints, `effective_zone_occupied`, `forecast_trusted`, mode arbitration (`dominant_mode`). |
| `core/cop_timing.py` | COP-timed efficiency-band widen (center fixed): band COP vs forecast, hysteretic `cop_widen_k`, Boost stretches only the conditioning edge. |
| `core/regime.py` | Operating regime: `ventilate` / `continuous` / `cycling`, 15 min dwell, night-ventilate gating. |
| `core/advice.py` | Diagnostic min-time advice: re-plans with one user timer relaxed; cannot command. |
| `core/daily.py` | Read-only daily zone-minutes and AC energy. Uses the controller's base bands and `comfort.path_excursion`. |
| **core: actuator, assessment, kernel** | |
| `core/plant.py` | The one owner of timing guards: plant run clock / `plant_min_on`, per-zone start / stop legality. |
| `core/heads.py` | `house_action`, the `Delivery` state machine (waiting → pending → confirmed / mismatch / timed_out / rejected), `direction_interlock`. |
| `core/direction.py` | Shared-compressor direction reconciliation (switch / stop / hold) and `hub_off`. |
| `core/head_depth.py` | `HeadDepth`: signed depth plus distinct chase floor, hold_since (kept-loaded session), hold_ref, probe clocks. `sync` is the only writer of a room's `HeadSetting` (depth + trim); sessions start/end explicitly (`end_session`, `clear_hold`). |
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
| `telemetry.py` | Optional coil / compressor sensors (corroboration only). |
| `operations.py` | In-memory timings and decision trace. |
| `presence.py`, `fans.py` | HA state readers for presence and ventilation fans. |
| `diagnostics.py` | Anonymized diagnostics export. |
| `config_flow.py` | Hub entry plus zone / unconditioned-room subentries. |
| `select.py` | `predictive_control` exposes `automatic` (new-install default) and `shadow`. |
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
  policy (no speculative starts, helpers, opposite-mode changes or fan assist).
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
  → `cool|…`) restore **audit-only** and never decide. Hints (`CopLedgers.hints`, ≥
  `HINT_MIN_WINDOWS`) reach the controller per direction as `ModeInputs`
  (`snap.inputs_for(mode)`); a direction without a record has no evidence. Windows file
  only when an active head reports the matching `hvac_action` (`cop_sample_mode`) — mode-change
  lag skips the row rather than contaminating the other season. Head count and
  weather stay confounded inside a mode (3 heads ↔ hot afternoons) — never draw
  head-count conclusions from the unbanded table alone. Helper drop uses
  `cop_by_head_count_banded` (live outdoor band, demand vs demand+helpers).
  Missing either N key → spread (evaporator-first prior). Unbanded keys never
  decide. Cold-start / thin tables: pack extra in-band coils (occupancy-blind, including
  past center toward the far edge) so a burst is not a solo cold coil. Learned
  banded `cop(N_demand) > cop(N_spread) × COP_TABLE_ADVANTAGE` consolidates.
  **Tevap-loading helpers** recruit off, in-band coils (including at-floor and
  free-ride) while a sibling is in demand or residual hold, commanded at
  zero-hold / +0.5 K never a chase, released when that sibling load ends.
  Quiet-night still wins; Eco/Away skip. Gate: live-band
  `cop(N+k) ≥ cop(N) × COP_TEVAP_ADVANTAGE` (1.15); rollback if a Tevap helper
  overshoots or `starts_per_hour > 1.5`.
  None-preset demand holds the **reactive** band edge (cool: warm / higher Tevap;
  heat: cold); `cop_by_depth` may raise the in-band chase cap. After demand rooms
  return in-band, N≥2 already-on coils residual-park together (`pack_stay`) rather
  than peeling to one leftover. Eco/Away share an energy-only run (`energy_wait`):
  wait **to start** until every zone needs conditioning, then pack stay-on; skip
  quiet-night cover-first and extra in-band coils. House envelope is
  `target ± (band_k + 3)` (default **18.8–26.2 °C**).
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
  Negative = chase (`track_delta = −depth`), `0` = SP at the live internal,
  positive = reduced output / hysteresis hold. **The sign is not on/off and
  not a session**: crossing zero never stops a head, never clears a useful
  anchor and is never a reason to jump. On/off stays explicit (selection,
  guards, releases). "Parking" survives only as a *kept-loaded session*
  (`ZoneState.parked_since`): a running head nobody wants on that is kept
  (prefer-continuous anchor, pack, probe, sibling exploit, run-out). Being
  wanted again ends the session (`hold_to_demand`). Changing between
  demand and hold in either direction keeps the live depth and response
  clock on an already modulating head.
  **Responsive modulation** (`_response` → `_demand_step` / `_hold_step` →
  `_apply_step`): one 0.5 K step at a time, only after the equipment had a
  response wait since the last **issued** change (learned delivery delay +
  trend span, currently 5–14 minutes with an 8 minute fallback) and only
  on room evidence that arrived since. Use the robust trend, then a ≥0.2 K
  level move within one source, then the point estimate after `PERSISTENT_WAITS`. Every decided change is sent the
  same tick, so state never shows a depth the heads were not asked for.
  Starts open gently (`pick_depth_k` at `TRACK_DELTA_DEFAULT_K`, or a covering
  residual hold in-band); demand steps up only while recovery is credibly
  inadequate (`RECOVERY_H`) and tapers on approach. Holds keep the band: ease
  on credible shortfall, deepen on credible excess (raising the learned entry
  estimate), steady otherwise. A learned depth is only the initial estimate;
  no evidence at the shallower depth is needed to try it. Floors: a hold that
  must stay loaded (anchor, pack, min-on) may ease through zero to a gentle
  −0.5 chase; a discretionary hold stops at zero and is released
  (`hold_exhausted`). Demand floors at the live chase cap on the 0.5 grid;
  ceilings are the deepest COP/residual-useful depth
  (`park_residual_max_margin_k` / edge, `PARK_MARGIN_MAX_K` = 3 K while unmapped, `0` for
  out-of-band or non-residual demand). Reserve the last grid step (`DEPTH_MAX_K` =
  3.5 K) for running heat at +3 K with measured excessive warming. Preserve
  that step across restart and in the response model. Exclude it from starts,
  cooling, preferred margins and planner equilibrium choices. Two prompt paths skip the wait: a
  positive depth the map shows moves no heat drops to the demand ceiling, and a
  confirmed excursion past the edge by `large_k` goes straight to the gentle
  chase (never deeper). Same-sample callbacks (`snap.adapt` False) never step.
  A head's own thermostat may stop calling at zero or shallow depth: a
  settled no-compression solo plant makes a need-ward point trend credible
  (`no_delivery`); with siblings only the room trend counts (a sibling's
  compression proves nothing about this head). An acknowledged setpoint is not
  proof of delivery. The pacing clock (`ZoneState.depth_changed_ts`) is transient:
  after a restart a running depth is adopted and re-observed for one wait.
  Failed hold sends retry on spacing that doubles per failure up to
  `HOLD_RETRY_MAX_S`, never stopping; a confirmation resets it.
  **Idle evidence** is judged per depth (`park.depth_is_idle`): a depth's own
  bin, else a shallower idle bin; the all-depth class decides only without any
  mature bin. Idle verdicts not renewed for `IDLE_EVIDENCE_MAX_AGE_S` (7 days)
  are forgotten, because a blocked depth could never correct itself.
  **Seek lower** (`_seek_lower`, holds only): a heavy room holds its
  temperature at almost any output, so `equilibrium` is not minimum power.
  After `PERSISTENT_WAITS` steady waits with qualified, settled compression
  and `SEEK_HEADROOM_K` inside the need edge, give up one half step: when
  every head's `achieved_depth_k` has shrunk at least a step below the
  commanded depth (its reading followed the falling output), raise the
  transient `HeadSetting.trim_k`, depth unchanged (`Command.hold_offset_k` = depth + trim
  is the one offset `head_frame.translate` steps each frozen setpoint by) — else deepen within the
  ceiling. Rest within `SEEK_DRAW_MARGIN` of the owner's minimum draw, for
  `SEEK_BACKOFF_S` after any hold `more` step, and without electrical proof.
  The probe clock starts at the later of the hold's first tick and the last
  issued change (an inherited response clock never counts). Every configured
  head must report (a lost mirror blocks), and a known fan-type shelf one step
  deeper blocks a depth probe. A probe followed by a settled solo
  no-compression reading restores exactly the depth and trim it changed
  (`seek_stopped_compressor`) and records the reading-to-setpoint gap that
  stopped it; that gap is not approached again for `SEEK_CUTOFF_S` (24 h),
  since simulated retries every 3 h multiplied compressor starts. A probe with
  no verdict lapses after `SEEK_PENDING_MAX_S`; any other step that moves the
  hold, a hold becoming demand, shed, hub Off and Manual cancel it (demand
  keeps the trim already issued: dropping it would jump the setpoint). No
  probe while a head's send is failing. A hold that
  inherits a chase deeper than its floor eases one paced step at a time
  (`ease_inherited_chase`). Trim only ever moves toward less
  output; it is dropped with the positive hold and after a restart.
  Coil-wet fan-type holds step down rather than hard-release. Shed zones never
  hold. Overcorrection release sits `PARK_OVERCOOL_BUFFER_K` below the floor
  (cool).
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
- **Run-out is the free probe window (when in-band).** A zone wanting off while `min_on`
  forces it to run enters a hold immediately if already in-band. It keeps its
  current depth when known and may learn at a confirmed positive depth without
  a sibling or a probe budget. Out-of-band run-out keeps tracking
  (unfinished pull-down must not fan-type park). Parked releases honor `min_on`; continued
  exploitation beyond it requires a live sibling (`want_on`); park direction follows
  `head_mode` when the house's dominant mode goes idle; overcorrected-but-unstoppable zones
  hold at `PARK_MARGIN_MAX_K` rather than being released into a forbidden off. Tracked
  `runout` commands are the `park_learning`-off fallback only.
- **Manual vs HVAC Off.** Hub climate preset `manual` (mirrored switch) stops **all**
  adaptive actuation — comfort commands, parking, fan assist, **and contracted-power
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
- **Regime policy owns the macro decision.** `_select_regime` picks per tick (15 min dwell):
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
  is within `NIGHT_SKIP_CONT_K` of the coolest target. Park entry prefers
  `residual_edge_k()` (between residual max and fan-type min) once the map has evidence —
  not the fan-type shelf. `t_out_synthetic` (climatology after a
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
  `lo`; heat: raise `hi`) so the far reactive edge stays Boost-tight — advance
  banks deeper without letting defer float a boosted room warmer/cooler past
  the tight threshold. Timing is `advance` / `defer`; predictive horizons
  stretch/shrink accordingly. Withdraw only after the advantage falls below
  `COP_ADVANTAGE_EXIT` **and** every zone has crossed back inside the unwidened
  band on the widen side (cool-advance below tight `lo` must not snap the floor
  up and look like heat). Mode arbitration runs on the efficiency bands.
  Predictive demand stops at the far edge (cool `temp ≤ lo` / heat `temp ≥ hi`)
  so advance horizons cannot keep digging past the floor — that overshoot was
  what made a later heat flip look like the bug. Cool priors fill gaps; heat
  requires learned `cop_by_band`. Diag: `cop_band_widen_k`, `cop_timing`. Park
  overcool uses the efficiency band. A present breach creates reactive demand in
  the elected direction. In-band demand uses `_prediction_justifies_run`.
  An ordinary predictive start needs a trusted, meaningful breach with
  onset within one response wait. Deliberate COP advance keeps its longer
  horizon. The planner can change the run or stop decision within approved,
  validated stages.
  Pack extras residual-hold together so N and Tevap stay high;
  None-preset starts at the breach and modulates (reactive-edge hold, shallow
  chase) — Eco/Away keep `energy_wait`. Quiet night vs pack: quiet wins on the
  sleeper; Eco/Away skip quiet. Coil temps never enter `tick`; ledgers adjudicate.
- **Cooling COP counts latent.** Delivery intervals carry `latent_w` from the moisture
  balance, and heat moved is sensible + latent; a cooling window whose latent is undefended
  is rejected (`LATENT_UNKNOWN`), never filed sensible-only — that undercounts humid-room
  cooling by 30–50% and falls below `delivery.COP_MIN`.
- **Control history is want vs action.** Zone `want` is controller desire
  (`off`/`demand`/`helper`/`anchor`/`free_ride`); `control_state` is action (`off`/`demand`/`helper`/`park`/
  `runout`/`manual`/…). Action attributes carry `last_reason`, park margins/classification,
  and track depth. Also chart `zone_occupied`, house `effective_preset` / `house_occupied`,
  plus `head_internal_temp`, `head_depth_k`, `track_delta`, `park_margin`,
  `park_extraction`, `park_classification`, `parked_zones`, `operating_regime`,
  `compressor_starts_per_hour`.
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
  **House presence** (`presence_adaptation`): vacant house → Away preset; homecoming
  clears track deltas; off disables auto-Away only.   **Zone presence**
  (`zone_presence_adaptation`, default on): vacant widen, vacant band-hold,
  skip vacant fan-assist, and unoccupied weight in mode integrals; pack
  recruitment is occupancy-blind. Off treats
  zone occupancy as unknown (`effective_zone_occupied` → `None`) for those paths
  while sensors still update for diagnostics.
  **Eco vs Away** share that energy-only when/who; Eco is +1.5 K center-seek
  (occupied-house cheap), Away is +3 K band-hold (house empty). They do not
  stack; presence Away replaces Eco; vacant +1.5 K does not stack on Away.
  Edges clamp into `target ± (band_k + 3)` (18.8–26.2 at defaults).
  **Quiet night** (`zone_quiet_night`, per zone, default off): 22:00–08:00,
  heat or cool, **None only** (Boost skips; Eco/Away skip this). The sleeper's
  band grows by `QUIET_NIGHT_WIDEN_K` (0.5 K extra half-band, center fixed) —
  missing-coil slack, not a cover-room change. Other rooms cover first and may
  chase the extended far edge (vacant-widen slack on the
  conditioning side); recruit the sleeper after that (or `OVERRIDE_DELTA_K`),
  then keep the pack. This zone is not selected as helper / fan-assist /
  preferred anchor until cover is spent. Pre-sleep bank still uses the
  unwidened conditioning hold edge.
  In-band standing load may be carried by another zone (vacant cover allowed).
  Two hours before night (`QUIET_NIGHT_BANK_H`), this zone may run to the
  **conditioning hold edge** of the unwidened band (cool: `lo + BAND_HOLD_MARGIN_K`;
  heat: `hi − BAND_HOLD_MARGIN_K`) so mix can hold overnight. Boost
  center-seeks and skips quiet-night. Mirrored heads all defer — no office-only
  command.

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
  exploit compares extraction to `standing_load_w / n_rooms`. Solo-park electrical
  gating uses `fan_floor_w(n_rooms)` (`20 + fan_floor_per_head_w × N`) so multi-head
  fan draw is not mistaken for compression. `StartCounter` uses the same floor.
  Climate entity ids can be swapped vs rooms — coil / EEV / indoor `energy_usage_total`
  follow the physical head, not the HA name. Mixing is observation only
  (`_mixing_free_rider`); a vacant sibling is not a house plant, and indoor kWh
  counters that duplicate outdoor must be merged with `max`, never summed into watts.
- Timezone: runtime uses `local_hour` for diurnal models; timestamps are epoch seconds.
