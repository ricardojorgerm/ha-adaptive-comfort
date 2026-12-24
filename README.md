# Adaptive Comfort

Self-learning whole-home thermostat for Home Assistant. Coordinates multiple AC heads (especially multi-split systems), learns each room's thermal dynamics from sensor data alone, and optimizes for comfort and efficiency.

**Domain:** `adaptive_comfort` · **Requires:** Home Assistant 2025.4+

**New install?** Follow [Getting started](docs/GETTING_STARTED.md).

## Features

- **One house climate entity** — set target, mode (off/heat/cool/auto), and presets (eco/away/boost/manual); the integration drives your existing AC `climate` entities.
- **Thermal learning** — room geometry supplies an estimate of heat capacity. The integration learns exchange rates from ordinary operation and uses them to estimate heat flow and COP.
- **Multi-split aware** — all heads share one HVAC mode; optional fan assist for opposite-demand zones (respects wet-coil latent penalty).
- **Model-driven mode selection** — predicts free-float drift instead of outdoor-temperature hysteresis; works from cold start with sensible priors and a climatology fallback.
- **Power shedding** — sheds AC load against contracted kVA when grid power exceeds your limit. No head starts unless there is headroom for it at that moment. A paused room can resume after about 5 minutes; the minimum off time does not apply to it.
- **Optional open-window alerts** — when outdoors is much colder than indoors and someone is home, suggests opening windows instead of cooling (notification-ready binary sensor).
- **Rich diagnostics** — k, ACH, UA, COP, sensible/latent power, drift offsets, model confidence per zone.

## Installation

See [Getting started](docs/GETTING_STARTED.md) for a full walkthrough. Short version:

### HACS (recommended)

1. Add this repository as a [custom repository](https://hacs.xyz/docs/faq/custom_repositories/) in HACS (category: **Integration**).
2. Search for **Adaptive Comfort** and install.
3. Restart Home Assistant.
4. Go to **Settings → Devices & services → Add integration** and search for **Adaptive Comfort**.

### Manual

Copy `custom_components/adaptive_comfort` into your Home Assistant `config/custom_components/` directory and restart.

## Configuration

### 1. House (main entry)

| Setting | Required | Notes |
|---------|----------|-------|
| Grid power sensor | Yes | Whole-house meter reading in W (used for AC inference and shedding) |
| Battery power sensor | No | Optional; discharge adds to available load for AC estimation |
| Known load sensors | No | Subtract monitored appliances before disaggregating AC power |
| Outdoor temp / weather | No | Improves model; climatology fallback when missing |
| House presence | No | Enables away/eco presets and open-window suggestions |
| Multi-split toggle | Yes (default on) | Enables same-mode coordination and fan assist |
| Contracted kVA | Yes (default 3.45) | 3.45 kVA × PF 1.0 → 3450 W limit |
| Default target | Yes (default 22.5 °C) | House comfort center |

Include large appliances such as an oven in **Known load sensors** if you have separate power readings for them. An unmetered appliance can temporarily inflate the AC estimate. It still counts toward the grid limit whether or not you meter it separately.

The integration learns background power for each local half hour from at least three distinct grid reports after all heads have been confirmed off for ten minutes. With no history it collects readings for at least three more minutes. A long appliance run can still affect that first estimate. Lower readings in the same half hour can correct it automatically.

An increase of 150 W or more over an established half hour needs confirmation on another day. For an empty half hour, the integration checks for unusually high loads against the home's typical level and daily variation. Diagnostics show learned values, withheld outliers and pending increases under `baseline_coverage` in `slots_w`, `quarantined_w` and `pending_rise_w`. Slot 0 starts at local midnight.

### 2. Climate zones (subentries)

Add one zone per climatized area. Each zone can include **one or more AC heads** that mirror each other.

Enter each head's **room area in m²** separately. The model learns from the room with the temperature sensor and uses the combined volume for the zone forecast. A shared sensor cannot establish how comfortable the other rooms are.

Optional per zone: external temperature sensor, humidity, door, presence, indoor circulation fans, outdoor exhaust fans.

### 3. Unconditioned rooms (subentries)

Add bathrooms and hallways as unconditioned rooms. Optional temperature sensors help estimate heat exchange with nearby rooms. Uncertain readings have less influence on mode selection.

### Reference setup (author)

- 3-head multi-split (one outdoor unit)
- Grid power sensor + optional battery
- External temp sensors on two conditioned rooms
- Bathroom temperature sensor on an unconditioned room
- Contracted power 3.45 kVA

## Entities

### House device

| Entity | Purpose |
|--------|---------|
| `climate.*` | House-wide thermostat (target, mode, preset) |
| `sensor.*_house_load` | Total house load (W) |
| `sensor.*_ac_power_estimate` | Estimated AC draw |
| `sensor.*_power_headroom` | Headroom below contracted limit |
| `sensor.*_outdoor_effective` | Outdoor temp (attribute: source = sensor/weather/climatology) |
| `sensor.*_dominant_mode` | Current arbitration mode (off/heat/cool) |
| `binary_sensor.*_window_suggestion` | Open windows suggested (with zone names attribute) |
| `binary_sensor.*_shedding_active` | Load shedding in progress |
| Equipment assessment | Current assessment, affected rooms and supporting evidence |
| Equipment alert | Binary problem sensor for notification automations |
| Predictive readiness | Forecast evidence, enabled capabilities and blockers by zone |
| Learning needs attention | A persistent input problem or repeated checks have blocked learning. The attributes identify the affected rooms and cause. |
| Daily comfort score | Percentage of observed zone-minutes inside the comfort band today |
| Timer advice | Findings about minimum run and restart times |
| Predictive control | Automatic or Shadow only |
| Switches | Coordination, presence adaptation, shedding, tracking, park learning, auto regime, night ventilate, fan assist, window suggest, manual control |
| Numbers | Comfort band, extra band for the weather, min on/off, contracted kVA, shed thresholds, fan floor per head |

### Zone devices

Corrected temperature, predicted +60 min, k, ACH, UA, COP, sensible/latent power, drift offset, fit confidence, learning status, learning progress, want/control_state (with park/track attributes), head internal temp, comfort band minimum and maximum, park margin/extraction/classification, conditioning/shed/window-suggestion/occupied binary sensors, comfort offset, zone enabled.

### Learning between AC runs

The controller watches each room after all heads switch off and the power meter confirms the compressor has stopped. It records up to three hours of temperature changes. These can reveal both fast coil cooling and slower heat exchange with furniture and walls.

**Short stops can earn confidence.** After at least 15 minutes of confirmed quiet and 12 distinct reports from an external room sensor, the controller checks whether the room has settled. It holds each complete five-minute interval until the record ends or for up to 90 minutes so later readings can reveal lingering heat. Even a short stop can supply raw readings for validation if the estimated residual, including uncertainty across fast and slow decay times, is at most 0.1 K/h. A longer stop can supply more intervals and give them more weight as uncertainty falls.

**A room can learn even if it never fully settles between runs.** For each door state the controller keeps up to 36 completed shutdowns from the last 14 days. Each needs 12 or more distinct, trusted external room readings spanning at least 15 minutes after the first minute of confirmed quiet. The room must show some temperature change. A 15-minute restart timer alone cannot guarantee a usable recording.

After eight qualifying shutdowns, the controller can estimate the room’s passive rates and two decay times together. The amount and sign of residual heating or cooling can differ on every stop. Outdoor conditions, temperatures in other rooms, sun and rain enter the calculation. If the indoor–outdoor temperature difference barely varies across stops, or plausible decay times imply very different passive rates, the fit stays provisional.

**Four later shutdowns check the fit.** Each check uses the start of that shutdown to estimate the residual heat left over from that run. It then tests the remaining temperature changes with the measured weather and room conditions. The new rates must beat both the prior rates and a flat temperature after rain correction on at least three stops, with at least 10% lower mean squared error overall. The first review takes 12 shutdowns. Each new stop moves the test forward and can withdraw a previous result. Predictive control still needs separate evidence from real forecasts.

**Settled readings keep their own validation process.** While that process is incomplete, a validated joint estimate can supply passive rates to the house model. The settled fit takes precedence once it validates; a settled fit that does no better than “no change” does not displace a validated joint estimate. Only settled intervals can establish the passive basis for sensible power, COP, moisture learning and transient loads. A corrected interval can also suggest a candidate for the settled fit, with at most one observation’s weight per shutdown. That candidate has to win on later settled data.

**The 45-minute wait is a fallback.** When decay cannot be measured, the room waits at least 45 minutes, or up to 90 minutes if its learned coil discharge time requires it. A measured slow decay can take longer. In diagnostics, `thermal_intervals.tail_decay` shows the provisional verdict. Check `thermal_intervals.last_release` for the latest released interval’s residual bound and whether it qualified as settled.

**Continuous operation can leave confidence at zero.** A head left in heat or cool mode counts as selected even when it reports idle. Homes without long enough whole-house off periods may never establish passive rates. The controller still responds to observed comfort needs and keeps the configured restart timers. It never forces a shutdown to collect data. Sensible power and COP estimates require a reliable passive fit.

### Learning status

**Learning progress** tracks the more advanced of the two evidence collections. Reaching 100% means enough data for a review. **Fit confidence** stays at zero until validation succeeds. It reflects the amount of evidence, uncertainty and performance on later observations.

Check **Learning status** for the current activity or input problem. Its attributes include `raw_progress_pct` for settled intervals and `joint` for completed shutdowns. Look at `joint.cycles`, `joint.status`, and `joint_active` to see how many stops counted, the review result and whether the room is using those rates. A `last_result` of `proposal_only` describes an individual corrected interval. Its whole shutdown can still count toward joint validation.

**Checking whether the room has settled** means the first check passed and readings still await confirmation. The `last_shutdown` attribute keeps the outcome visible after the AC restarts. It shows how many intervals passed the decay check, needed correction or were refused, and why. For example, `residual_bound_too_high` means even the lowest measured bound exceeded the limit. The diagnostics export includes the last eight reviews for each room under `learning.recent_shutdowns` for the current session.

**Learning needs attention** allows time for qualifying shutdowns to accumulate. If repeated stops yield no settled readings and joint validation fails, `joint_uncertain` flags the problem. Check `confidence_withheld` for the cause. `weak_contrast` means too little variation in outdoor conditions relative to the room, `unidentified` means the data cannot separate decay from passive drift reliably, and `failed_holdout` means the fit did poorly on later stops. The controller retries as new evidence arrives. Other causes include three uncertain stops without usable trajectories (`decay_uncertain`), a 15-minute input fault, repeated sensor reports, three consecutive interval or fit rejections (a withheld correction or a reading still waiting on an uncertain decay is expected and does not count), or 24 hours without a usable quiet period.

### Inter-room exchange

When one zone heats or cools, another zone can record how the two room temperatures change together. Both zones need separate room temperature sensors. After the observing zone's heads have been off for 45 minutes, each complete five-minute interval can count if the sensors report, the meter confirms steady compression in the shared system, and no other zone is active. Door changes and circulation or exhaust fans in either zone can interrupt collection.

Open **House mixing constant k** and check its `exchange_evidence` attribute. A negative `last_sibling_minus_room_k` means the active room was cooler on average. The diagnostics download includes the latest 288 qualifying intervals per zone under `thermal_intervals.exchange.windows`.

The same sensor's `exchange_estimate` attribute shows whether mixing helps explain those temperature changes. Only runs with at least four consecutive qualifying intervals count toward the estimate. The integration checks at least 36 intervals across multiple runs in the last 14 days, accounts for outdoor conditions and sunlight, and tests the estimate on later runs. It can withhold an estimate when a room warms despite already being warmer than its neighbour.

An `improves` result lets the model try the estimate on quiet periods. It must reduce prediction error on a later block of quiet readings before the published mixing rate changes on its account. The paired observations never count as quiet samples or directly measure heat transfer in watts.

### Regime and parking (summary)

With **auto regime** on, the controller picks `ventilate` / `continuous` / `cycling` from outdoor vs target and standing load. The standing load comes from a room-volume capacity guess and can be far too low in heavy buildings, which keeps the plant in short bursts. Set the outdoor unit's minimum continuous draw from its datasheet (**Minimum heating draw**, **Minimum cooling draw**, and **Minimum cooling draw in mild outdoor air** with its outdoor limit, often 22 °C) and the regime uses the measured AC draw instead: once the last two hours average at least that draw, the compressor can modulate at minimum speed, so the controller runs continuously. Leave them at 0 to keep the old rule. `ac_draw_mean_w` in diagnostics shows the measured average.

With **Tracking** on, the controller adjusts each head's setpoint relative to its internal temperature. Negative depth requests more output, zero matches the internal reading, and positive depth eases off. A head can cross zero and stay on. The existing “park” names remain in Home Assistant for compatibility.

Every start opens by how far outside its band the room is about to be: well below the head’s own reading when it is only just outside, up to a gentle 0.5 K request when it is clearly outside. A room only just outside first gets the fan alone for 20 minutes when another running head can help. Each room learns how low a start still works, and how much it keeps moving after its heads stop, so that it stops in time. Each room also learns how long its heat takes to reach its sensor. The controller waits 8 minutes for a response, or 4–14 minutes once it has learned that room’s timing, before adjusting by 0.5 K; a clear movement is acted on sooner. A steady room can keep its current setting. An ordinary predictive start needs a trusted forecast of an imminent breach. Deliberate efficiency timing and validated planner decisions can start earlier.

In heating, a running head already at +3 K can ease off by a final 0.5 K if the room is warming too quickly toward its upper comfort limit. The 3.5 K offset is measured from the head’s frozen reference when the hold began. Starts and cooling stay capped at +3 K.

**A steady hold slowly tries a lower output.** A heavy room can hold its temperature while the compressor runs harder than needed. When a kept-running head has held the room steady for about three response waits (roughly 25 minutes by default), the meter shows the compressor running, and the room is at least 0.3 K inside its comfort edge, the controller gives up half a degree. If the head’s own reading has fallen with its output, the setpoint follows that reading down, so the hold is no longer tied to where it began. The probe stops near the configured minimum draw. If the room starts drifting toward the comfort edge the normal logic gives the output back, and the probe then rests for three hours. If the compressor stops after a probe while that head runs alone, the step is undone immediately, and the controller avoids that point for a day: a restart costs more than a slightly slower compressor saves.

The configured comfort band stays the same. A marginal crossing usually needs 3–5 minutes of evidence. Two readings well past the edge can confirm a larger change sooner. Check the zone's **Control state** attributes for the raw and filtered readings, pending crossings, depth changes and command confirmation. This protects against isolated spikes. A persistent sensor offset still requires calibration.

### Manual preset

**Manual** (climate preset or switch) stops all adaptive actuation — comfort commands, parking, fan assist, and contracted-power shedding — and leaves heads as you set them. Estimators keep learning in the background. Hub HVAC **Off** still force-stops children even under Manual.

## Optional features

### House presence

Keep your existing house tracker and room sensors. A Home report takes effect on the next sample. When the tracker says Away, the same room must report occupied on two consecutive one-minute samples to bring the house back to Home. A single detection still counts immediately for that room. The override expires five minutes after the last occupied sample.

If the tracker is unavailable or unconfigured, the integration uses the debounced room states. One occupied room means Home. Away requires every configured room sensor to report vacant. The **House occupied** sensor's `source` attribute shows which input decided. Switching off **House presence adaptation** disables automatic Away while keeping the sensor available. An explicitly selected Away preset remains in effect.

### Equipment alerts

Use the house **Equipment alert** binary sensor as an automation trigger when its state changes to `on`. Check **Equipment assessment** for the reason. A suspect measurement, a change in one room's response or a system review can trigger the alert. None establishes a specific hardware fault.

The sensor is `off` when recent evidence shows no change and `unknown` when evidence is insufficient or stale. The integration sends no notifications itself. Assessment and timer advice never change AC commands or settings.

### Predictive control

Choose **Predictive control** under **Configuration** on the **Adaptive Comfort House** device. This setting is separate from the thermostat's Heat, Cool and Auto modes.

- **Automatic** is the default for new installs. Each room uses the capabilities its forecasts have earned. As evidence improves, the planner can adjust when rooms stop or start, coordinate rooms and account for energy use. If evidence becomes unreliable, the affected decisions return to the standard controller.
- **Shadow only** keeps learning and evaluating alternatives. The standard controller operates the AC without applying the planner's choices.

On upgrade, **Efficiency timing** becomes **Automatic**. **Shadow only** stays selected. The old partial permissions become **Shadow only** so an upgrade cannot grant additional control. Select **Automatic** once to let the system manage capabilities from then on. Home Assistant automations that set this option should use `automatic` or `shadow`.

**Predictive readiness** reflects the current heating or cooling direction. Not ready yet means no capability has enough evidence yet. Partially ready means some have qualified. Ready means every evaluated zone qualifies for all four capabilities. Evaluation paused means there is no current plan to review. Check each zone's `ready`, `missing` and `enabled` attributes and the house `withheld` reasons. The existing `approval_limit` attribute reports the selected mode. Shadow can show Ready with no enabled capabilities. See [validation and rollback](docs/VALIDATION.md#rollback).

### Daily comfort score

Each minute of trusted temperature data in an enabled zone counts once. Two zones observed for an hour contribute 120 zone-minutes. If one spends 30 minutes outside its band, the score is 75%. The band includes preset and presence adjustments and excludes temporary efficiency and quiet-night widening. The score starts at local midnight and remains unknown until there is a usable interval. It skips missing readings, restarts and gaps longer than three minutes.

The attributes show observed minutes, minutes outside the band and peak deviations above and below it in K, both overall and per zone. House AC energy in kWh is reported separately with its own coverage. It comes from your configured AC counters or, when none are configured, the qualified AC power estimate. Counters that advance in coarse steps can miss short runs. They never supply instantaneous AC watts or determine compressor starts. Missing energy data leaves the comfort percentage unchanged.

### Suggest opening windows

Enable the **Suggest opening windows** switch on the house device. When dominant mode is cool, a room is ≥ 2 K warmer than outdoors, and presence is detectable, the integration:

1. Turns on `binary_sensor.*_window_suggestion` (use in automations/notifications).
2. Holds mechanical cooling for that zone for 15 minutes.
3. Cools anyway after the grace period if the window stays closed.

If the switch is off, or no presence entity is configured, the integration always cools and never assumes you can open a window.

### Fan assist (multi-split)

When one zone needs cooling and another is too cold, the cold zone may receive `fan_only` to mix house air — but only after the coil has been dry for 30 minutes (avoids re-evaporating condensate). Disable via the **Fan assist** switch.

## Dashboard

See [`examples/dashboard.yaml`](examples/dashboard.yaml) for Lovelace cards and a sample automation that notifies when opening windows is suggested.

Quick start — add a **Entities** card:

```yaml
type: entities
title: Adaptive Comfort
entities:
  - entity: climate.adaptive_comfort_house
  - entity: sensor.adaptive_comfort_house_load
  - entity: sensor.adaptive_comfort_power_headroom
  - entity: sensor.adaptive_comfort_dominant_mode
  - entity: sensor.adaptive_comfort_house_cop
  - entity: binary_sensor.adaptive_comfort_window_suggestion
  - entity: binary_sensor.adaptive_comfort_shedding_active
```

Replace entity IDs with yours (Settings → Devices → Adaptive Comfort → copy entity IDs).

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements_test.txt ruff
python -m pytest -q tests
ruff check . && ruff format --check .
```

CI runs ruff, hassfest, HACS validation, and pytest on Python 3.13.

## Diagnostics

**Settings → Devices & services → Adaptive Comfort → ⋮ → Download diagnostics** exports model state, subentry config, and runtime snapshot for debugging.

## Live validation

After installing via HACS, follow [Getting started](docs/GETTING_STARTED.md), then the checklist in [`docs/VALIDATION.md`](docs/VALIDATION.md).

## License

MIT
