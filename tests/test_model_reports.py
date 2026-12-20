"""Model evidence follows distinct accepted reports while physics keeps running."""

import math
from dataclasses import replace

import pytest

from custom_components.adaptive_comfort.core import model as M
from tests.model_support import heat, inputs, off, started, topology, zone

SINGLE = topology([zone("a", 10)])
PAIR = topology([zone("a", 10), zone("b", 12)])


@pytest.mark.parametrize("spike", [False, True])
def test_episode_and_humidity_only_see_accepted_reports(spike):
    action = replace(heat(), rh_pct=60)
    model, feed = started(SINGLE, {"a": 21}, [action], outdoor_c=21)
    for _ in range(16):
        model = feed.step(model, {"a": 21}, [action]).model
    count = model.tracker.open["a"].observed_count
    stamp = feed.ts
    for _ in range(9):
        feed.ts += 60
        feed.k += 1
        obs = feed.sample({}, [action])
        reading = M.NodeReading("a", 40 if spike else 21, 0.1, "src.a", stamp + int(spike))
        update = M.observe(model, replace(obs, readings=(reading,)), 60)
        assert update.accepted
        model = update.model
        assert model.state.filter.ts == feed.ts
        assert model.tracker.open["a"].samples[-1].ts == feed.ts
        assert model.tracker.open["a"].observed_count == count
        assert model.state.moisture["a"].last_ts == stamp
    recovered = feed.step(model, {"a": 21}, [action]).model
    assert recovered.tracker.open["a"].observed_count == count + 1
    assert recovered.state.moisture["a"].last_ts == feed.ts


def test_overlapping_starts_do_not_turn_time_together_into_activation_latency():
    model, feed = started(PAIR, {"a": 21, "b": 21}, [off(), off("b")])
    for _ in range(4):
        model = feed.step(
            model, {}, [heat(compressing=None), heat(zone_id="b", compressing=None)]
        ).model
    model = feed.step(model, {}, [heat(), off("b")]).model
    assert not model.delivery.latency
    model = feed.step(model, {}, [off(), off("b")]).model
    model = feed.step(model, {}, [heat(compressing=False), off("b")]).model
    model = feed.step(model, {}, [heat(), off("b")]).model
    assert model.delivery.latency["a|heat|activation_s"].count == 1


def test_activation_requires_a_start_and_uninterrupted_attribution():
    model, feed = started(PAIR, {"a": 21, "b": 21}, [heat(), off("b")])
    model = feed.step(model, {}, [heat(-1.5, None), off("b")]).model
    model = feed.step(model, {}, [heat(-1.5), off("b")]).model
    assert not model.delivery.latency
    model = feed.step(model, {}, [off(), off("b")]).model
    model = feed.step(model, {}, [heat(compressing=False), off("b")]).model
    model = feed.step(
        model, {}, [heat(compressing=None), heat(zone_id="b", compressing=None)]
    ).model
    model = feed.step(model, {}, [heat(), off("b")]).model
    assert not model.delivery.latency


def test_repeated_backward_clock_recovers_without_replaying_future_episode():
    model, feed = started(SINGLE, {"a": 21}, [off()])
    model = feed.step(model, {"a": 21}, [heat()]).model
    model.delivery.update_rate("a", M.Direction.HEAT, -1, 1, 20)
    model = feed.step(model, {"a": 21}, [off()], dt_s=-3600).model
    model = feed.step(model, {"a": 21}, [off()]).model
    assert model.state.filter.ts == feed.ts
    assert model.state.filter.last_obs_ts == (feed.ts,)
    assert model.delivery.rates
    assert not model.tracker.open
    assert not model.state.zones["a"].delivery.pending
    update = feed.step(model, {"a": 21}, [off()])
    assert update.innovations[0].accepted


def test_latent_ratio_uses_delivery_across_the_whole_measurement_interval():
    cool = M.ZoneObservation("a", M.ZoneMode.CONDITION, M.Direction.COOL, -1, True, 60)

    def ratio(steps):
        model, feed = started(SINGLE, {"a": 25}, [cool], outdoor_c=25)
        for _ in range(steps - 1):
            model = feed.step(model, {}, [replace(cool, rh_pct=None)], dt_s=300 / steps).model
        model = feed.step(model, {"a": 25}, [replace(cool, rh_pct=59.5)], dt_s=300 / steps).model
        return model.latent["a"].mean

    assert ratio(5) == pytest.approx(ratio(1))


def test_evaporated_mass_cannot_exceed_film_loss_on_a_coarse_grid(monkeypatch):
    # Sealed room: every gram the film loses must appear in the air.
    monkeypatch.setattr(M.PassiveRates, "k_out", lambda self, *a, **k: 0.0)
    volume = SINGLE.zone_volume("a")
    model, _ = started(SINGLE, {"a": 25}, [off()], outdoor_c=25)
    wet = M.MoistureState(0.009, 0.1)
    model.state = replace(model.state, moisture={"a": wet})
    snap = model.snapshot()
    plan = M.ActionPlan.start(None, {"a": M.ZoneAction.fan()})
    for grid in ((0, 900), tuple(range(0, 901, 60))):
        fc = M.forecast(snap, inputs(snap, 25), plan, grid, uncertainty=False)
        z = fc.zones["a"]
        source = snap.state.zones["a"].moisture_source_kg_h * 0.25
        evaporated = (z.humidity_ratio[-1] - wet.w) * M.AIR_DENSITY_KG_M3 * volume - source
        assert evaporated == pytest.approx(wet.film_kg - z.condensate_kg[-1])
        assert z.condensate_kg[-1] == pytest.approx(wet.film_kg * math.exp(-0.25 / M.EVAP_TAU_H))
