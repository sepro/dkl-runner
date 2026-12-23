"""Go-Explore rules for a level that goes up: no enemy bounce (S15), no long way down (S16)."""

from types import SimpleNamespace

from dkl_agents.goexplore.climb import ClimbRules

KRITTER, BEAVER = 0x4D07, 0x4CC4


def rules(
    kind: int = KRITTER, banned: tuple[int, ...] = (KRITTER,), descent: int | None = 56
) -> ClimbRules:
    below = SimpleNamespace(update_function=kind, x=105.0, y=120.0)
    return ClimbRules(list(banned), descent, lambda: [below])


def fall_and_rise(climb: ClimbRules) -> str | None:
    stops = [climb.check(0x29, 100.0, y, True) for y in (90.0, 96.0, 101.0, 98.0)]
    return next((s for s in stops if s), None)


def test_only_a_bounce_on_a_banned_type_ends_the_run():
    assert fall_and_rise(rules()) == "S15"
    assert fall_and_rise(rules(BEAVER)) is None
    assert fall_and_rise(rules(banned=())) is None


def test_standing_far_below_the_highest_place_ends_the_run():
    climb = rules()
    for _ in range(40):
        assert climb.check(0x28, 50.0, 500.0, True) is None
    assert climb.check(0x29, 50.0, 520.0, True) is None
    for y in (530.0, 545.0, 556.0):
        assert climb.check(0x28, 50.0, y, True) is None
    assert climb.check(0x29, 50.0, 580.0, True) is None  # in the air: not yet
    assert climb.check(0x28, 50.0, 580.0, True) == "S16"


def test_a_state_saved_during_the_fall_still_sees_the_bounce():
    first = rules()
    for y in (90.0, 96.0, 101.0):
        assert first.check(0x29, 100.0, y, True) is None
    second = rules()
    second.reset(first.memory())  # the run goes on from the archive
    assert second.check(0x29, 100.0, 98.0, True) == "S15"


def test_the_highest_place_goes_with_the_saved_state():
    climb = rules()
    climb.reset((400.0, 0, None, 0.0, 0))
    stops = [climb.check(0x28, 50.0, 500.0, True) for _ in range(40)]
    assert stops[:30] == [None] * 30 and stops[30] == "S16"
    climb.reset((400.0, 0, None, 0.0, 0))
    assert climb.check(0x28, 50.0, 500.0, False) is None  # a bonus room has its own heights
