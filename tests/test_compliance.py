from app.compliance import Det, ViolationTracker, assess

PERSON = (100, 100, 200, 400)


def test_helmet_ok():
    dets = [Det("helmet", 0.9, (130, 95, 170, 135)), Det("vest", 0.8, (110, 180, 190, 300))]
    assert assess(PERSON, dets, ["helmet", "vest"]) == {"helmet": "ok", "vest": "ok"}


def test_missing_and_unknown():
    dets = [Det("no_helmet", 0.7, (130, 95, 170, 135))]
    assert assess(PERSON, dets, ["helmet", "vest"]) == {"helmet": "missing", "vest": "unknown"}


def test_gear_on_other_person_ignored():
    dets = [Det("helmet", 0.9, (530, 95, 570, 135))]
    assert assess(PERSON, dets, ["helmet"]) == {"helmet": "unknown"}


def test_debounce_and_cooldown():
    t = ViolationTracker(min_frames=3, cooldown_s=10)
    bad = {1: {"helmet": "missing"}}
    assert t.update(1, 0, bad) == [] and t.update(2, 0.1, bad) == []
    assert t.update(3, 0.2, bad) == [(1, "helmet")]
    assert t.update(4, 0.3, bad) == []          # cooldown
    assert t.update(5, 11, bad) == [(1, "helmet")]


def test_ok_resets_counter():
    t = ViolationTracker(min_frames=3, cooldown_s=0)
    t.update(1, 0, {1: {"vest": "missing"}}); t.update(2, 1, {1: {"vest": "missing"}})
    t.update(3, 2, {1: {"vest": "ok"}})
    assert t.update(4, 3, {1: {"vest": "missing"}}) == []
