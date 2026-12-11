import time
from gateway import common


def test_quota_left_is_zero_while_kaggle_reports_weekly_cap():
    s = {"quota": {}, "accounts": {"kg4": {"quota_exhausted_until": time.time() + 3600}}}
    assert common.quota_left_h("kg4", s) == 0.0
    # The local estimate still applies to other accounts and after the reset passes.
    assert common.quota_left_h("kg5", s) == common.QUOTA_LIMIT / 3600
    s["accounts"]["kg4"]["quota_exhausted_until"] = time.time() - 1
    assert common.quota_left_h("kg4", s) == common.QUOTA_LIMIT / 3600


def test_mark_quota_exhausted_sets_flag_and_zeroes_left_h():
    import time as _time
    from gateway import common
    name = "kg_unit_test_flag"
    until = common.mark_quota_exhausted(name)
    try:
        s = common.read_state()
        st = (s.get("accounts") or {}).get(name) or {}
        assert st.get("quota_exhausted_until", 0) > _time.time()
        assert st["quota_exhausted_until"] == int(until)
        assert common.quota_left_h(name, s) == 0.0
    finally:
        with common.mutate_state() as s:
            (s.get("accounts") or {}).pop(name, None)
