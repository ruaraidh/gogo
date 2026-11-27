import numpy as np

from gogo import scenario as sc
from states import sky, Scenario


def _scn(**kw):
    s = Scenario(spacecraft=(sc.SpacecraftSettings(**sky()),), duration_days=6.0)
    s = sc.replace(s, start_epoch=sc.epoch_for_first_transit(s.spacecraft[0], s.stations[0], 12.0))
    return s.vary(**kw) if kw else s


def test_first_transit_placement():
    s = _scn()
    assert abs(sc.first_transit(s, 0) - 12 * sc.HOUR) < 1.0


def test_windows_inside_horizon_and_missing_removed():
    s = _scn(missing_passes=(2, 3))
    w = sc.all_windows(s)
    assert all(0 <= a < b <= s.t_end for a, b in w)
    full = sc.all_windows(_scn())
    assert len(w) == len(full) - 2


def test_sample_times_include_every_pass_edge():
    s = _scn()
    w = sc.all_windows(s)
    t = sc.sample_times(w, s.t_end, grid_s=5 * sc.HOUR)
    for a, b in w:
        assert np.any(np.isclose(t, a)) and np.any(np.isclose(t, b))
    assert np.all(np.diff(t) > 0)


def test_knowledge_improves_within_each_pass():
    ev = sc.evolution(_scn(), grid_hours=4.0)
    for k, a, b, s0, s1, l0, l1 in ev.pass_table():
        assert s1 < s0


def test_missing_pass_never_helps():
    base = sc.evolution(_scn(), grid_hours=6.0)
    miss = sc.evolution(_scn(missing_passes=(3,)), grid_hours=6.0)
    assert miss.sigma_sky[-1] >= base.sigma_sky[-1] * (1 - 1e-9)
