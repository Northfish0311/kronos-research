"""Regression tests for the paired chronology, estimator and risk controls."""
from datetime import datetime, timedelta, timezone
from statistics import fmean, pstdev
import copy
import unittest

if __package__:
    from . import series_29_metals_history as history
    from . import series_31_metals_intervals as risk
else:
    import series_29_metals_history as history
    import series_31_metals_intervals as risk


def synthetic():
    """Generate a clock independent of archived quotes but preserving boundary invariants."""
    result = []
    first = datetime(2014,1,28,15,tzinfo=timezone.utc)
    end = datetime(2026,12,22,15,tzinfo=timezone.utc)
    hours = (end - first) // timedelta(hours=1)
    ts = [(first + timedelta(hours=i * hours // 636)).isoformat() for i in range(637)]
    for i in range(636):
        for j, symbol in enumerate(history.SYMBOLS):
            seed = 20270000+2*i+j if i < 527 else 20261230+2*(i-527)+j
            result.append(dict(index=i, symbol=symbol, issue=ts[i], due=ts[i+1],
                               context_extra=0, target_extra=0, schedule_error_hours=0, seed=seed,
                               realized=.01 if j==0 else -.02, samples=[.02] * 64))
    return result


class HistoryTests(unittest.TestCase):
    def test_cross_asset_no_leakage(self):
        data = synthetic()
        w = list(history.walk(data))
        self.assertEqual((w[0]["index"], len(w)), (8, 1256))
        self.assertEqual((w[0]["scale"],w[1]["scale"]), (.5,0.))
        self.assertAlmostEqual(w[0]["raw_error"], 1/1.01)
        self.assertAlmostEqual(w[1]["raw_error"], 4/.98)
        for row in data[16:]:
            row["realized"] *= -1
        new = list(history.walk(data))
        self.assertEqual([r["scale"] for r in w[:2]],[r["scale"] for r in new[:2]])
        self.assertNotEqual(w[-1]["scale"], new[-1]["scale"])

    def test_same_dates_exclusion(self):
        rows = synthetic()
        rows[16]["context_extra"] = 2
        rows[19]["target_extra"] = 1
        groups = dict(history.groups(list(history.walk(rows))))
        self.assertEqual([len(groups[g]) for g in ("earlier","reused","all","joint_clean")],
                         [1038,218,1256,1034])
        self.assertEqual(groups["joint_clean"][0]["index"], 10)
        self.assertEqual(history.diagnostics(groups["all"][1::2],"calibrated")["calls"], 0)

    def test_invalid_clock_and_inputs(self):
        for field, bad in (("due","2015-02-01T00:00:00+00:00"), ("seed",1), ("samples",[1.]*63),
                           ("symbol","silver"),("realized",float("nan")),("target_extra",-1)):
            data = synthetic()
            data[20][field] = bad
            with self.subTest(field=field), self.assertRaises(AssertionError):
                list(history.walk(data))

    def test_bootstrap_wrap_and_partial(self):
        from random import Random
        x = [1., -.5, 2., .1, .2, -.2, .4]
        rng = Random(20261230)
        means = []
        for _ in range(100):
            a,b = rng.randrange(len(x)), rng.randrange(len(x))
            means.append(fmean([x[(a+i)%7] for i in range(4)]+[x[(b+i)%7] for i in range(3)]))
        for alpha in (.025,.05):
            lo, hi = dict(history.intervals({"a": x}, draws=100,alpha=alpha))["a"]
            self.assertAlmostEqual(lo,history.quantile(sorted(means),alpha/2))
            self.assertAlmostEqual(hi,history.quantile(sorted(means),1-alpha/2))


class IntervalTests(unittest.TestCase):
    def test_normalization_and_rank(self):
        rows = synthetic()[::2][:122]
        y = [(i%13-6)*.002 + i*.00004 for i in range(122)]
        for r, actual in zip(rows,y):
            r.update(realized=actual,samples=[-.01]*32+[.015]*32)
        out = list(risk.evaluate(rows))
        self.assertEqual(len(out),8)
        for i in (120,121):
            k = next(r for r in out if r["index"]==i and r["method"]=="kronos_cal")
            prior = [max(0., -.01-y[t],y[t]-.015)/pstdev(y[t-20:t]) for t in range(i-100,i)]
            addition = sorted(prior,reverse=True)[9]*pstdev(y[i-20:i])
            self.assertAlmostEqual(k["lower"], -.01-addition)
            self.assertAlmostEqual(k["upper"], .015+addition)
            self.assertEqual(k["covered"]+k["below"]+k["above"],1)

    def test_current_target_excluded(self):
        rows = synthetic()[::2][:122]
        old = list(risk.evaluate(rows))
        changed = copy.deepcopy(rows)
        changed[120]["realized"] = -.5
        new = list(risk.evaluate(changed))
        for a,b in zip(old[:4],new[:4]):
            self.assertEqual((a["lower"],a["upper"]),(b["lower"],b["upper"]))
            self.assertGreater(b["winkler"],a["winkler"])
        self.assertEqual(new[0]["sd"],1e-8)
        self.assertAlmostEqual(new[0]["winkler"],1040.)
        self.assertAlmostEqual(old[2]["width"],2.)
        self.assertEqual(old[2]["covered"],1)


if __name__ == "__main__":
    unittest.main()
