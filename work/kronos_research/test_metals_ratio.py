"""Offline study 30 regression tests. No price files, model or network."""
from datetime import datetime, timedelta, timezone
from math import log1p, sqrt
from random import Random
from statistics import fmean, pstdev
import unittest
from unittest.mock import patch

if __package__:
    from . import series_30_metals_ratio as study
else:
    import series_30_metals_ratio as study


def archive():
    """Use synthetic times with exactly the start, end and count of the frozen clock."""
    start = datetime(2014, 1, 28, 15, tzinfo=timezone.utc)
    end = datetime(2026, 12, 22, 15, tzinfo=timezone.utc)
    span = (end-start) // timedelta(hours=1)
    dates = [(start + timedelta(hours=i*span//636)).isoformat() for i in range(637)]
    rows = []
    for i in range(636):
        for j, symbol in enumerate(study.SYMBOLS):
            seed = 20270000+2*i+j if i < 527 else 20261230+2*(i-527)+j
            rows.append(dict(index=i, seed=seed, symbol=symbol, issue=dates[i], due=dates[i+1],
                             realized=((i*(7+j))%29-14)/100, samples=[(i%7-3+j)/100]*64,
                             schedule_error_hours=0, context_extra=0, target_extra=0))
    return rows


class TestRatio(unittest.TestCase):
    def test_log_ratio_uses_last_twenty_issues_including_today(self):
        history = [i*.001 for i in range(1, 21)]
        spread = [100.] + [.01]*19
        raw, one, three, vol, s1, s3, z = study.features(-.08, history, spread)
        self.assertEqual((raw, one, s1), (-.08, .02, .01))
        self.assertAlmostEqual(three, .019 + .018 + .02)
        self.assertAlmostEqual(vol, pstdev(history))
        self.assertAlmostEqual(s3, .03)
        self.assertAlmostEqual(z, (19 - 9.5)/pstdev(range(20)))
        self.assertEqual(study.features(0, history, [0.]*20)[-1], 0.)

    def test_slope_penalty_train_scaling_and_constant_columns(self):
        # Only one varying feature, so the OLS prediction is shrunk around
        # the training target mean by 1/(1+0.1). New constants map to zero.
        train = [((x,) + (.1,)*6, .03 + .5*x) for x in (0., 1., 2., 3.)]
        own, ratio = study.forecasts(train, (7.,) + (99.,)*6)
        self.assertAlmostEqual(own, .78 + (7-1.5)*.5/1.1)
        self.assertAlmostEqual(own, ratio)
        # Adding an exact duplicate of that feature halves its effective penalty.
        collinear = [(x[:6] + (x[0],), y) for x, y in train]
        own, ratio = study.forecasts(collinear, (7.,) + (99.,)*5 + (7.,))
        self.assertAlmostEqual(own, .78 + (7-1.5)*.5/1.1)
        self.assertAlmostEqual(ratio, .78 + (7-1.5)*.5/1.05)

    def test_causal_fit_and_expanding_boundaries(self):
        rows = archive()
        it = study.walk(rows)
        gold, silver, next_gold = next(it), next(it), next(it)
        self.assertEqual((gold["index"], silver["index"], gold["train_n"]), (120, 120, 100))
        self.assertEqual((next_gold["index"], next_gold["train_n"]), (121, 101))
        self.assertEqual(gold["due"], next_gold["issue"])
        self.assertEqual(gold["momentum"], rows[238]["realized"])
        self.assertAlmostEqual(gold["log1"], log1p(rows[238]["realized"]))
        self.assertAlmostEqual(gold["spread1"], gold["log1"] - silver["log1"])
        self.assertEqual(gold["spread1"], silver["spread1"])
        self.assertAlmostEqual(gold["flat_error"], abs(gold["realized"])*100/(1+gold["realized"]))
        rows[240]["realized"] = .90
        rows[241]["realized"] = -.40
        changed = study.walk(rows)
        for before in (gold, silver):
            after = next(changed)
            for name in study.FEATURES + ("own", "ratio", "momentum"):
                self.assertEqual(before[name], after[name])
        self.assertNotEqual(next_gold["ratio"], next(changed)["ratio"])

    def test_malformed_entries_rejected_before_scoring(self):
        for key, value in [("due", "2017-11-23T01:00:00+00:00"), ("seed", 2),
                           ("realized", -1.), ("samples", [0.]*63),
                           ("samples", [float("nan")]*64), ("realized", True)]:
            rows = archive()
            rows[-1][key] = value
            with self.subTest(key=key), self.assertRaises(AssertionError):
                next(study.walk(rows))
        with self.assertRaises(AssertionError):
            next(study.walk(archive()[:-1]))

    def test_joint_shuffle_and_ties(self):
        # The same date permutation must apply to both metals, even though
        # their scales and exposure to each realization differ.
        groups = {sym: [{"ratio": m*i, "realized": m*i} for i in range(4)]
                  for sym, m in zip(study.SYMBOLS, [.05, -.03])}
        out = list(study.timing("all", groups, draws=17))
        rng = Random(20261230)
        previous = []
        for _ in range(17):
            order = list(range(4))
            rng.shuffle(order)
            previous.append(fmean(abs(m*(order[i]-i))*100/(1+m*i)
                                   for m in (.05, -.03) for i in range(4)))
        self.assertAlmostEqual(out[-1]["shuffle_mean"], fmean(previous))
        self.assertEqual(out[-1]["shuffle_le"], previous.count(0))
        self.assertEqual(out[-1]["mape"], 0.)
        for records in groups.values():
            for row in records:
                row["ratio"] = 0.
        self.assertEqual([r["shuffle_le"] for r in study.timing("all", groups, 17)], [17]*3)

    def test_reporting_counts_and_direction_only_on_calls(self):
        rows = archive()
        # Test the histogram and report without expensive repeated fits.
        with patch.object(study, "forecasts", return_value=(0., .01)):
            windows = list(study.walk(rows))
        self.assertEqual(len(windows), 1032)
        self.assertEqual(windows[-1]["train_n"], 615)
        base_intervals, base_timing = study.intervals, study.timing
        with patch.object(study, "intervals",
                          side_effect=lambda d, alpha: base_intervals(d, draws=19, alpha=alpha)) as ci, \
             patch.object(study, "timing", side_effect=lambda g, p: base_timing(g, p, draws=13)):
            tables = study.summarize(windows)
        self.assertEqual({k: len(v) for k, v in tables.items()},
                         {"windows.csv": 1032, "scores.csv": 45, "comparisons.csv": 18, "timing.csv": 9})
        self.assertEqual([c.kwargs["alpha"] for c in ci.call_args_list], [.025]*3)
        scores = {(r["group"], r["symbol"], r["method"]): r for r in tables["scores.csv"]}
        for group, n in (("earlier",407), ("reused",109), ("all",516)):
            for sym in study.SYMBOLS:
                own, ratio, raw = [scores[group, sym, name] for name in ("own","ratio","raw")]
                self.assertEqual((own["hits"], own["calls"], own["always_up"]), (0, 0, 0))
                self.assertEqual((ratio["calls"], ratio["n"], ratio["hits"]), (n, n, ratio["always_up"]))
                self.assertLess(raw["calls"], n)
            pooled = scores[group, "pooled", "ratio"]
            self.assertEqual((pooled["n"], pooled["hits"]), (n, ""))
            self.assertAlmostEqual(pooled["mape"], fmean(scores[group,s,"ratio"]["mape"] for s in study.SYMBOLS))

    def test_primary_requires_both_comparisons_and_strict_bounds(self):
        comparisons = [dict(group="earlier", symbol="pooled", baseline=base, delta=-.1, ci_hi=-.01)
                       for base in ("own", "flat")]
        self.assertTrue(study.passes_primary(comparisons))
        for field in ("delta", "ci_hi"):
            self.assertFalse(study.passes_primary([comparisons[0], dict(comparisons[1], **{field:0.})]))


if __name__ == "__main__":
    unittest.main()
