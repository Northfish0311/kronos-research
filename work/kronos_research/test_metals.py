"""Study 28 regression tests with synthetic endpoint archives, standard library only."""
from datetime import datetime, timedelta, timezone
import unittest

if __package__:
    from . import series_28_metals as score
else:
    import series_28_metals as score


def archive():
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    step = timedelta(hours=178)  # 120 observed bars plus hypothetical market closures
    rows = []
    for i in range(106):
        issue = end - (106 - i) * step
        for j, symbol in enumerate(("XAUUSD", "XAGUSD")):
            rows.append(dict(index=i, seed=20261230 + i * 2 + j, symbol=symbol,
                             issue=issue.isoformat(), due=(issue + step).isoformat(),
                             schedule_error_hours=-2, samples=[0.25] * 64,
                             realized=-0.125 if j else 0.125))
    return rows


class TestMetals(unittest.TestCase):
    def test_warmup_and_matched_dates(self):
        source = archive()
        windows = list(score.walk(source))
        self.assertEqual(len(windows), 196)
        self.assertEqual([(r["symbol"], r["issue"], r["due"]) for r in windows],
                         [(r["symbol"], r["issue"], r["due"]) for r in source[16:]])
        for gold, silver in zip(windows[::2], windows[1::2]):
            self.assertEqual((gold["scale"], silver["scale"]), (0.5, 0))
            self.assertEqual((gold["calibrated"], silver["calibrated"]), (0.125, 0))

    def test_no_lookahead_and_tie_break(self):
        # All past forecasts are flat, so all scales tie at the first scored date.
        rows = archive()
        for row in rows[:16]:
            row["samples"] = [0.] * 64
        positive = list(score.walk(rows))
        rows[16]["realized"] = -0.125
        negative = list(score.walk(rows))
        self.assertEqual((positive[0]["scale"], negative[0]["scale"]), (0, 0))
        self.assertEqual(positive[0]["calibrated"], 0)
        # Window 8 has matured exactly at issue 9. Its label may affect only
        # subsequent forecasts of the same instrument.
        self.assertEqual((positive[2]["scale"], negative[2]["scale"]), (0.5, 0))
        self.assertEqual(positive[1::2], negative[1::2])

    def test_realized_price_denominator_applies_to_calibration_too(self):
        self.assertAlmostEqual(score.loss(0.25, -0.125), 100 * 3 / 7)
        self.assertAlmostEqual(score.loss(0, 0.125), 100 / 9)
        rows = archive()
        for i, gold in enumerate(rows[:16:2]):
            gold.update(samples=[0.5] * 64, realized=0.5 if i < 5 else -0.5)
        # Raw wins five of eight under return MAE. MAPE weights the three
        # falls three times as much, so the optimum must instead be flat.
        self.assertEqual(next(score.walk(rows))["scale"], 0)

    def test_quantiles_use_sorted_paths_and_linear_interpolation(self):
        rows = archive()
        rows[16]["samples"] = [k / 100 for k in reversed(range(64))]
        first = next(score.walk(rows))
        self.assertAlmostEqual(first["q05"], 0.0315)
        self.assertAlmostEqual(first["q95"], 0.5985)
        self.assertAlmostEqual(first["raw"], 0.315)

    def test_count_flat_abstentions_and_strict_wins(self):
        source = archive()
        source[-1].update(samples=[0.] * 64, realized=0.)
        scores = list(score.summary(list(score.walk(source))))
        self.assertEqual(len(scores), 6)
        by_key = {(r["symbol"], r["method"]): r for r in scores}
        for symbol in ("XAUUSD", "XAGUSD"):
            for method in ("flat", "raw", "calibrated"):
                r = by_key[symbol, method]
                self.assertEqual(r["n"], 98)
                self.assertEqual(r["always_up"], 98 if symbol == "XAUUSD" else 0)
                if method == "flat":
                    self.assertEqual((r["calls"], r["hits"], r["wins"]), (0, 0, 0))
                    self.assertEqual((r["delta"], r["ci_lo"], r["ci_hi"]), (0, 0, 0))
        gold = by_key["XAUUSD", "raw"]
        self.assertEqual((gold["calls"], gold["hits"], gold["wins"]), (98, 98, 0))
        self.assertAlmostEqual(gold["mape"], 100 / 9)
        adjusted = by_key["XAUUSD", "calibrated"]
        self.assertEqual((adjusted["wins"], adjusted["zero_scale"], adjusted["mape"]), (98, 0, 0))
        for key in ("delta", "ci_lo", "ci_hi"):
            self.assertAlmostEqual(adjusted[key], -100 / 9)
        silver = by_key["XAGUSD", "raw"]
        self.assertEqual((silver["calls"], silver["hits"], silver["wins"]), (97, 0, 0))
        self.assertAlmostEqual(silver["coverage"], 1 / 98)
        abstain = by_key["XAGUSD", "calibrated"]
        self.assertEqual((abstain["calls"], abstain["hits"], abstain["zero_scale"]), (0, 0, 98))
        self.assertEqual(abstain["delta"], 0)

    def test_invalid_inputs_rejected(self):
        for field, value in [("symbol", "XAGUSD"), ("seed", 17), ("index", 9),
                             ("schedule_error_hours", 1), ("realized", -1.0),
                             ("samples", [0.0] * 63), ("samples", [float("nan")] * 64)]:
            rows = archive()
            rows[16][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                list(score.walk(rows))

    def test_reject_overlap_even_when_both_symbols_match(self):
        rows = archive()
        for row in rows[16:18]:
            issue = datetime.fromisoformat(row["issue"])
            row["issue"] = (issue - timedelta(hours=1)).isoformat()
        with self.assertRaises(AssertionError):
            list(score.walk(rows))

    def test_reject_wrong_count_and_impossible_schedule(self):
        rows = archive()
        for bad in (rows[:-1], rows + rows[-2:]):
            with self.assertRaises(AssertionError):
                list(score.walk(bad))
        # Anchor spacing is 178 hours. The forecast schedule must fit 120
        # hourly bars between 120 and 288 whole hours after issue.
        for offset in (-59, 111, 0.5, float("inf")):
            for r in rows[16:18]:
                r["schedule_error_hours"] = offset
            with self.subTest(offset=offset), self.assertRaises(AssertionError):
                list(score.walk(rows))

    def test_bootstrap_preserves_blocks_and_reuses_draws(self):
        draws = list(score.bootstrap(98, draws=20))
        self.assertEqual(draws, list(score.bootstrap(98, draws=20)))
        for draw in draws:
            self.assertEqual(len(draw), 98)
            self.assertTrue(all(0 <= n < 98 for n in draw))
            for i in range(1, len(draw)):
                if i % 4:
                    self.assertEqual(draw[i], (draw[i-1] + 1) % 98)


if __name__ == "__main__":
    unittest.main()
