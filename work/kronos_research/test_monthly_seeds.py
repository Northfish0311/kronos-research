"""Offline regression tests for study 25. Never write to the research archive."""
import unittest
import pandas as pd

from series_25_monthly_seeds import (LOOKBACKS, METHODS, ORIGINAL, combine, evaluate, paired,
                                    score, source_panel, stability, stress)


class TestReseeding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        original = source_panel().reset_index()
        cls.negative_control = combine(pd.concat([
            original.assign(lookback=n, s0=original[f"raw{n}"],
                            s1=original[f"raw{n}"], s2=original[f"raw{n}"])
            for n in LOOKBACKS], ignore_index=True))

    def test_duplicate_input_matches_all_original_scores(self):
        tables = evaluate(self.negative_control)
        flips = tables["stability.csv"]
        for col in ("disagreement", "changed", "gained_hits", "lost_hits"):
            self.assertFalse(flips[col].any())
        keys = ["group","asset","lookback"]
        raw = pd.read_csv(ORIGINAL/"scores.csv").rename(columns={"raw_mape":"mape"})
        expected = raw.set_index(keys).sort_index()
        scores = tables["scores.csv"]
        for method in METHODS:
            got = scores[scores.method==method].drop(columns="method").set_index(keys).sort_index()
            self.assertEqual(len(got),36)
            pd.testing.assert_frame_equal(got,expected[got.columns],rtol=0,atol=1e-9,check_dtype=False)

    def test_neutral_and_no_trades(self):
        w = combine(pd.DataFrame(dict(anchor=[100.,100.], actual=[101.,98.], short_pct=[-1.,2.],
                                      s0=[100.,100.], s1=[101.,102.], s2=[99.,98.])))
        self.assertEqual(stability(w)["disagreement"], 2)
        self.assertEqual(stability(w)["changed"], 0)
        for name in ("s0","pooled3"):
            s = score(w,name)
            self.assertEqual((s["hits"],s["down_signals"],s["per_date_pct"]),(0,0,0))
            self.assertTrue(pd.isna(s["mean_net_pct"]))

    def test_mean_endpoint_can_disagree_with_majority(self):
        w = combine(pd.DataFrame(dict(anchor=[100.,100.],actual=[104.,94.],short_pct=[-4.,6.],
                                      s0=[99.,101.],s1=[99.,101.],s2=[108.,92.])))
        s = stability(w)
        self.assertEqual(w.down_votes.tolist(), [2,1])
        self.assertEqual(w.pooled3.tolist(), [102.,98.])
        self.assertEqual((s["changed"],s["gained_hits"],s["lost_hits"]),(2,2,0))
        self.assertEqual((s["removed_down"],s["added_down"]),(1,1))
        self.assertEqual(score(w,"pooled3")["per_date_pct"],3.)

    def test_unmatched_date_cannot_be_paired(self):
        w = self.negative_control.query("asset=='ETHUSDT'").iloc[1:]
        with self.assertRaises(AssertionError):
            list(paired(w))

    def test_stress_adds_one_loss_without_replacing_worst(self):
        w = pd.DataFrame(dict(short_pct=[10.,9.,8.,7.,6.,5.,-2.],anchor=[100.]*7,s0=[99.]*7))
        s = stress(w,"s0")
        self.assertEqual(s["drop5_pct"], 1.5)
        self.assertEqual(s["add_loss_pct"], 39./8)
        self.assertEqual(s["both_pct"], -1./3)


if __name__ == "__main__":
    unittest.main()
