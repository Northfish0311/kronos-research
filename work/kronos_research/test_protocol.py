import json, unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from kronos_cal120 import losses,fit_candidates,apply_spec,bootstrap_delta,aggregates,Experiment

ROOT=Path(__file__).resolve().parents[2]/'outputs/kronos-two-year-2026-11-02'
TEST_TEMP=Path(__file__).resolve().parent/'test-temp'
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        TEST_TEMP.mkdir(exist_ok=True)

    def test_flat_is_anchor_price_not_zero_price(self):
        true=np.array([[.1,-.1]])
        expected=(.1/1.1+.1/.9)/2*100
        self.assertAlmostEqual(losses(np.zeros_like(true),true)[0],expected)
        self.assertAlmostEqual(losses(np.full_like(true,-1),true)[0],100.)

    def test_model_not_present_in_zero_scale_metric(self):
        truth=np.array([[.2,-.1]])
        self.assertEqual(losses(np.array([[.9,.8]])*0,truth)[0],losses(np.array([[-.8,.4]])*0,truth)[0])
        self.assertNotEqual(losses(np.array([[.9,.8]]),truth)[0],losses(np.array([[-.8,.4]]),truth)[0])

    def test_calibration_recovers_known_slope_and_drift(self):
        rng=np.random.default_rng(811)
        p=rng.uniform(-.1,.1,(10,120)); true=.7*p+.02*np.arange(1,121)/120
        b={k:p.copy() for k in ['mean32','mean64','median64','trimmed64']}
        spec=fit_candidates(b,true)['affine_mean64']
        self.assertAlmostEqual(spec['scale'],.7)
        self.assertAlmostEqual(spec['drift_at_120'],.02)
        self.assertLess(losses(apply_spec(b,spec),true).max(),1e-12)

    def test_chronological_labels_and_grouped_dates(self):
        p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
        dates={s:[x for x in p['windows'] if x['split']==s] for s in ['calibration','validation','test']}
        for a,b in [('calibration','validation'),('validation','test')]:
            self.assertLessEqual(max(pd.Timestamp(x['target_end_exclusive']) for x in dates[a]),
                                 min(pd.Timestamp(x['issued_at']) for x in dates[b]))
        for split,windows in dates.items():
            d=pd.DataFrame(windows)
            self.assertTrue((d.groupby('issued_at').asset.nunique()==2).all())
        test=pd.DataFrame(dates['test']).drop_duplicates('issued_at').sort_values('issued_at')
        self.assertTrue((pd.to_datetime(test.issued_at).diff().dropna()==pd.Timedelta(hours=120)).all())
        self.assertEqual(len(p['comparison']),54)

    def test_bootstrap_groups_correlated_assets(self):
        rows=[dict(issued_at=str(i),asset=a,candidate=1.,flat=2.) for i in range(4) for a in ['a','b']]
        out=bootstrap_delta(rows,'candidate','flat')
        self.assertEqual(out['date_blocks'],4)
        self.assertEqual(out['ci95_pp'],[-1.,-1.])

    def test_wrong_sample_count_is_not_mislabeled_as_64(self):
        with self.assertRaisesRegex(ValueError,'exactly 64'):
            aggregates(np.zeros((32,120,6)))

    def test_changed_runtime_params_reject_before_loading_data(self):
        protocol=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
        protocol['temperature']=.8
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(TEST_TEMP.resolve()))
            (Path(tmp)/'protocol.json').write_text(json.dumps(protocol),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Runtime parameters'):
                Experiment(Path(tmp))

    def test_completed_forecast_cannot_be_overwritten(self):
        from forecast import forecast
        with tempfile.TemporaryDirectory(dir=TEST_TEMP) as tmp:
            self.assertTrue(Path(tmp).resolve().is_relative_to(TEST_TEMP.resolve()))
            folder=Path(tmp);(folder/'summary.json').write_text('{}')
            with self.assertRaisesRegex(FileExistsError,'immutable'):
                forecast(folder/'missing-root',folder)

if __name__=='__main__':unittest.main()
