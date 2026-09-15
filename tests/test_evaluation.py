import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from stas_habitat.evaluate import METHODS, validate_predictions, holm_adjust, paired_delong, evaluate
from stas_habitat._archived_statistics import bootstrap_auc_ci, decision_curve, calibration_bins


def fixture():
    rng = np.random.default_rng(19)
    y = np.tile([0, 1], 24)
    frame = pd.DataFrame({'case_id': [f'SYNTHETIC_{i:03}' for i in range(len(y))], 'label': y})
    for key in METHODS:
        frame[key] = rng.uniform(0, 1, len(y))
    return frame


class EvaluationTests(unittest.TestCase):
    def test_holm_known_values(self):
        np.testing.assert_allclose(holm_adjust([.04, .001, .03]), [.06, .003, .06])

    def test_reject_duplicate_missing_and_invalid(self):
        cases = [('case_id', None), ('label', .5), (METHODS[0], np.nan), (METHODS[0], 1.1)]
        for column, value in cases:
            frame = fixture()
            frame[column] = frame[column].astype(object)
            frame.loc[0, column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                validate_predictions(frame)
        frame = fixture()
        frame.loc[1, 'case_id'] = frame.loc[0, 'case_id']
        with self.assertRaises(ValueError):
            validate_predictions(frame)

    def test_degenerate_comparison_flagged(self):
        frame = fixture()
        y, p = frame.label.to_numpy(), frame[METHODS[0]].to_numpy()
        self.assertEqual(paired_delong(y, p, p)['status'], 'degenerate_covariance')

    def test_delong_auc_matches_pairwise_definition(self):
        frame = fixture()
        y = frame.label.to_numpy()
        a, b = (frame[k].to_numpy() for k in METHODS[:2])
        result = paired_delong(y, a, b)
        for p, key in [(a, 'auc_a'), (b, 'auc_b')]:
            pos, neg = p[y == 1], p[y == 0]
            oracle = ((pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean())
            self.assertAlmostEqual(result[key], oracle, places=12)

    def test_bootstrap_deterministic(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .2, .8, .9])
        a = bootstrap_auc_ci(y, p)
        self.assertEqual(a, bootstrap_auc_ci(y, p))
        self.assertEqual(a[:2], (1., 1.))
        self.assertTrue(0 < a[2] <= 1000)

    def test_calibration_and_dca_known_values(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([.1, .2, .8, .9])
        model, all_curve, none = decision_curve(y, p, np.array([.5]))
        np.testing.assert_allclose(model, [.5])
        np.testing.assert_allclose(all_curve, [0.])
        np.testing.assert_allclose(none, [0.])
        bins = calibration_bins(y, np.full(4, .5), 10)
        self.assertEqual(bins.bin_n.sum(), 4)
        self.assertEqual(len(bins), 1)
        self.assertEqual(bins.iloc[0].observed_frequency, .5)

    def test_four_method_outputs_and_frozen_operating_points(self):
        frame = fixture()
        results = evaluate(frame, {key: .5 for key in METHODS})
        self.assertEqual(len(results['metrics']), 4)
        self.assertEqual(len(results['delong_holm']), 6)
        self.assertTrue(results['delong_holm'].holm_p.notna().all())
        self.assertEqual(len(results['dca']), 4 * 111)
        self.assertFalse(any('ci_' in c for c in results['calibration'].columns))
        for row in results['metrics'].to_dict('records'):
            self.assertEqual(row['tn'] + row['tp'] + row['fn'] + row['fp'], len(frame))
            self.assertAlmostEqual(row['auc'], roc_auc_score(frame.label, frame[row['method']]))

    def test_invalid_threshold_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(fixture(), {key: float('nan') for key in METHODS})
