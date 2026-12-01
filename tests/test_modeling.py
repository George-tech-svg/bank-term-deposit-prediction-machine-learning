import unittest

import pandas as pd

from src.modeling import MODEL_FEATURES, prepare_features


class PrepareFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.customer = {
            "age": 35,
            "job": "management",
            "marital": "married",
            "education": "tertiary",
            "default": "no",
            "balance": 2000,
            "housing": "no",
            "loan": "no",
            "contact": "cellular",
            "day": 15,
            "month": "mar",
            "campaign": 2,
            "pdays": -1,
            "previous": 0,
            "poutcome": "unknown",
        }

    def test_prepares_pre_call_features_without_duration(self):
        features = prepare_features(pd.DataFrame([self.customer]))

        self.assertEqual(list(features.columns), MODEL_FEATURES)
        self.assertNotIn("duration", features.columns)
        self.assertEqual(features.iloc[0]["campaign_previous"], 0)
        self.assertEqual(features.iloc[0]["multiple_contacts"], 0)
        self.assertEqual(features.iloc[0]["high_balance"], 0)

    def test_rejects_non_numeric_fields(self):
        customer = dict(self.customer, age="not-a-number")

        with self.assertRaisesRegex(ValueError, "age.*numeric"):
            prepare_features(pd.DataFrame([customer]))

    def test_rejects_missing_required_fields(self):
        customer = dict(self.customer)
        del customer["job"]

        with self.assertRaisesRegex(ValueError, "job"):
            prepare_features(pd.DataFrame([customer]))


if __name__ == "__main__":
    unittest.main()
