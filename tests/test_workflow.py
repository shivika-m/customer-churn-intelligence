"""Run with python -m unittest discover -s tests -v."""
import json
import os
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from requests.exceptions import Timeout
from scipy.special import expit
from streamlit.testing.v1 import AppTest

from src.data import ROOT, clean_inputs
from src.explain import explain
from src.predict import score_customers
from src.retention import ai_ideas
from src.train import measure, split_data


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = joblib.load(ROOT / "models/churn.joblib")
        cls.model = cls.bundle["model"]
        cls.batch = pd.read_csv(ROOT / "data/example_batch.csv")

    def test_batch_and_single_agree(self):
        results = score_customers(self.model, self.batch, self.bundle["threshold"])
        for index, row in results.iterrows():
            single = score_customers(self.model, self.batch.loc[[index]], self.bundle["threshold"])
            self.assertEqual(row.to_dict(), single.iloc[0].to_dict())
        self.assertEqual(self.batch.customerID.tolist(), results.customerID.tolist())

    def test_input_checks(self):
        for rows in [self.batch.drop(columns="Contract"), self.batch.iloc[:0],
                     self.batch.assign(Contract="typo"), self.batch.assign(tenure=-1),
                     self.batch.assign(MonthlyCharges="abc"),
                     self.batch.assign(PhoneService="No", MultipleLines="Yes")]:
            with self.assertRaises(ValueError):
                clean_inputs(rows)
        new = self.batch.assign(tenure=0, TotalCharges=" ")
        self.assertTrue(clean_inputs(new).TotalCharges.eq(0).all())
        older = new.assign(tenure=10)
        self.assertTrue(clean_inputs(older).TotalCharges.isna().all())
        self.assertTrue(score_customers(self.model, older, 0.5).churn_probability.between(0, 1).all())

    def test_saved_results_and_explanations(self):
        _, test, _, labels = split_data()
        report = json.loads((ROOT / "reports/results.json").read_text())
        scores = self.model.predict_proba(test)[:, 1]
        self.assertEqual(measure(labels, scores, self.bundle["threshold"]), report["metrics"])
        effects, base, unit = explain(self.model, self.bundle["background"], test.iloc[:8])
        total = base + effects.sum(axis=1)
        rebuilt = expit(total) if unit == "log-odds" else total
        np.testing.assert_allclose(rebuilt, scores[:8], atol=1e-5)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    @patch("src.retention.requests.post")
    def test_ai_request_and_failures(self, post):
        effects = pd.Series({"gender": 3, "Contract": 1.1, "tenure": -0.4})
        post.return_value.json.return_value = {"choices": [{"message": {"content": "Offer a plan review."}}]}
        def call():
            return ai_ideas(self.batch.iloc[0], 0.73, "Higher", effects, "log-odds")
        self.assertEqual(call(), "Offer a plan review.")
        facts = json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertEqual([item["field"] for item in facts["service_or_billing_drivers"]], ["Contract"])
        self.assertNotIn("customerID", str(facts))
        post.return_value.json.return_value = {"choices": []}
        with self.assertRaises(ValueError):
            call()
        post.side_effect = Timeout()
        with self.assertRaises(Timeout):
            call()

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    @patch("src.retention.requests.post", side_effect=Timeout())
    def test_app_pages_and_offline_fallback(self, post):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.button[0].click().run()
        self.assertEqual(len(app.metric), 2)
        app.button[1].click().run()
        self.assertTrue(app.warning)
        app.number_input[0].set_value(20).run()
        self.assertFalse(app.metric)
        app.sidebar.radio[0].set_value("Batch scoring").run()
        app.checkbox[0].check().run()
        self.assertEqual(len(app.dataframe[0].value), len(self.batch))
        app.file_uploader[0].upload("broken.csv", b"tenure\n2\n", "text/csv").run()
        self.assertIn("Missing columns", app.error[0].value)
        app.file_uploader[0].clear().run()
        app.file_uploader[0].upload("customers.csv", self.batch.to_csv(index=False).encode(),
                                    "text/csv").run()
        self.assertEqual(app.dataframe[0].value.customerID.tolist(), self.batch.customerID.tolist())
        app.sidebar.radio[0].set_value("Model dashboard").run()
        self.assertEqual(len(app.metric), 3)
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
