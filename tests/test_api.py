import unittest

from deployment.app import app


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()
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

    def test_health_and_prediction_work_without_duration(self):
        self.assertEqual(self.client.get("/health").status_code, 200)

        response = self.client.post("/predict", json=self.customer)

        self.assertEqual(response.status_code, 200)
        self.assertIn(response.get_json()["prediction"], ["SUBSCRIBE", "NOT SUBSCRIBE"])

    def test_batch_and_invalid_requests(self):
        batch = self.client.post(
            "/predict_batch",
            json={"customers": [dict(self.customer, customer_id=7), self.customer]},
        )

        self.assertEqual(batch.status_code, 200)
        self.assertEqual(batch.get_json()["total"], 2)
        self.assertEqual(batch.get_json()["results"][0]["customer_id"], 7)
        self.assertEqual(self.client.post("/predict", json={}).status_code, 400)
        self.assertEqual(
            self.client.post(
                "/predict",
                json=dict(self.customer, age="not-a-number"),
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post("/predict_batch", json={"customers": []}).status_code,
            400,
        )


if __name__ == "__main__":
    unittest.main()
