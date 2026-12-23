import json
from tests.conftest import needs_model
from app import main

@needs_model
def test_prediction_is_logged(client, a_customer, tmp_path, monkeypatch):
    # Use a temporary file so the test doesn't affect the real log.
    log_file = tmp_path / "prediction_log.jsonl"
    monkeypatch.setattr(main, "PREDICTION_LOG", log_file)

    response = client.post("/api/predict", json=a_customer)

    assert response.status_code == 200
    assert log_file.exists()

    # Read the prediction that was saved.
    record = json.loads(log_file.read_text(encoding="utf-8"))

    assert record["inputs"] == a_customer
    assert 0.0 <= record["probability"] <= 1.0
    assert record["threshold"] == response.json()["threshold"]
    assert record["predicted_churn"] == response.json()["churn"]
    assert "timestamp" in record

def test_health_answers(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "threshold" in body


@needs_model
def test_health_says_the_model_is_loaded(client):
    assert client.get("/api/health").json()["model_loaded"] is True


@needs_model
def test_predicting_for_a_real_customer(client, a_customer):
    response = client.post("/api/predict", json=a_customer)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["churn"], bool)
    assert 0.0 <= body["probability"] <= 1.0
    assert body["band"] in ("low", "medium", "high")


@needs_model
def test_a_month_to_month_customer_looks_riskier_than_a_two_year_one(client, a_customer):
    """A sanity check on the model, not just on the plumbing.

    Two year contracts churn far less than monthly ones. If the model
    does not agree, something is wired up wrong.
    """
    monthly = client.post("/api/predict", json=a_customer).json()["probability"]
    loyal = dict(a_customer, Contract="Two year", tenure=60, TotalCharges=1800.0)
    two_year = client.post("/api/predict", json=loyal).json()["probability"]
    assert two_year < monthly


def test_a_made_up_contract_type_is_refused(client, a_customer):
    bad = dict(a_customer, Contract="Forever")
    assert client.post("/api/predict", json=bad).status_code == 422


def test_a_missing_field_is_refused(client, a_customer):
    bad = {k: v for k, v in a_customer.items() if k != "tenure"}
    assert client.post("/api/predict", json=bad).status_code == 422


def test_a_negative_tenure_is_refused(client, a_customer):
    assert client.post("/api/predict", json=dict(a_customer, tenure=-5)).status_code == 422


def test_text_where_a_number_belongs_is_refused(client, a_customer):
    bad = dict(a_customer, MonthlyCharges="quite a lot")
    assert client.post("/api/predict", json=bad).status_code == 422
