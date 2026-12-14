import pandas as pd
from sklearn.dummy import DummyClassifier

import prep
import train
import tickets


def test_prep_load_raw(tmp_path):
    file = tmp_path / "customers.csv"
    file.write_text(
        "customer_id,plan\nC1,basic\n",
        encoding="utf-8"
    )
    df = prep.load_raw(file)
    assert len(df) == 1
    assert df.iloc[0]["customer_id"] == "C1"


def test_prep_clean_customers():
    df = pd.DataFrame({
        "customer_id": ["C1", "C2"],
        "plan": [" basic ", "premium"],
        "area_type": ["urban", " RURAL "],
        "monthly_fee": ["Rs 1,000", "Rs 2,000"],
        "churned": ["Yes", "No"],
        "tenure_months": ["12", "24"],
        "avg_speed_mbps": ["20", ""],
        "outages_last_3m": ["2", "1"],
        "support_calls_last_3m": ["3", "0"],
        "late_payments_last_6m": ["1", "0"],
        "payment_mode": ["UPI", "Card"]
    })
    result = prep.clean_customers(df)
    assert result["monthly_fee"].tolist() == [1000, 2000]
    assert result["churned"].tolist() == [1, 0]
    assert result["plan"].tolist() == ["Basic", "Premium"]


def test_prep_churn_rate_by():
    df = pd.DataFrame({
        "area_type": ["Urban", "Urban", "Rural"],
        "churned": [1, 0, 1]
    })
    result = prep.churn_rate_by(df, "area_type")
    assert result["Urban"] == 50.0
    assert result["Rural"] == 100.0


def test_train_split_data():
    df = pd.DataFrame({
        "tenure_months": range(40),
        "monthly_fee": [1000] * 40,
        "avg_speed_mbps": [20] * 40,
        "outages_last_3m": [1] * 40,
        "support_calls_last_3m": [2] * 40,
        "late_payments_last_6m": [0] * 40,
        "plan": ["Basic"] * 40,
        "payment_mode": ["UPI"] * 40,
        "churned": [0] * 20 + [1] * 20
    })
    X_train, X_test, y_train, y_test = train.split_data(df)
    assert len(X_train) == 30
    assert len(X_test) == 10


def test_train_build_pipeline_and_evaluate():
    X = pd.DataFrame({
        "tenure_months": [1, 2, 3, 4, 5, 6, 7, 8],
        "monthly_fee": [100, 200, 100, 200, 100, 200, 100, 200],
        "avg_speed_mbps": [10, 20, 10, 20, 10, 20, 10, 20],
        "outages_last_3m": [0, 1, 0, 1, 0, 1, 0, 1],
        "support_calls_last_3m": [0, 1, 0, 1, 0, 1, 0, 1],
        "late_payments_last_6m": [0, 1, 0, 1, 0, 1, 0, 1],
        "plan": ["Basic", "Premium"] * 4,
        "payment_mode": ["UPI", "Card"] * 4
    })
    y = [0, 1] * 4
    model = train.build_pipeline(DummyClassifier(strategy="most_frequent"))
    model.fit(X, y)
    result = train.evaluate(model, X, y)
    assert set(result) == {"accuracy", "precision", "recall", "f1", "confusion"}
    assert 0 <= result["accuracy"] <= 1


def test_train_group_report():
    result = train.group_report(
        [0, 1, 1, 0],
        [0, 1, 0, 1],
        ["Urban", "Urban", "Rural", "Rural"]
    )
    assert "Urban" in result.index
    assert "Rural" in result.index
    assert "recall" in result.columns


def test_tickets_clean_text():
    assert tickets.clean_text("  HELLO!!! World  ") == "hello world"


def test_tickets_build_and_predict():
    rows = []
    examples = {
        "billing": ["bill payment issue", "wrong bill amount", "payment charged twice", "billing problem"],
        "installation": ["install new internet", "new connection setup", "need router installation", "connection installation"],
        "no_connection": ["internet not working", "no network connection", "wifi disconnected", "internet is down"],
        "slow_speed": ["internet is very slow", "low download speed", "slow wifi speed", "speed is poor"]
    }
    for category, texts in examples.items():
        for text in texts:
            rows.append({"text": text, "category": category})

    df = pd.DataFrame(rows)
    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)
    category, confidence = tickets.predict_ticket(
        model, "internet not working"
    )
    assert category in tickets.CATEGORIES
    assert 0 <= confidence <= 1
    assert "accuracy" in metrics
    assert "macro_f1" in metrics
    assert len(tickets.top_words(model, "billing")) > 0
