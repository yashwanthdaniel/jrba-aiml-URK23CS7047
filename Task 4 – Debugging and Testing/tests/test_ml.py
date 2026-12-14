
import pytest
from sklearn.model_selection import train_test_split

from ml_utils import (
    encode_labels,
    split_and_scale,
    apply_threshold,
    confusion_counts,
    precision_recall,
    f1
)


# 1. Label encoding
def test_encode_yes_no():
    assert encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


def test_encode_lowercase():
    assert encode_labels(["yes", "no"]) == [1, 0]


def test_invalid_label():
    with pytest.raises(KeyError):
        encode_labels(["maybe"])


def test_encode_temp_file(tmp_path):
    file = tmp_path / "labels.txt"
    file.write_text("Yes\nno\n")
    values = file.read_text().splitlines()
    assert encode_labels(values) == [1, 0]


# 2. Split and scale
def test_split_sizes():
    X = [[i] for i in range(20)]
    y = [0, 1] * 10

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    assert len(X_train) == 15
    assert len(X_test) == 5
    assert len(y_train) == 15
    assert len(y_test) == 5


def test_scaler_uses_training_data():
    X = [[i] for i in range(20)]
    y = [0, 1] * 10

    X_train, _, y_train, _, scaler = split_and_scale(X, y)

    expected_train, _, _, _ = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    expected_mean = sum(row[0] for row in expected_train) / len(expected_train)

    assert scaler.mean_[0] == pytest.approx(expected_mean)


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LABELS = {"yes": 1, "no": 0}


# Bug 1: Normalize labels
def encode_labels(values):
    return [LABELS[v.strip().lower()] for v in values]


# Bug 2: Split first, then scale training data
def split_and_scale(X, y, test_size=0.25, seed=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


# Bug 3: Include probabilities equal to threshold
def apply_threshold(probabilities, threshold=0.5):
    return [1 if p >= threshold else 0 for p in probabilities]


# Bug 4: Correct confusion matrix counts
def confusion_counts(y_true, y_pred):
    tn = fp = fn = tp = 0

    for actual, predicted in zip(y_true, y_pred):
        if actual == 1 and predicted == 1:
            tp += 1
        elif actual == 0 and predicted == 0:
            tn += 1
        elif actual == 0 and predicted == 1:
            fp += 1
        elif actual == 1 and predicted == 0:
            fn += 1

    return tn, fp, fn, tp


# Bug 5: Handle division by zero
def precision_recall(y_true, y_pred):
    tn, fp, fn, tp = confusion_counts(y_true, y_pred)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    return round(precision, 3), round(recall, 3)


# Bug 6: Calculate harmonic mean
def f1(precision, recall):
    if precision + recall == 0:
        return 0.0

    return round(
        (2 * precision * recall) / (precision + recall),
        3
    )

# 3. Threshold
def test_threshold_equal():
    assert apply_threshold([0.5]) == [1]


def test_threshold_values():
    assert apply_threshold([0.2, 0.8]) == [0, 1]


# 4. Confusion counts
def test_confusion_counts():
    assert confusion_counts(
        [0, 0, 1, 1],
        [0, 1, 0, 1]
    ) == (1, 1, 1, 1)


def test_confusion_all_correct():
    assert confusion_counts(
        [0, 1],
        [0, 1]
    ) == (1, 0, 0, 1)


# 5. Precision and recall
def test_precision_recall():
    assert precision_recall(
        [0, 0, 1, 1],
        [0, 1, 0, 1]
    ) == (0.5, 0.5)


def test_zero_precision_recall():
    assert precision_recall(
        [0, 0],
        [0, 0]
    ) == (0.0, 0.0)


def test_precision_recall_values():
    assert precision_recall(
        [1, 1, 0],
        [1, 1, 1]
    ) == (0.667, 1.0)


# 6. F1 score
def test_f1_score():
    assert f1(0.75, 0.5) == 0.6


def test_f1_zero():
    assert f1(0.0, 0.0) == 0.0
