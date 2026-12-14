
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
    assert encode_labels(file.read_text().splitlines()) == [1, 0]


def test_encode_labels_normalizes_text():
    assert encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


# 2. Split and scale

def test_split_sizes():
    X = [[i] for i in range(40)]
    y = [0] * 28 + [1] * 12

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert len(y_train) == 30
    assert len(y_test) == 10
    assert sum(y_test) == 3


def test_scaler_uses_training_data():
    X = [[i] for i in range(40)]
    y = [0] * 28 + [1] * 12

    _, _, _, _, scaler = split_and_scale(X, y)

    expected_train, _, _, _ = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    expected_mean = sum(row[0] for row in expected_train) / len(expected_train)

    assert scaler.mean_[0] == pytest.approx(expected_mean)


# 3. Threshold

def test_threshold_equal():
    assert apply_threshold([0.5]) == [1]


def test_threshold_values():
    assert apply_threshold([0.2, 0.8]) == [0, 1]


# 4. Confusion counts
def confusion_counts(y_true, y_pred):
    tn = 0
    fp = 0
    fn = 0
    tp = 0

    for actual, predicted in zip(y_true, y_pred):

        if actual == 0 and predicted == 0:
            tn += 1

        elif actual == 0 and predicted == 1:
            fp += 1

        elif actual == 1 and predicted == 0:
            fn += 1

        elif actual == 1 and predicted == 1:
            tp += 1

    return tn, fp, fn, tp

def test_confusion_counts():
    assert confusion_counts(
        [0, 0, 0, 1, 1],
        [1, 0, 0, 0, 0]
    ) == (2, 1, 2, 0)
    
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
