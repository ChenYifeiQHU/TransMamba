
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


def evaluate_predictions(y_true, y_score, threshold=0.5):
    """
    Evaluate binary classification performance.

    Parameters
    ----------
    y_true : array-like
        Ground-truth binary labels.
    y_score : array-like
        Predicted probabilities for the positive class.
    threshold : float
        Classification threshold.

    Returns
    -------
    dict
        Classification evaluation metrics.
    """

    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)

    y_pred = (y_score >= threshold).astype(int)

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "MCC": matthews_corrcoef(y_true, y_pred),
        "ROC-AUC": roc_auc_score(y_true, y_score),
        "AP": average_precision_score(y_true, y_score),
        "Confusion Matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }

    return results
