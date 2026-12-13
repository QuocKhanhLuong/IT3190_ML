"""Shared decision rule for evaluation and Streamlit inference."""

import numpy as np
import pandas as pd

LEVELS = ("Cao", "Trung bình", "Thấp")
LABELS = ("Dropout", "Enrolled", "Graduate")


def classify(probabilities, classes, low, high):
    if not 0 < low < high <= 1:
        raise ValueError("Cần hai ngưỡng thỏa mãn 0 < thấp < cao ≤ 1.")
    if len(classes) != 3 or set(classes) != set(LABELS):
        raise ValueError("Mô hình phải có đủ ba lớp Dropout, Enrolled và Graduate.")
    p = pd.DataFrame(probabilities, columns=classes)
    if not p.ge(0).all().all() or not p.le(1).all().all() or not np.allclose(p.sum(axis=1), 1):
        raise ValueError("Xác suất dự đoán không hợp lệ.")
    score = p["Dropout"]
    alert = score >= high
    result = p.add_prefix("prob_")
    result["prediction"] = p.idxmax(axis=1)
    result["risk_level"] = np.select([alert, score >= low], LEVELS[:2], default=LEVELS[2])
    result["alert"] = alert
    # Keep the original label available for comparing decisions.
    result["adjusted_prediction"] = np.where(
        alert, "Dropout", p[["Enrolled", "Graduate"]].idxmax(axis=1)
    )
    return result
