"""Run-aware modelling and evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from .features import engineer_features, feature_columns


def split_by_run(frame: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    run_labels = frame.groupby("run_id")["fault_type"].agg(lambda s: s.mode().iloc[0])
    train_ids, test_ids = train_test_split(
        run_labels.index.to_numpy(), test_size=test_size, random_state=seed,
        stratify=run_labels.to_numpy()
    )
    return frame[frame.run_id.isin(train_ids)].copy(), frame[frame.run_id.isin(test_ids)].copy()


def fit_experiment(frame: pd.DataFrame, seed: int = 42) -> dict:
    featured = engineer_features(frame)
    train, test = split_by_run(featured, seed=seed)
    cols = feature_columns(train)
    model = RandomForestClassifier(
        n_estimators=350, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1
    )
    model.fit(train[cols], train["fault_type"])
    pred = model.predict(test[cols])
    labels = sorted(frame["fault_type"].unique())
    report = classification_report(test["fault_type"], pred, labels=labels, output_dict=True, zero_division=0)
    healthy = train.loc[train.fault_type.eq("normal"), cols]
    anomaly = IsolationForest(n_estimators=250, contamination="auto", random_state=seed, n_jobs=-1)
    if healthy.empty:
        raise ValueError("Training partition has no healthy runs for anomaly baseline")
    anomaly.fit(healthy)
    anomaly_pred = anomaly.predict(test[cols]) == -1
    true_anomaly = test["fault_type"].ne("normal").to_numpy()
    anomaly_precision = float((anomaly_pred & true_anomaly).sum() / max(anomaly_pred.sum(), 1))
    anomaly_recall = float((anomaly_pred & true_anomaly).sum() / max(true_anomaly.sum(), 1))
    return {
        "model": model, "anomaly_model": anomaly, "feature_names": cols,
        "macro_f1": float(f1_score(test["fault_type"], pred, average="macro")),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(test["fault_type"], pred, labels=labels).tolist(),
        "labels": labels, "anomaly_precision": anomaly_precision,
        "anomaly_recall": anomaly_recall,
        "predictions": pd.DataFrame({
            "run_id": test.run_id.to_numpy(), "timestamp_s": test.timestamp_s.to_numpy(),
            "actual": test.fault_type.to_numpy(), "predicted": pred,
            "anomaly_flag": anomaly_pred
        }),
        "test_run_count": int(test.run_id.nunique()), "train_run_count": int(train.run_id.nunique())
    }
