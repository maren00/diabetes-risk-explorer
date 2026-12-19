"""Run all experiments and write results/metrics.json (aggregates only).

Usage: python -m scripts.run_experiments
"""

import json
from pathlib import Path

from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate, train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.metrics import f1_score, precision_score, recall_score

from diabetes_explorer import data, explain, model

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "metrics.json"
SCORING = {"pr_auc": "average_precision", "precision": "precision", "recall": "recall",
           "brier": "neg_brier_score"}


def first_protocol(raw):
    """Protocol of the first version of the project, kept for comparison.

    The scaler sees all rows, duplicates stay, and models are compared on the test set.
    SMOTE is applied to the training part only.
    """
    df = data.clean(raw, drop_duplicates=False)
    X, y = df[data.FEATURES].astype(float), df[data.TARGET]
    numeric = ["age", "bmi", *data.LAB_FEATURES]
    X[numeric] = StandardScaler().fit_transform(X[numeric])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, y_train = SMOTE(random_state=42).fit_resample(X_train, y_train)
    models = model.candidates()
    models["LightGBM, tuned"] = model.lightgbm(max_depth=8, n_estimators=300, learning_rate=0.1)
    results = {}
    for name, classifier in models.items():
        classifier.fit(X_train, y_train)
        prediction = classifier.predict(X_test)
        results[name] = model.evaluate(y_test, prediction, classifier.predict_proba(X_test)[:, 1])
        for metric, function in [("precision", precision_score), ("recall", recall_score), ("f1", f1_score)]:
            results[name][f"macro_{metric}"] = function(y_test, prediction, average="macro")
    return results


def cross_validation(estimator, X, y):
    """Mean and standard deviation of each metric over five folds."""
    scores = cross_validate(estimator, X, y, cv=model.folds(), scoring=SCORING)
    result = {}
    for name in SCORING:
        values = abs(scores[f"test_{name}"])
        result[name], result[f"{name}_sd"] = values.mean(), values.std()
    return result


def main():
    raw = data.load_raw()
    df = data.clean(raw)
    X_train, X_test, y_train, y_test = data.split(df)
    results = {
        "data": {
            "raw_rows": len(raw), "raw_positives": int(raw[data.TARGET].sum()),
            "raw_duplicates": int(raw.duplicated().sum()),
            "clean_rows_with_duplicates": len(data.clean(raw, drop_duplicates=False)),
            "clean_rows": len(df), "clean_prevalence": df[data.TARGET].mean(),
            "train_rows": len(X_train), "test_rows": len(X_test), "test_positives": int(y_test.sum()),
            "distinct_hba1c": raw["HbA1c_level"].nunique(),
            "distinct_glucose": raw["blood_glucose_level"].nunique(),
            "zones": {
                name: {"rows": len(part), "share": len(part) / len(raw),
                       "positives": int(part[data.TARGET].sum()),
                       "prevalence": part[data.TARGET].mean()}
                for name, part in raw.groupby(data.zone(raw))
            },
        },
        "first_protocol_test": first_protocol(raw),
    }

    # Model selection uses the training part only.
    results["cv_models"] = {
        f"{name}{' + SMOTE' if smote else ''}":
            cross_validation(model.make_pipeline(classifier, smote), X_train, y_train)
        for name, classifier in model.candidates().items() for smote in (False, True)
    }
    grid = {"max_depth": [2, 8, 12], "n_estimators": [50, 100, 300]}
    search = GridSearchCV(model.lightgbm(learning_rate=0.1), grid, scoring="average_precision",
                          cv=model.folds()).fit(X_train, y_train)
    results["grid"] = {"best_params": search.best_params_, "best_pr_auc": search.best_score_,
                       "worst_pr_auc": min(search.cv_results_["mean_test_score"])}
    chosen = {**search.best_params_, "learning_rate": 0.1}
    if chosen != model.FINAL_PARAMS:
        print("Grid selects", chosen, "but FINAL_PARAMS is", model.FINAL_PARAMS)

    # Final evaluation on the test part.
    final = model.train_final(X_train, y_train)
    probability = final.predict_proba(X_test)[:, 1]
    test = {
        "Two-threshold rule": model.evaluate(y_test, model.threshold_rule(X_test)),
        "LightGBM": model.evaluate(y_test, probability >= 0.5, probability),
    }
    with_smote = model.make_pipeline(model.lightgbm(**model.FINAL_PARAMS), smote=True).fit(X_train, y_train)
    p_smote = with_smote.predict_proba(X_test)[:, 1]
    test["LightGBM + SMOTE"] = model.evaluate(y_test, p_smote >= 0.5, p_smote)
    test["LightGBM + SMOTE"]["mean_probability"] = p_smote.mean()
    test["LightGBM"]["mean_probability"] = probability.mean()
    for name, columns in [("Without HbA1c and glucose", data.BACKGROUND_FEATURES),
                          ("Only HbA1c and glucose", data.LAB_FEATURES)]:
        partial = model.train_final(X_train[columns], y_train)
        p = partial.predict_proba(X_test[columns])[:, 1]
        test[name] = model.evaluate(y_test, p >= 0.5, p)

    out_of_fold = cross_val_predict(model.lightgbm(**model.FINAL_PARAMS), X_train, y_train,
                                    cv=model.folds(), method="predict_proba")[:, 1]
    for target in (0.8, 0.9):
        threshold = model.threshold_for_recall(y_train, out_of_fold, target)
        test[f"LightGBM, threshold for recall {target}"] = {
            "threshold": threshold, **model.evaluate(y_test, probability >= threshold, probability)}
    results["test"] = test

    mixed = (data.zone(X_test) == "mixed").to_numpy()
    results["test_mixed_zone"] = {
        "rows": int(mixed.sum()), "prevalence": y_test[mixed].mean(),
        **model.evaluate(y_test[mixed], probability[mixed] >= 0.5, probability[mixed])}

    values, _ = explain.shap_values(final, X_test)
    results["shap_importance"] = explain.importance(values).to_dict()
    results["shap_importance_mixed_zone"] = explain.importance(values[mixed]).to_dict()

    OUTPUT.write_text(json.dumps(results, indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
