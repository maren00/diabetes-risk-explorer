import numpy as np

from diabetes_explorer import data, explain, model


def test_clean_removes_unknowns_and_duplicates(raw):
    df = data.clean(raw)
    assert not df.duplicated().any()
    assert "Other" not in set(df["gender"]) and "No Info" not in set(df["smoking_history"])


def test_zones_agree_with_rule(raw):
    assert ((data.zone(raw) == "always positive") == model.threshold_rule(raw).astype(bool)).all()


def test_smote_only_changes_training(raw):
    X_train, X_test, y_train, _ = data.split(data.clean(raw))
    pipeline = model.make_pipeline(model.lightgbm(n_estimators=5), smote=True).fit(X_train, y_train)
    assert len(pipeline.predict(X_test)) == len(X_test)


def test_shap_values_add_up_to_log_odds(raw):
    X_train, X_test, y_train, _ = data.split(data.clean(raw))
    classifier = model.train_final(X_train, y_train)
    values, base = explain.shap_values(classifier, X_test)
    margin = classifier.predict(X_test, raw_score=True)
    np.testing.assert_allclose(values.sum(axis=1) + base, margin, atol=1e-4)


def test_threshold_for_recall():
    y, p = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert model.threshold_for_recall(y, p, 1.0) == 0.35
    assert model.threshold_for_recall(y, p, 0.5) == 0.8
