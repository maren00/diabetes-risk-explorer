from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"


@pytest.mark.parametrize("page", ["explore.py", "predict.py", "performance.py"])
def test_page_runs(page, raw, tmp_path, monkeypatch):
    path = tmp_path / "records.csv"
    raw.to_csv(path, index=False)
    monkeypatch.setenv("DIABETES_CSV", str(path))
    monkeypatch.syspath_prepend(str(APP))
    app = AppTest.from_file(str(APP / page), default_timeout=60).run()
    assert not app.exception
    assert app.title
