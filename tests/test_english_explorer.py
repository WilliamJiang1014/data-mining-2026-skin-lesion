"""Regression checks for the optional English Streamlit dashboard."""

from pathlib import Path
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
pytest.importorskip("plotly")
APP = Path(__file__).resolve().parents[1] / "demo" / "explorer.py"


def choose(app, label, value):
    next(box for box in app.selectbox if box.label == label).select(value)
    app.run()
    assert not app.exception


def test_explorer_views():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    assert not app.exception
    assert len(app.tabs) == 4
    assert app.metric[1].value == "+4.01 pp"
    choose(app, "Metric", "AUPRC")
    choose(app, "Reference label", "Negative")
    choose(app, "Sample ID", "ISIC_0334742")
    score = app.metric[-1].value
    assert "Flagged" in next(x.value for x in app.markdown if "0.09720" in x.value)
    choose(app, "Threshold rule", "Youden index")
    assert app.metric[-1].value == score
    assert "Below threshold" in next(
        x.value for x in app.markdown if "0.53679" in x.value
    )
    app.radio[0].set_value("Subgroup performance").run()
    choose(app, "Group by", "Fitzpatrick type")
    assert any("PAD-UFES-20" in h.value for h in app.subheader)
    app.radio[0].set_value("Graph ablation").run()
    choose(app, "Ablation metric", "AUPRC")


def test_threshold_shortcut_and_disagreement_filter():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    choose(app, "Reference label", "Positive")
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["sample"] == "ISIC_0334742"
    assert not app.checkbox[0].value
    assert app.metric[-1].value == "0.33417"
    app.checkbox[0].check().run()
    for rule in ("High sensitivity", "Youden index"):
        choose(app, "Threshold rule", rule)
        assert app.session_state["sample"] == "ISIC_0334742"
        assert (
            0
            < len(next(x for x in app.selectbox if x.label == "Sample ID").options)
            < 100
        )
        assert "decision flips" in app.info[0].value


def test_subgroups_and_full_model():
    app = AppTest.from_file(str(APP), default_timeout=20).run()
    app.radio[0].set_value("Subgroup performance").run()
    choose(app, "Group by", "Age")
    df = app.dataframe[-1].value
    assert list(df.index) == ["<40", "40–59", "60–79", "≥80", "Unknown"]
    assert df.loc["Unknown", "Positives"] == 1
    choose(app, "Group by", "Fitzpatrick type")
    assert app.dataframe[-1].value.index[0] == "Type 1"
    app.radio[0].set_value("Graph ablation").run()
    choose(app, "Ablation metric", "False negative rate")
    assert list(app.dataframe[-1].value.loc["Full LGKE-GNN (5 folds)"]) == [
        "0.7794 ± 0.0748",
        "0.0708 ± 0.0397",
        "0.0912 ± 0.0529",
    ]
