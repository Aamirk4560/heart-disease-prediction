from streamlit.testing.v1 import AppTest

from model import CATEGORICAL, NUMERIC, evaluate, load_data


def test_unmeasured_values_are_missing():
    features, target = load_data()
    assert list(features) == NUMERIC + CATEGORICAL
    assert not (features[["RestingBP", "Cholesterol"]] == 0).any().any()
    assert set(target) == {0, 1}


def test_model_quality():
    assert evaluate()["roc_auc"] > 0.9


def predict(**choices) -> int:
    app = AppTest.from_file("app.py", default_timeout=60).run()
    for widget in [*app.selectbox, *app.radio, *app.number_input]:
        if widget.label in choices:
            widget.set_value(choices[widget.label])
    app.button[0].click().run()
    assert not app.exception
    return int(app.metric[0].value.rstrip("%"))


def test_app_separates_low_and_high_risk():
    low = predict(**{"Age": 35, "Chest pain type": "Atypical angina", "Maximum heart rate": 180})
    high = predict(
        **{
            "Age": 65,
            "Sex": "Male",
            "Chest pain type": "No symptoms",
            "Exercise-induced angina": "Yes",
            "ST depression (oldpeak)": 2.5,
            "ST slope": "Flat",
            "Maximum heart rate": 110,
        }
    )
    assert low < 30 and high > 80
