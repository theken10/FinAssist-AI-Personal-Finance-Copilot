import numpy as np
import pytest

from app.ml.categorizer import Categorizer


class FakePipeline:
    classes_ = ["Dining", "Groceries"]

    def __init__(self):
        self.calls = []

    def predict_proba(self, descriptions):
        self.calls.append(descriptions)
        return np.array([[0.2, 0.8]])


@pytest.mark.parametrize("description", ["", "   ", "\t\n"])
def test_predict_rejects_blank_descriptions_before_model_call(description):
    pipeline = FakePipeline()
    categorizer = Categorizer(pipeline=pipeline)

    with pytest.raises(ValueError, match="must not be empty"):
        categorizer.predict(description)

    assert pipeline.calls == []


@pytest.mark.parametrize("description", [None, 123, b"AMAZON"])
def test_predict_rejects_non_string_descriptions_before_model_call(description):
    pipeline = FakePipeline()
    categorizer = Categorizer(pipeline=pipeline)

    with pytest.raises(TypeError, match="must be a string"):
        categorizer.predict(description)

    assert pipeline.calls == []


def test_predict_preserves_category_and_probability_for_valid_description():
    pipeline = FakePipeline()
    categorizer = Categorizer(pipeline=pipeline)

    assert categorizer.predict("AMAZON MARKETPLACE") == ("Groceries", 0.8)
    assert pipeline.calls == [["AMAZON MARKETPLACE"]]
