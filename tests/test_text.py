"""Tests for text cleaning and evaluation. No dataset or spaCy model needed."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

import train_sentiment_models as tsm


def test_normalize_keeps_letters_and_apostrophes():
    out = tsm.normalize(pd.Series(["It's GREAT!! 10/10,\n would watch   again."]))
    assert out[0] == "it's great would watch again"


def test_normalize_handles_text_with_no_letters():
    assert tsm.normalize(pd.Series(["10/10 !!!"]))[0] == ""


def test_constant_model_scores_like_a_coin(tmp_path, monkeypatch):
    monkeypatch.setattr(tsm, "FIG_DIR", str(tmp_path))
    x, y = np.zeros((10, 1)), np.array([0] * 6 + [1] * 4)
    model = DummyClassifier(strategy="most_frequent").fit(x, y)
    scores = tsm.evaluate_model("constant", model, x, y, x, y)
    assert scores["test"]["f1"] == 0
    assert scores["test"]["roc_auc"] == 0.5
    assert (tmp_path / "eval_constant.png").exists()
