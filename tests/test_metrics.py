import math

import numpy as np
import pandas as pd

from dr_project.metrics import evaluate_predictions, patient_bootstrap, safe_auc, sens_spec, youden_threshold


def test_auc_uses_probabilities_not_hard_labels():
    y = [0, 0, 0, 1, 1, 1]; p = [0.1, 0.2, 0.6, 0.3, 0.7, 0.9]
    assert math.isclose(safe_auc(y, p), 8 / 9)
    hard = [int(v >= 0.5) for v in p]
    assert math.isclose(safe_auc(y, hard), 6 / 9)  # ties from hard labels lose ranking information


def test_single_class_auc_is_nan():
    assert math.isnan(safe_auc([1, 1, 1], [0.2, 0.5, 0.9]))


def test_sens_spec_known_confusion():
    y = [1, 1, 1, 0, 0, 0, 0]; p = [0.9, 0.6, 0.2, 0.7, 0.1, 0.3, 0.2]
    m = sens_spec(y, p, 0.5)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (2, 1, 3, 1)
    assert math.isclose(m["sensitivity"], 2 / 3) and math.isclose(m["specificity"], 3 / 4)


def test_youden_perfect_separation():
    t = youden_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    m = sens_spec([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], t)
    assert m["sensitivity"] == 1 and m["specificity"] == 1


def _df():
    rng = np.random.default_rng(1)
    rows = []
    for pid in range(40):
        for eye in ("left", "right"):
            y = int(rng.random() < 0.4)
            rows.append(dict(pid=str(pid), eye=eye, male=pid % 2, y=y,
                             prob=float(np.clip(0.3 * y + rng.random() * 0.7, 0, 1))))
    return pd.DataFrame(rows)


def test_subgroups_and_gap():
    m = evaluate_predictions(_df(), 0.5)
    assert m["female_n"] + m["male_n"] == m["n"] == 80
    assert math.isclose(m["auc_gap_abs"], abs(m["female_auc"] - m["male_auc"]))


def test_single_class_subgroup_nan():
    df = _df()
    df.loc[df.male == 1, "y"] = 1
    m = evaluate_predictions(df, 0.5)
    assert math.isnan(m["male_auc"]) and math.isnan(m["auc_gap_abs"]) and not math.isnan(m["female_auc"])


def test_patient_bootstrap_deterministic_and_bounds():
    df = _df()
    a = patient_bootstrap(df, 0.5, n_rep=50, seed=7)
    b = patient_bootstrap(df, 0.5, n_rep=50, seed=7)
    assert a == b and a["unit"] == "patient" and a["n_patients"] == 40
    point = evaluate_predictions(df, 0.5)["auc"]
    assert a["auc"]["lo"] <= point <= a["auc"]["hi"]
