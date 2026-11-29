import pandas as pd

from dr_project.crosscheck_odir import crosscheck, keyword_dr


def test_keyword_dr():
    assert keyword_dr("moderate non proliferative retinopathy") == 1
    assert keyword_dr("mild nonproliferative retinopathy，laser spot") == 1
    assert keyword_dr("proliferative diabetic retinopathy") == 1
    assert keyword_dr("hypertensive retinopathy") == 0
    assert keyword_dr("normal fundus") == 0


def test_crosscheck_counts():
    man = pd.DataFrame({"orig_split": ["train"] * 4, "pid": ["1", "1", "2", "2"],
                        "eye": ["left", "right", "left", "right"], "dr_class": [1, 0, 0, 0], "male": [1, 1, 0, 0]})
    ref = pd.DataFrame({"ID": [1, 2], "Patient Sex": ["Male", "Female"], "D": [1, 0],
                        "Left-Diagnostic Keywords": ["moderate non proliferative retinopathy", "normal fundus"],
                        "Right-Diagnostic Keywords": ["normal fundus", "cataract"]})
    r = crosscheck(man, ref)
    assert r["matched_eyes"] == 4 and r["eye_label_agreement_with_eye_keywords"] == 1.0
    assert r["eye_label_agreement_with_patient_D_tag"] == 0.75 and r["sex_agreement"] == 1.0
    assert r["eyes_D1_but_no_dr_keyword"] == 1
