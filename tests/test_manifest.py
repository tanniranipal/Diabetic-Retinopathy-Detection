from dr_project.make_manifest import audit, build_manifest, parse_name


def test_parse_name():
    assert parse_name("4237_right") == ("4237", "right")


def test_manifest_and_leak_detection(synth_root):
    df, err = build_manifest(synth_root)
    assert not err and len(df) == 60 * 2 + 30 * 2 + 20
    rep = audit(df, err)
    assert rep["val_is_subset_of_test"] is True
    assert rep["exact_image_overlap"]["val&test"] == 20
    assert rep["exact_image_overlap"]["train&test"] == 0
    assert set(rep["label_values"]) <= {0, 1}
    assert rep["patients_sex_inconsistent"] == 0
    assert all(k in ("pdr|1", "no.dr.diagnosis|0") for k in rep["label_vs_subtype"])
    assert rep["val_test_duplicate_metadata_agreement"]["dr_class"] == 1.0
