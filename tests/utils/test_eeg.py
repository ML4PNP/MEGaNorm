"""Metadata behavior contracts for resting-state EEG and ERP policies."""

from meganorm.utils.eeg import make_standard_1020_montage
import mne
import numpy as np
import pytest

from meganorm.src.preprocess import prepare_eeg_data

pytestmark = pytest.mark.unit


def raw_eeg():
    raw = mne.io.RawArray(
        np.arange(60, dtype=float).reshape(3, 20) * 1e-6,
        mne.create_info(["Cz", "Pz", "EOG"], 100, ["eeg", "eeg", "misc"]),
        first_samp=123,
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([0.01], [0.02], ["test"]))
    return raw


def sidecars(tmp_path, text=None):
    path = tmp_path / "sub-01_task-rest_eeg.vhdr"
    if text is not None:
        (tmp_path / "sub-01_task-rest_channels.tsv").write_text(text)
    return str(path)


def custom_montage(tmp_path):
    path = tmp_path / "custom.tsv"
    path.write_text("name\tx\ty\tz\nCz\t0\t0\t0.1\nPz\t0\t-0.05\t0.08\n")
    return path


def test_rest_types_ignore_bad_status_and_preserve_signal(tmp_path):
    path = sidecars(
        tmp_path, "name\ttype\tstatus\nCz\tEEG\tbad\nPz\tEEG\tgood\nEOG\tEOG\tgood\n"
    )
    raw = raw_eeg()
    original = raw.copy()
    raw.info["bads"] = ["Pz"]
    with pytest.warns(RuntimeWarning, match="unit for channel.*EOG.*NA to V"):
        assert prepare_eeg_data(raw, path, custom_montage(tmp_path)) is raw
    assert raw.get_channel_types() == ["eeg", "eeg", "eog"]
    assert raw.info["bads"] == ["Pz"]
    np.testing.assert_array_equal(raw.get_data(), original.get_data())
    assert raw.first_samp == original.first_samp
    assert raw.annotations == original.annotations


def test_rest_duplicate_names_use_last_type(tmp_path):
    path = sidecars(tmp_path, "name\ttype\nEOG\tMISC\nEOG\tEOG\n")
    with pytest.warns(RuntimeWarning, match="unit for channel.*EOG.*NA to V"):
        raw = prepare_eeg_data(raw_eeg(), path, custom_montage(tmp_path))
    assert raw.get_channel_types()[-1] == "eog"


def test_rest_non_utf8_still_raises(tmp_path):
    path = sidecars(tmp_path)
    (tmp_path / "sub-01_task-rest_channels.tsv").write_bytes(
        b"name\ttype\tunits\nCz\tEEG\t\xb5V\n"
    )
    with pytest.raises(UnicodeDecodeError):
        prepare_eeg_data(raw_eeg(), path)


@pytest.mark.parametrize(
    "table", ["wrong\ttype\nCz\tEEG\n", "name\ttype\nabsent\tEEG\n"]
)
def test_rest_bad_channel_table_errors_propagate(tmp_path, table):
    with pytest.raises((KeyError, ValueError)):
        prepare_eeg_data(raw_eeg(), sidecars(tmp_path, table))


def test_rest_requires_montage_while_erp_accepts_csv(tmp_path):
    from meganorm.utils.erp import erp_metadata_paths, prepare_erp_montage

    path = sidecars(tmp_path)
    with pytest.raises(FileNotFoundError, match="CapTrak"):
        prepare_eeg_data(raw_eeg(), path)
    csv = tmp_path / "sub-01_task-rest_montage.csv"
    csv.write_text("Channel,X,Y,Z\nCz,0,0,0.1\nPz,0,-0.05,0.08\n")
    with pytest.raises(FileNotFoundError, match="CapTrak"):
        prepare_eeg_data(raw_eeg(), path)
    raw = raw_eeg()
    qc = prepare_erp_montage(raw, erp_metadata_paths(path))
    assert qc["source"] == "sidecar"
    np.testing.assert_allclose(raw.info["chs"][1]["loc"][:3], [0, -0.05, 0.08])


@pytest.mark.parametrize("units,scale", [("m", 1), ("cm", 100), ("mm", 1000)])
def test_rest_captrak_units_and_custom_priority(tmp_path, units, scale):
    import json

    path = sidecars(tmp_path)
    prefix = "sub-01_space-CapTrak"
    (tmp_path / f"{prefix}_electrodes.tsv").write_text(
        f"name\tx\ty\tz\nCz\t0\t0\t{0.09 * scale}\nPz\t0\t0\t{0.07 * scale}\n"
    )
    (tmp_path / f"{prefix}_coordsystem.json").write_text(
        json.dumps({"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": units})
    )
    auto = prepare_eeg_data(raw_eeg(), path)
    np.testing.assert_allclose(auto.info["chs"][0]["loc"][:3], [0, 0, 0.09])
    custom = prepare_eeg_data(raw_eeg(), path, custom_montage(tmp_path))
    np.testing.assert_allclose(custom.info["chs"][0]["loc"][:3], [0, 0, 0.1])


@pytest.mark.parametrize(
    "content,error",
    [
        ("wrong\n1\n", KeyError),
        ("name\tx\ty\tz\nCz\t0\t0\t0.1\n", ValueError),
    ],
)
def test_rest_invalid_or_incomplete_tsv_raises(tmp_path, content, error):
    path = custom_montage(tmp_path)
    path.write_text(content)
    with pytest.raises(error):
        prepare_eeg_data(raw_eeg(), sidecars(tmp_path), path)


def test_rest_embedded_montage_is_preserved(tmp_path):
    raw = raw_eeg()
    raw.set_montage(make_standard_1020_montage())
    before = raw.get_montage().get_positions()["ch_pos"]
    prepare_eeg_data(raw, sidecars(tmp_path), tmp_path / "missing.tsv")
    after = raw.get_montage().get_positions()["ch_pos"]
    for name in before:
        np.testing.assert_array_equal(after[name], before[name])


def test_rest_uses_first_glob_match_not_recording_specific_priority(
    tmp_path, monkeypatch
):
    import meganorm.src.preprocess as prep

    first = tmp_path / "first.tsv"
    second = tmp_path / "second.tsv"
    first.write_text("name\ttype\nEOG\tEOG\n")
    second.write_text("name\ttype\nEOG\tMISC\n")
    monkeypatch.setattr(
        prep.glob, "glob", lambda *args, **kw: [str(first), str(second)]
    )
    with pytest.warns(RuntimeWarning, match="unit for channel.*EOG.*NA to V"):
        raw = prepare_eeg_data(raw_eeg(), sidecars(tmp_path), custom_montage(tmp_path))
    assert raw.get_channel_types()[-1] == "eog"
    np.testing.assert_allclose(raw.info["chs"][1]["loc"][:3], [0, -0.05, 0.08])


def test_shared_channel_policy_preserves_input_and_merges_bad_status(tmp_path):
    from meganorm.utils.eeg import read_channel_table, apply_channel_table

    path = tmp_path / "channels.tsv"
    original = (
        b"name\ttype\tunits\tstatus\nCz\tEEG\t\xb5V\tbad\nEOG\tEOG\t\xb5V\tgood\n"
    )
    path.write_bytes(original)
    with pytest.warns(UserWarning, match="Windows-1252"):
        table = read_channel_table(path, legacy=False)
    raw = raw_eeg()
    raw.info["bads"] = ["Pz"]
    with pytest.warns(RuntimeWarning, match="unit for channel.*EOG.*NA to V"):
        apply_channel_table(raw, table, strict=True, apply_status=True)
    assert raw.info["bads"] == ["Pz", "Cz"]
    assert raw.get_channel_types()[-1] == "eog"
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "text",
    [
        "name\ttype\nCz\tEEG\nCz\tEEG\n",
        "name\ttype\nunknown\tEEG\n",
        "wrong\ttype\nCz\tEEG\n",
    ],
)
def test_shared_strict_channel_validation(tmp_path, text):
    from meganorm.utils.eeg import read_channel_table, apply_channel_table

    path = tmp_path / "channels.tsv"
    path.write_text(text, encoding="utf-8-sig")
    with pytest.raises(ValueError, match="Channel sidecar"):
        apply_channel_table(
            raw_eeg(), read_channel_table(path), strict=True, apply_status=True
        )


def test_shared_csv_policy_keeps_legacy_duplicate_semantics(tmp_path):
    from meganorm.utils.eeg import read_montage_positions

    path = tmp_path / "cap.csv"
    path.write_text("Channel,X,Y,Z\nCz,0,0,0.1\nCz,0,0,0.2\n")
    assert read_montage_positions(path, strict=False)["Cz"] == [0, 0, 0.2]
    with pytest.raises(ValueError, match="unique"):
        read_montage_positions(path, strict=True)


def test_standard_1020_montage_uses_supported_name(monkeypatch):
    from meganorm.utils.eeg import make_standard_1020_montage

    calls = []
    sentinel = object()
    monkeypatch.setattr(
        mne.channels,
        "make_standard_montage",
        lambda name: (calls.append(name), sentinel)[1],
    )
    for names, expected in [
        (["colin27_1020", "standard_1020"], "colin27_1020"),
        (["standard_1020"], "standard_1020"),
    ]:
        monkeypatch.setattr(mne.channels, "get_builtin_montages", lambda: names)
        assert make_standard_1020_montage() is sentinel
        assert calls[-1] == expected


def test_standard_1020_montage_preserves_coordinates():
    import warnings
    from meganorm.utils.eeg import make_standard_1020_montage

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Montage name 'standard_1020' is deprecated",
            category=FutureWarning,
        )
        name = (
            "standard_1020"
            if "standard_1020" in mne.channels.get_builtin_montages()
            else "colin27_1020"
        )
        expected = mne.channels.make_standard_montage(name).get_positions()
    actual = make_standard_1020_montage().get_positions()
    assert actual["coord_frame"] == expected["coord_frame"]
    for name, position in expected["ch_pos"].items():
        np.testing.assert_array_equal(actual["ch_pos"][name], position)
