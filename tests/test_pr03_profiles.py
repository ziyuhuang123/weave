import json
import shutil
from pathlib import Path

import pytest

from weave.profiles.loader import (DEFAULT_DATA_DIR, discover_profiles, load_profile,
                                   load_profile_by_hw, load_profiles)
from weave.profiles.schema import M_CAP, HardwareProfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "weave" / "profiles" / "data"


def raw_profile(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def test_three_platform_profiles_load():
    profiles = load_profiles()
    assert len(profiles) == 3
    assert set(profiles) == {
        "sm103_nvidia_b300_148sm_ep2",
        "sm90_nvidia_h20_78sm_ep8",
        "gfx942_amd_instinct_mi308x_80cu_ep8",
    }
    assert {p.arch for p in profiles.values()} == {"sm103", "sm90", "gfx942"}
    assert profiles["sm103_nvidia_b300_148sm_ep2"].num_sms_or_cus == 148
    assert profiles["sm90_nvidia_h20_78sm_ep8"].num_sms_or_cus == 78
    assert profiles["gfx942_amd_instinct_mi308x_80cu_ep8"].num_sms_or_cus == 80


def test_every_tau_lut_is_513_entries_nonnegative_and_monotone():
    for profile in load_profiles().values():
        assert profile.block_ms
        for bm in profile.block_ms:
            lut = profile.tau_lut(bm)
            assert len(lut) == M_CAP + 1
            assert all(0.0 <= x < float("inf") for x in lut)
            assert all(a <= b for a, b in zip(lut, lut[1:]))
            assert profile.tau(bm, 0) == lut[1]
            assert profile.tau(bm, 9999) == lut[M_CAP]


def test_gfx942_has_five_monotone_wave_buckets():
    profile = load_profile_by_hw("gfx942_amd_instinct_mi308x_80cu_ep8")
    assert sorted(profile.amd_wave_buckets) == [16, 32, 64, 128, 256]
    vals = [profile.amd_wave_buckets[k] for k in sorted(profile.amd_wave_buckets)]
    assert vals == sorted(vals)
    assert all(0.0 < v <= 1.0 for v in vals)


@pytest.mark.parametrize("field,bad", [
    ("b_mem_gbps", 0.0),
    ("b_mem_gbps", -1.0),
    ("b_combine_gbps", -5.0),
    ("alpha_wave", 1.5),
    ("rho0", -0.1),
    ("cu_out_eff", 1.01),
])
def test_nonphysical_scalars_are_rejected(field, bad):
    raw = raw_profile("b300_sm103.json")
    raw[field] = bad
    with pytest.raises(ValueError, match=field):
        HardwareProfile.from_dict(raw)


def test_negative_tau_curve_rejected():
    raw = raw_profile("h20_sm90.json")
    raw["tau_lut_by_bm"]["16"] = {"base_us": -0.1, "per_row_us": 0.01}
    with pytest.raises(ValueError, match="base_us"):
        HardwareProfile.from_dict(raw)


def test_nonmonotone_explicit_lut_rejected():
    raw = raw_profile("mi308x_gfx942.json")
    raw["tau_lut_by_bm"]["64"] = [1.0] * M_CAP + [0.5]
    with pytest.raises(ValueError, match="not monotone"):
        HardwareProfile.from_dict(raw)


def test_wrong_lut_length_rejected():
    raw = raw_profile("b300_sm103.json")
    raw["tau_lut_by_bm"]["32"] = [1.0] * 10
    with pytest.raises(ValueError, match="513"):
        HardwareProfile.from_dict(raw)


def test_amd_buckets_only_for_gfx942_and_strictly_increasing():
    raw = raw_profile("mi308x_gfx942.json")
    raw["amd_wave_buckets"]["32"] = 0.38
    with pytest.raises(ValueError, match="amd_wave_buckets"):
        HardwareProfile.from_dict(raw)
    raw = raw_profile("b300_sm103.json")
    raw["amd_wave_buckets"] = {"16": 0.4}
    with pytest.raises(ValueError, match="gfx942"):
        HardwareProfile.from_dict(raw)


def test_missing_required_field_is_rejected():
    raw = raw_profile("b300_sm103.json")
    del raw["b_mem_gbps"]
    with pytest.raises(ValueError, match="missing required field"):
        HardwareProfile.from_dict(raw)


def test_discovery_is_deterministic_and_sorted():
    first = discover_profiles(DATA)
    second = discover_profiles(DATA)
    assert first == second
    assert list(first) == sorted(first)
    assert tuple(p.name for p in first) == ("b300_sm103.json", "h20_sm90.json", "mi308x_gfx942.json")


def test_loader_reports_bad_json_with_path(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError, match=str(bad)):
        load_profile(bad)


def test_unknown_hw_id_is_clear():
    with pytest.raises(KeyError, match="unknown hw_id"):
        load_profile_by_hw("does-not-exist")


def test_default_data_dir_exists_and_matches_fixture():
    assert DEFAULT_DATA_DIR == DATA
    assert len(load_profiles(DATA)) == 3


def test_duplicate_hw_id_rejected(tmp_path):
    shutil.copy(DATA / "b300_sm103.json", tmp_path / "a.json")
    shutil.copy(DATA / "b300_sm103.json", tmp_path / "b.json")
    with pytest.raises(ValueError, match="duplicate hw_id"):
        load_profiles(tmp_path)