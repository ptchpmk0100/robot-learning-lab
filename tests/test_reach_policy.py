import pickle

import pytest

from rll.reach_policy import load_reach_policy


def test_loading_a_folder_without_policy_weights_identifies_the_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        load_reach_policy(str(tmp_path))

    assert error.value.filename == str(tmp_path / "policy.pt")


def test_loading_a_malformed_file_rejects_it_before_a_policy_can_be_used(tmp_path):
    (tmp_path / "policy.pt").write_bytes(b"not a serialized policy")

    with pytest.raises(pickle.UnpicklingError, match="Weights only load failed"):
        load_reach_policy(tmp_path)
