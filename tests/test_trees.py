import copy
import json

import pytest
from pydantic import ValidationError

from freeassist.config import load_settings
from freeassist.kb.build import known_rt_ids
from freeassist.trees.model import Diagnosis, load_trees

S = load_settings()


@pytest.fixture(scope="module")
def loaded():
    return load_trees(S.trees_path, S.overlay_path, known_rt_ids(S.kb_path))


@pytest.fixture
def raw_tree() -> dict:
    data = json.loads(S.trees_path.read_text(encoding="utf-8"))
    return copy.deepcopy(data["diagnoses"][0])


def test_three_provided_trees_are_valid(loaded):
    trees, _ = loaded
    assert set(trees) == {"diag_fixed_001", "diag_mobile_001", "diag_billing_001"}
    for tree in trees.values():
        assert len(tree.nodes) == 3 and len(tree.outcomes) == 4


def test_every_standard_response_ref_is_mapped(loaded):
    trees, sr_map = loaded
    refs = set().union(*(t.standard_response_refs() for t in trees.values()))
    assert len(refs) == 6
    assert refs <= sr_map.keys()


def test_either_or_questions_get_branch_labels(loaded):
    trees, _ = loaded
    bill_n1 = trees["diag_billing_001"].node("bill_n1")
    assert bill_n1.branch("yes").label == "Rejet confirmé côté back-office"
    assert bill_n1.branch("no").label is not None


def test_broken_next_is_rejected(raw_tree):
    raw_tree["nodes"][0]["branches"][0]["next"] = "does_not_exist"
    with pytest.raises(ValidationError, match="unknown"):
        Diagnosis.model_validate(raw_tree)


def test_cycle_is_rejected(raw_tree):
    raw_tree["nodes"][1]["branches"][0]["next"] = raw_tree["nodes"][0]["id"]
    with pytest.raises(ValidationError, match="cycle"):
        Diagnosis.model_validate(raw_tree)


def test_node_needs_yes_and_no(raw_tree):
    raw_tree["nodes"][0]["branches"][1]["condition"] = "yes"
    with pytest.raises(ValidationError, match="exactly one"):
        Diagnosis.model_validate(raw_tree)
