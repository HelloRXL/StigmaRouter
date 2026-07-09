from model.stigmarouter_srw_flow import _changed_rule_ids_from_curator_ops


def test_changed_rule_ids_include_only_unique_adds_and_updates():
    operations = [
        {"type": "ADD", "bullet_id": "snb-001"},
        {"type": "UPDATE", "bullet_id": "iae-002"},
        {"type": "DELETE", "bullet_id": "lbc-003"},
        {"type": "ADD", "bullet_id": "snb-001"},
    ]

    assert _changed_rule_ids_from_curator_ops(operations) == ["snb-001", "iae-002"]
