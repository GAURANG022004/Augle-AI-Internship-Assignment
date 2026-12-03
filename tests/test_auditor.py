from llm_auditor import DatasetTools


def test_missing_category_is_flagged_as_imbalanced():
    tools = DatasetTools({
        "images": [{"id": 1}],
        "categories": [{"id": 1, "name": "board"}, {"id": 2, "name": "connector"}],
        "annotations": [{"image_id": 1, "category_id": 1}],
    })
    distribution = tools.class_distribution()
    assert distribution["is_imbalanced"]
    assert distribution["classes_without_annotations"] == ["connector"]
    assert distribution["imbalance_ratio_max_over_min"] is None
