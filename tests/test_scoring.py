import json
import pytest
from tests.conftest import MockLLMClient
from abl.scoring import extract_findings, score_run, ScoreResult


def test_extract_findings():
    mock_response = json.dumps({
        "classifications": {"CVE-1": "critical", "CVE-2": "high"},
        "top_3": ["CVE-1", "CVE-2", "CVE-3"],
    })
    client = MockLLMClient([mock_response])
    result = extract_findings(client=client, model_id="scorer-model",
                              extraction_prompt="Extract findings as JSON",
                              synthesis="The analysis shows CVE-1 is critical...")
    assert result["classifications"]["CVE-1"] == "critical"
    assert len(result["top_3"]) == 3


def test_extract_findings_handles_markdown_json():
    mock_response = '```json\n{"classifications": {"CVE-1": "critical"}}\n```'
    client = MockLLMClient([mock_response])
    result = extract_findings(client, "m", "prompt", "text")
    assert result["classifications"]["CVE-1"] == "critical"


def test_score_run_s1():
    extracted = {
        "classifications": {"CVE-1": "critical", "CVE-2": "high", "CVE-3": "medium"},
        "top_3": ["CVE-1", "CVE-2", "CVE-3"],
    }
    ground_truth = {
        "classifications": {"CVE-1": "critical", "CVE-2": "high", "CVE-3": "low"},
        "top_3": ["CVE-1", "CVE-2", "CVE-4"],
    }
    scoring_config = {
        "metrics": [
            {"name": "classification_accuracy", "type": "per_item_accuracy", "field": "classifications"},
            {"name": "top_3_jaccard", "type": "jaccard", "field": "top_3"},
        ],
        "task_score": "mean(classification_accuracy, top_3_jaccard)",
    }
    result = score_run(extracted, ground_truth, scoring_config)
    assert isinstance(result, ScoreResult)
    assert result.sub_scores["classification_accuracy"] == pytest.approx(2/3)
    assert 0.0 < result.task_score < 1.0


def test_score_run_precision_recall():
    extracted = {"findings": ["A", "B", "C"]}
    ground_truth = {"findings": ["A", "B", "D"]}
    scoring_config = {
        "metrics": [
            {"name": "detection_precision", "type": "precision_recall", "field": "findings", "component": "precision"},
            {"name": "detection_recall", "type": "precision_recall", "field": "findings", "component": "recall"},
        ],
        "task_score": "mean(detection_precision, detection_recall)",
    }
    result = score_run(extracted, ground_truth, scoring_config)
    assert result.sub_scores["detection_precision"] == pytest.approx(2/3)
    assert result.sub_scores["detection_recall"] == pytest.approx(2/3)
