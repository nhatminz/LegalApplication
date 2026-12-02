from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from unicodedata import normalize

import httpx
import pytest

from conftest import envelope
from legal_application.pipeline import Pipeline
from legal_application.rubrics import rubric_sample
from legal_application.scoring import IMRS_METRIC, LabelError, evaluation_plan, score_rubric_labels
from legal_application.storage import atomic_json, atomic_jsonl, read_jsonl

ANSWER = "B thừa nhận khoản nợ.\n Vì vậy, B phải hoàn tất nghĩa vụ thanh toán."
REFERENCE = "Tòa xác định B đã ký xác nhận khoản vay.\n  Đối chiếu giấy nhận nợ và giải quyết yêu cầu trả tiền.\n"
QUOTE = "B thừa nhận khoản nợ."


def audited_case(doc="case-1", sizes=(1,)):
    issues = [f"Xác định nghĩa vụ đang tranh chấp số {i}?" for i in range(1, len(sizes) + 1)]
    return {"doc_name": doc, "category": "Civil",
            "input": {"facts_clean": "B ký văn bản xác nhận đã vay tiền.", "issues": issues,
                      "rules": [{"law_str": "Bộ luật Dân sự", "citation_str": None,
                                 "context_text": "Khoản vay tới hạn phải được hoàn trả."}]},
            "expected_answer": REFERENCE,
            "rubrics": {"version": 4, "issues": [
                {"issue_index": i, "issue_text": issue, "reference_verdict": None,
                 "criteria": [{"criterion_id": f"I{i}_C{j}", "description": f"Áp dụng điều kiện trả nợ {j}.",
                               "reference_reasoning": "B xác nhận khoản vay và thời hạn thanh toán."}
                              for j in range(1, size + 1)]}
                for i, (issue, size) in enumerate(zip(issues, sizes), 1)]}}


def rubric_labels(raw, scores):
    plan = evaluation_plan(rubric_sample(raw, 0))
    issues = [
        {"issue_index": issue["issue_index"], "evaluation_status": issue["evaluation_status"],
         "criterion_scores": [{"criterion_id": identifier, "score": score,
                               "evidence_from_model_answer": [QUOTE] if score else [],
                               "explanation": "B xác nhận nợ, làm rõ căn cứ phát sinh nghĩa vụ." if score
                               else "Bài làm bỏ sót nội dung áp dụng điều kiện của tiêu chí."}
                              for identifier, score in zip(issue["criterion_ids"], values)]}
        for issue, values in zip(plan["issues"], scores)
    ]
    return {"doc_name": raw["doc_name"], "category": raw["category"], "issues_evaluation": issues,
            "needs_review": plan["needs_review"],
            "evaluation_status": "needs_review" if plan["needs_review"] else "completed"}


def response(value):
    return httpx.Response(200, json=envelope(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)))


def pipeline(config, generator, judge):
    return Pipeline(config, generator_transport=httpx.MockTransport(generator), judge_transport=httpx.MockTransport(judge))


@pytest.mark.parametrize("score,expected", [(0, 0), (1, 0.5), (2, 1)])
def test_imrs_evidence_allows_nfc_and_whitespace_without_altering_judge_output(score, expected):
    raw = audited_case()
    labels = rubric_labels(raw, [[score]])
    item = labels["issues_evaluation"][0]["criterion_scores"][0]
    # Evidence remains verbatim after Unicode/whitespace normalization, including spans across lines.
    quote = normalize("NFD", "B thừa\t  nhận khoản nợ. Vì vậy, B phải hoàn tất")
    item["evidence_from_model_answer"] = [quote]
    result = score_rubric_labels(labels, rubric_sample(raw, 0), ANSWER)
    assert result["application_score"] == expected
    assert result["application_score_10"] == 10 * expected
    assert item["evidence_from_model_answer"] == [quote]


@pytest.mark.parametrize("score,evidence", [
    (1, []), (2, []), (1, [" \n\t "]), (1, ["B đã ký xác nhận khoản vay"]),
    (2, ["B thừa nhận khoản nợ. B phải hoàn tất"]),  # Discontinuous text.
    (2, ["B THỪA NHẬN KHOẢN NỢ."]),  # Not exact after normalization.
    (1, [QUOTE, "Không có đoạn này"]), (0, ["Model làm sai"]),
])
def test_imrs_rejects_invalid_evidence(score, evidence):
    raw = audited_case()
    labels = rubric_labels(raw, [[score]])
    labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = evidence
    with pytest.raises(LabelError):
        score_rubric_labels(labels, rubric_sample(raw, 0), ANSWER)


def test_imrs_requires_explanation_and_rejects_outcome_labels():
    raw = audited_case()
    sample = rubric_sample(raw, 0)
    labels = rubric_labels(raw, [[1]])
    issue = labels["issues_evaluation"][0]
    issue["criterion_scores"][0]["explanation"] = " \n "
    with pytest.raises(LabelError, match="missing explanation"):
        score_rubric_labels(labels, sample, ANSWER)
    issue["criterion_scores"][0]["explanation"] = "Đã áp dụng một phần."
    issue["outcome_correct"] = True
    with pytest.raises(LabelError, match="schema"):
        score_rubric_labels(labels, sample, ANSWER)


def test_imrs_can_report_unusable_reference_without_recording_zero():
    raw = audited_case(sizes=(2, 1))
    rubric = rubric_sample(raw, 0)
    labels = rubric_labels(raw, [[2, 1], [2]])
    issue = labels["issues_evaluation"][1]
    issue.update(evaluation_status="needs_review", criterion_scores=[])
    labels.update(evaluation_status="needs_review", needs_review=True)
    with pytest.raises(LabelError, match="requires a reason"):
        score_rubric_labels(labels, rubric, ANSWER)
    issue["review_reason"] = "Quy định được cung cấp mâu thuẫn với căn cứ của tiêu chí."
    result = score_rubric_labels(labels, rubric, ANSWER)
    assert result["application_score"] is result["application_score_10"] is None
    assert [i["application_score"] for i in result["issues"]] == [0.75, None]
    assert result["issues"][1]["evaluation_status"] == "needs_review"


def test_imrs_three_level_macro_full_judge_payload_and_retry(config_factory):
    cases = [audited_case("first", (1, 4)), audited_case("second", (2,))]
    cases[0]["rubrics"]["issues"][0]["reference_verdict"] = "Chấp nhận yêu cầu buộc hoàn trả toàn bộ khoản vay."
    scores = {"first": [[2], [0, 1, 1, 0]], "second": [[0, 0]]}
    config = config_factory(cases, evaluation_profile="rubric", batch_size=1)
    audited_path = config.project_root / "rule_application_audited.jsonl"
    config.input_jsonl.rename(audited_path)
    config = replace(config, input_jsonl=audited_path)
    source = audited_path.read_bytes()
    calls = []

    def generate(request):
        prompt = json.loads(request.content)["messages"][1]["content"]
        assert "B ký văn bản xác nhận đã vay tiền." in prompt
        assert "Khoản vay tới hạn phải được hoàn trả." in prompt
        assert all(secret not in prompt for secret in ("Tòa xác định", "Áp dụng điều kiện trả nợ",
                                                       "B xác nhận khoản vay", "Chấp nhận yêu cầu buộc hoàn trả",
                                                       "reference_verdict", "expected_answer"))
        # Equivalent wording from the model, without verbatim quotation of the facts or rules.
        return response(ANSWER)

    def judge(request):
        body = json.loads(request.content)
        payload = json.loads(body["messages"][1]["content"])
        doc = payload["doc_name"]
        raw = next(row for row in cases if row["doc_name"] == doc)
        assert {key: payload[key] for key in ("facts_clean", "issues", "rules")} == raw["input"]
        assert payload["expected_answer"] == raw["expected_answer"]
        assert payload["model_answer"] == ANSWER and payload["rubrics"] == raw["rubrics"]
        assert not payload["evaluation_plan"]["needs_review"]
        assert "outcome_scorable" not in json.dumps(payload["evaluation_plan"])
        assert "outcome_correct" not in body["messages"][0]["content"]
        labels = rubric_labels(raw, scores[doc])
        if not calls:
            labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = [
                "B đã ký xác nhận khoản vay"
            ]
        elif doc == "first":
            assert "continuous verbatim excerpt of model_answer" in body["messages"][0]["content"]
        else:
            interim = json.loads((config.run_dir / "summary.json").read_text())
            assert interim["counts"]["pending"] == 1
            assert interim["application_score"] is None and not interim["score_complete"]
        calls.append(doc)
        return response(labels)

    result = asyncio.run(pipeline(config, generate, judge).run())
    assert calls == ["first", "first", "second"]
    assert audited_path.read_bytes() == source
    assert result["application_score"] == (0.625 + 0) / 2
    assert result["application_score_10"] == 3.125
    assert result["evaluation_metric"] == IMRS_METRIC and result["score_scope"] == "full_dataset"
    assert result["score_complete"] and result["counts"]["scored"] == 2
    assert result["by_category"]["Civil"]["application_score"] == result["application_score"]
    assert "outcome_accuracy" not in json.dumps(result)
    first, second = read_jsonl(config.run_dir / "evaluations.jsonl")
    assert first["score_components"]["application_score"] == 0.625
    assert second["score_components"]["application_score"] == 0
    assert first["metadata"]["label_attempts"] == 2


def test_imrs_failed_judge_blocks_benchmark_until_successful_resume(config_factory):
    cases = [audited_case("first"), audited_case("second")]
    config = config_factory(cases, evaluation_profile="rubric", batch_size=1, judge_json_retries=0)
    calls = []

    def judge(request):
        payload = json.loads(json.loads(request.content)["messages"][1]["content"])
        doc = payload["doc_name"]
        calls.append(doc)
        labels = rubric_labels(next(row for row in cases if row["doc_name"] == doc), [[2]])
        if doc == "second" and calls.count(doc) == 1:
            labels["issues_evaluation"][0]["criterion_scores"][0]["evidence_from_model_answer"] = ["không xuất hiện"]
        return response(labels)

    incomplete = asyncio.run(pipeline(config, lambda _: response(ANSWER), judge).run())
    assert incomplete["status"] == "completed_with_errors"
    assert incomplete["application_score"] is None and not incomplete["score_complete"]
    assert incomplete["by_category"]["Civil"]["application_score"] is None
    assert incomplete["counts"]["scored"] == incomplete["counts"]["failed"] == 1
    error, = read_jsonl(config.run_dir / "errors.jsonl")
    assert error["stage"] == "evaluation"
    assert "continuous verbatim excerpt" in error["metadata"]["validation_errors"][0]

    completed = asyncio.run(pipeline(replace(config, resume=True), lambda _: pytest.fail("Already generated"), judge).run())
    assert calls == ["first", "second", "second"]
    assert completed["status"] == "completed" and completed["score_complete"]
    assert completed["application_score"] == 1 and completed["counts"]["skipped"] == 1


def test_imrs_marks_explicit_limit_as_selection_and_rejects_old_checkpoints(config_factory):
    cases = [audited_case("first"), audited_case("second")]
    config = config_factory(cases, evaluation_profile="rubric", limit=1)
    result = asyncio.run(pipeline(config, lambda _: response(ANSWER),
                                  lambda _: response(rubric_labels(cases[0], [[2]]))).run())
    assert result["application_score"] == 1 and result["score_scope"] == "selection"
    snapshot_path = config.run_dir / "config.json"
    snapshot = json.loads(snapshot_path.read_text())
    assert snapshot["evaluation_metric"] == IMRS_METRIC

    rejudge = replace(config, mode="judge-only", run_id="imrs-rejudge",
                      generation_jsonl=config.run_dir / "generations.jsonl")
    result = asyncio.run(pipeline(rejudge, lambda _: pytest.fail("Use saved generation"),
                                  lambda _: response(rubric_labels(cases[0], [[1]]))).run())
    assert result["application_score"] == 0.5
    assert result["generation"]["this_invocation"]["attempted"] == 0

    old_snapshot = {key: value for key, value in snapshot.items() if key != "evaluation_metric"}
    atomic_json(snapshot_path, old_snapshot)
    resumed = pipeline(replace(config, resume=True), lambda _: pytest.fail("No calls"), lambda _: pytest.fail("No calls"))
    with pytest.raises(ValueError, match="use a new RUN_ID"):
        asyncio.run(resumed.run())

    atomic_json(snapshot_path, snapshot)
    evaluations_path = config.run_dir / "evaluations.jsonl"
    record, = read_jsonl(evaluations_path)
    record.pop("evaluation_metric")
    atomic_jsonl(evaluations_path, [record])
    with pytest.raises(ValueError, match="different metric"):
        asyncio.run(resumed.run())
