from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .client import TOKEN_FIELDS


REPORT_VERSION = "tripartite-report-v2"


def _key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (str(row["dataset"]).casefold(),
            str(row.get("model_name") or row.get("model_id") or row.get("model")),
            int(row.get("updates", row.get("update_count", 0))))


def _valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _nullable_sum(values: list[Any], *, empty: bool = False) -> int | float | None:
    if not values:
        return 0 if empty else None
    return sum(values) if all(_valid_number(value) for value in values) else None


ROUND_METRICS = (
    "answer_reused", "reuse_eligible", "reuse_check_attempted", "reuse_check_succeeded",
    "llm_translate_calls", "llm_reasoning_calls", "llm_reasoning_calls_avoided",
    "verified_lemmas_added", "rejected_lemmas", "checker_seconds",
    "unknown_rechecks",
    "sat_truncation_retry_calls",
)


def _observed_sum(items: list[dict[str, Any]], field: str) -> int | float:
    values = [item.get("observed", {}).get(field, item.get(field)) for item in items]
    return sum(value for value in values if _valid_number(value))


def _incurred_record(call: dict[str, Any], invocation: str | None) -> tuple[dict, dict] | None:
    usage, timing = call.get("usage") or {}, call.get("timing") or {}
    if invocation is None:
        return usage, timing
    call_invocation = call.get("invocation_id")
    if call_invocation is not None and call_invocation != invocation:
        return None
    if call_invocation is None:
        return ({field: 0 for field in (*TOKEN_FIELDS, "cost")} if call.get("cached") else {}, {})
    if "current_invocation_usage" in call:
        usage = call["current_invocation_usage"] or {}
    elif call.get("recovered_attempt_count", 0):

        usage = {}
    if "current_invocation_timing" in call:
        timing = call["current_invocation_timing"] or {}
    elif call.get("recovered_attempt_count", 0):
        timing = {"logical_elapsed_seconds": timing.get("current_invocation_elapsed_seconds")}
    return usage, timing


def _ratio(numerator: Any, denominator: Any) -> float | None:
    return numerator / denominator if _valid_number(numerator) and _valid_number(denominator) and denominator else None


def _wilson(correct: int, total: int) -> tuple[float | None, float | None]:
    if not total:
        return None, None
    z = 1.959963984540054
    p = correct / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return max(0.0, center - half), min(1.0, center + half)


def _scope_metrics(rounds: list[dict[str, Any]], current_invocation_id: str | None) -> dict[str, Any]:
    experiment_calls: dict[Any, dict[str, Any]] = {}
    incurred_calls: dict[Any, dict[str, Any]] = {}
    for round_index, round_row in enumerate(rounds):
        for call_index, call in enumerate(round_row.get("calls", [])):
            fallback = (round_index, call_index)
            identity = call.get("source_call_id") if call.get("cached") else call.get("call_id")
            identity = identity or fallback
            if identity not in experiment_calls or not call.get("cached"):
                experiment_calls[identity] = call

            incurred_calls.setdefault(call.get("call_id") or fallback, call)

    usage = [(call.get("original_usage") if call.get("cached") else call.get("usage")) or {}
             for call in experiment_calls.values()]
    timings = [(call.get("original_timing") if call.get("cached") else call.get("timing")) or {}
               for call in experiment_calls.values()]
    new_records = [record for call in incurred_calls.values()
                   if (record := _incurred_record(call, current_invocation_id)) is not None]
    new_usage = [record[0] for record in new_records]
    measured = bool(rounds)
    result: dict[str, Any] = {
        "measured_rounds": len(rounds), "logical_calls": len(experiment_calls),
        "cache_hits": sum(bool(call.get("cached")) for call in incurred_calls.values()),
        "attempts": sum(int(call.get("original_attempt_count", call.get("attempt_count", len(call.get("attempts", [])))))
                        for call in experiment_calls.values()),
        "failed_calls": sum(call.get("ok") is not True for call in experiment_calls.values()),
    }
    for field in (*TOKEN_FIELDS, "cost"):
        result[field] = _nullable_sum([item.get(field) for item in usage], empty=measured)
        result[f"observed_{field}"] = _observed_sum(usage, field) if measured else None
        result[f"incurred_{field}"] = _nullable_sum([item.get(field) for item in new_usage], empty=measured)
    result["usage_complete"] = measured and all(result[field] is not None for field in TOKEN_FIELDS[:3])
    result["incurred_usage_complete"] = measured and all(result[f"incurred_{field}"] is not None for field in TOKEN_FIELDS[:3])
    result["calls_missing_usage"] = sum(not all(_valid_number(item.get(field)) for field in TOKEN_FIELDS[:3])
                                        for item in usage)
    for source, target in (("request_seconds", "api_seconds"), ("queue_seconds", "queue_seconds"),
                           ("backoff_seconds", "backoff_seconds"),
                           ("logical_elapsed_seconds", "call_elapsed_seconds")):
        result[target] = _nullable_sum([item.get(source) for item in timings], empty=measured)
        result[f"incurred_{target}"] = _nullable_sum([record[1].get(source) for record in new_records], empty=measured)
    result["local_seconds"] = _nullable_sum([row.get("local_seconds") for row in rounds])
    result["round_elapsed_seconds_sum"] = _nullable_sum([row.get("elapsed_seconds") for row in rounds])
    components = [result["call_elapsed_seconds"], result["local_seconds"]]
    result["accounted_seconds_sum"] = _nullable_sum(components) if measured else None
    for name in ROUND_METRICS:
        result[name] = _nullable_sum([(row.get("metrics") or {}).get(name) for row in rounds])
    for name, numerator, denominator in (
        ("answer_reuse_rate", "answer_reused", "reuse_eligible"),
        ("assignment_reuse_success_rate", "reuse_check_succeeded", "reuse_check_attempted"),
    ):
        result[name] = _ratio(result[numerator], result[denominator])
    lemma_snapshots = [(row.get("metrics") or {}).get("verified_lemmas_total") for row in rounds]
    lemma_sum = _nullable_sum(lemma_snapshots)
    result["verified_lemmas_total_mean"] = _ratio(lemma_sum, len(rounds))
    result["verified_lemmas_total_max"] = max(lemma_snapshots) if lemma_snapshots and lemma_sum is not None else None
    result["unresolved_round_n"] = sum(str(row.get("status", "")).casefold() in {
        "unresolved", "failed", "error", "blocked", "unsupported"} or
        str(row.get("answer", "")).casefold() == "unresolved" for row in rounds)
    result["formalization_failed_round_n"] = sum(
        row.get("formalization_failed") is True or
        str(row.get("diagnostic") or "").startswith(("FORMALIZATION_ERROR", "ENCODING_ERROR"))
        for row in rounds)
    for kind, field in (("certificate", "certificate_valid"), ("assignment", "assignment_valid"),
                        ("assignment_original", "assignment_valid_original"),
                        ("assignment_translated", "assignment_valid_translated")):
        values = [row.get(field) for row in rounds]
        evaluated = sum(isinstance(value, bool) for value in values)
        valid = sum(value is True for value in values)
        result[f"{kind}_evaluated_n"] = evaluated
        result[f"{kind}_valid_n"] = valid
        result[f"{kind}_valid_rate"] = _ratio(valid, evaluated)
    return result


def compute_report(rows: Iterable[dict[str, Any]],
                   expected_groups: list[dict[str, Any]], *,
                   current_invocation_id: str | None = None,
                   wall_clock_seconds: float | None = None) -> dict[str, Any]:
    rows = list(rows)
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_key(row)].append(row)
    expected = {_key(group): group for group in expected_groups}
    groups = []
    for key in sorted(set(expected) | set(grouped)):
        group_rows = grouped.get(key, [])
        spec = expected.get(key, group_rows[0] if group_rows else {})
        sample_ids = [str(row["sample_id"]) for row in group_rows]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("Duplicate sample rows in a report group; select one run/replicate before reporting")
        expected_n = int(spec.get("expected_n", len(group_rows)))
        if expected_n < len(group_rows):
            raise ValueError("Observed group is larger than expected_n")
        final_rounds: list[dict[str, Any]] = []
        all_rounds: list[dict[str, Any]] = []
        update_rounds: list[dict[str, Any]] = []
        label_correct = 0
        label_evaluated = 0
        correct = 0
        final_observed = 0
        terminal = 0
        failed_samples = 0
        all_correct = 0
        all_gold_n = 0
        for row in group_rows:
            rounds = row.get("rounds") or []
            indices = [int(item.get("round_index", index)) for index, item in enumerate(rounds)]
            if len(indices) != len(set(indices)) or any(index < 0 or index > key[2] for index in indices):
                raise ValueError("Invalid or duplicate round_index")
            final = next((item for index, item in zip(indices, rounds) if index == key[2]), None)
            all_rounds.extend(rounds)
            update_rounds.extend(item for index, item in zip(indices, rounds) if index > 0)
            all_correct += sum(item.get("correct") is True and item.get("gold") is not None for item in rounds)
            all_gold_n += sum(item.get("gold") is not None and item.get("correct") is not None for item in rounds)
            if final is not None:
                final_rounds.append(final)
                final_observed += 1
                correct += final.get("correct") is True
                matched = final.get("label_correct")
                if matched is None and final.get("gold") is not None and final.get("answer") is not None:
                    matched = str(final["answer"]).casefold() == str(final["gold"]).casefold()
                label_evaluated += isinstance(matched, bool)
                label_correct += matched is True
            failed = str(row.get("status", "")).casefold() in {"failed", "error", "blocked", "unsupported"}
            failed_samples += failed or any(item.get("error") or item.get("status") in {
                "failed", "error", "UNRESOLVED", "unresolved"} for item in rounds)
            terminal += failed or final is not None
        n_observed = len(group_rows)
        status = "not_run" if not n_observed else "complete" if terminal == expected_n else "partial"
        ci_low, ci_high = _wilson(correct, expected_n) if status == "complete" else (None, None)
        sat_predictions = [row for row in final_rounds if str(row.get("answer", "")).casefold() == "sat"]
        verified_sat = sum(row.get("assignment_valid") is True for row in sat_predictions)
        group: dict[str, Any] = {
            "dataset": key[0], "model_name": key[1], "model_id": spec.get("model_id", spec.get("model")),
            "provider": spec.get("provider"), "updates": key[2], "status": status,
            "expected_n": expected_n, "observed_n": n_observed,
            "not_run_n": expected_n - n_observed, "terminal_n": terminal,
            "failed_sample_n": failed_samples,
            "final_update_accuracy_numerator": correct if n_observed else None,
            "final_update_accuracy_denominator": expected_n,
            "final_update_accuracy": correct / expected_n if n_observed and expected_n else None,
            "final_update_measured_n": final_observed,
            "final_update_accuracy_ci95_low": ci_low,
            "final_update_accuracy_ci95_high": ci_high,
            "final_update_label_evaluated_n": label_evaluated,
            "final_update_label_accuracy_numerator": label_correct if label_evaluated else None,
            "final_update_label_accuracy_denominator": expected_n,
            "final_update_label_accuracy": label_correct / expected_n if label_evaluated and expected_n else None,
            "final_update_sat_prediction_n": len(sat_predictions),
            "final_update_sat_verified_assignment_n": verified_sat,
            "final_update_sat_verified_assignment_rate": _ratio(verified_sat, len(sat_predictions)),
            "accuracy_is_complete": status == "complete",
            "all_rounds_gold_evaluated_n": all_gold_n,
            "all_rounds_accuracy_numerator": all_correct if all_gold_n == expected_n * (key[2] + 1) else None,
            "all_rounds_accuracy_denominator": expected_n * (key[2] + 1),
            "all_rounds_accuracy": all_correct / all_gold_n
                if all_gold_n and all_gold_n == expected_n * (key[2] + 1) else None,
        }
        for label, selected in (("final_update", final_rounds), ("updates_only", update_rounds), ("all_rounds", all_rounds)):
            group.update({f"{label}_{field}": value for field, value in
                          _scope_metrics(selected, current_invocation_id).items()})
            measured_samples = (final_observed if label == "final_update" else
                sum(any(label == "all_rounds" or int(r.get("round_index", i)) > 0
                        for i, r in enumerate(row.get("rounds") or [])) for row in group_rows))
            group[f"{label}_cost_measured_samples"] = measured_samples
            for field in ("total_tokens", "api_seconds", "local_seconds", "accounted_seconds_sum"):
                group[f"{label}_{field}_per_sample"] = _ratio(group[f"{label}_{field}"], measured_samples)
        groups.append(group)
    return {
        "schema_version": REPORT_VERSION, "groups": groups,
        "wall_clock_seconds": wall_clock_seconds,
        "current_invocation_id": current_invocation_id,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                         for key, value in row.items()} for row in rows)


def write_report(output_dir: str | Path, rows: Iterable[dict[str, Any]],
                 expected_groups: list[dict[str, Any]], **kwargs: Any) -> None:
    report = compute_report(rows, expected_groups, **kwargs)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                       allow_nan=False) + "\n", encoding="utf-8")
    _write_csv(directory / "summary.csv", report["groups"])
