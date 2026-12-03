from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any

from .prompts import json_object, validate_parse
from .store import StateStore


def canonical_answer(answer: str | None) -> str | None:
    if answer is None:
        return None
    return {"uncertain": "Unknown", "unknown": "Unknown", "true": "True", "false": "False",
            "sat": "SAT", "unsat": "UNSAT", "unresolved": "UNRESOLVED",
            "inconsistent": "Inconsistent"}.get(str(answer).lower(), str(answer))


def identity_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def run_sample(sample: dict[str, Any], model_name: str, model: dict[str, Any],
                     config: dict[str, Any], client: Any, store: StateStore,
                     *, run_identity: str) -> dict[str, Any]:
    if config.get("algorithm", "tripartite") != "tripartite":
        raise ValueError("Only the tripartite memory algorithm is supported")
    from .tripartite import Engine
    from .tripartite_prompts import search_messages as reasoning_messages
    from .tripartite_prompts import parse_messages as translation_messages
    from .tripartite_prompts import TRANSLATION_PROMPT_VERSION as translation_prompt_version
    from .tripartite_prompts import PROMPT_VERSION as reasoning_prompt_version
    policy = config.get("memory_accuracy", {})
    allowed_policy = {"sat_truncation_retry_max_tokens"}
    if not isinstance(policy, dict) or set(policy) - allowed_policy:
        raise ValueError("Invalid memory_accuracy policy fields")
    for field in allowed_policy:
        if field in policy and (type(policy[field]) is not int or policy[field] < 0):
            raise ValueError(f"{field} must be a nonnegative integer")
    stream = f"{model_name}/{sample['sample_id']}"
    store.ensure(stream, {"run_identity": run_identity, "sample_hash": identity_digest(sample),
                          "model_name": model_name, "model": model})
    saved = store.load(stream)
    engine = Engine.from_dict(saved["engine"]) if saved["engine"] else None
    symbols = saved["symbols"]
    task = copy.deepcopy(sample["task"])
    coordinate_sat = sample["dataset"] == "satbench" and bool(task.get("variable_mapping_text"))
    if coordinate_sat:
        task["symbol_convention"] = "satbench_coordinates"
    usage_settings = {"temperature": config.get("temperature", 0),
                      "reasoning_effort": model.get("reasoning_effort", "medium")}
    parse_settings = {**usage_settings, "reasoning_effort": model.get(
        "reasoning_effort_parse", usage_settings["reasoning_effort"])}
    parse_model = {**model, "name": model_name}
    if "reasoning_enabled_parse" in model:
        parse_model["reasoning_enabled"] = model["reasoning_enabled_parse"]

    for round_index in range(saved["next_round"], len(sample["batches"])):
        started = time.perf_counter()
        calls: list[dict[str, Any]] = []
        parse_call_count = 0
        incoming = copy.deepcopy(sample["batches"][round_index])
        if round_index == 0 and task.get("background_text", "").strip():
            incoming.insert(0, {"pid": "__background__", "text": task["background_text"]})
        store.receive(stream, round_index, incoming)
        pending = store.pending(stream)
        working = Engine.from_dict(engine.to_dict()) if engine is not None else None
        parsed, query, new_symbols = [], None, symbols
        diagnostic: str | None = None
        parse_ok = not pending
        for attempt in range(int(config.get("parse_attempts", 2))):
            if parse_ok:
                break
            record = await client.call(
                parse_model,
                step=f"{stream}/r{round_index}/parse{attempt}/{translation_prompt_version}",
                messages=translation_messages(task, pending, symbols, initialize=working is None,
                                        error=diagnostic,
                                        known_constants=list(working.domain) if working else [],
                                        fixed_query_ast=working.query_ast if working else None),
                max_tokens=int(model.get("max_tokens_parse", 16384)), **parse_settings,
            )
            parse_call_count += 1
            calls.append(record)
            if not record.get("ok"):
                diagnostic = "API_ERROR: " + str(record.get("error", "request failed"))[:1000]
                continue
            try:
                parsed, query, new_symbols = validate_parse(
                    json_object(record.get("content", "")), pending,
                    need_query=working is None and task["type"] == "proving",
                    known_symbols=symbols,
                )
                if coordinate_sat:
                    import re
                    if any(s["arity"] != 0 or not re.fullmatch(r"x_(0|[1-9]\d*)_(0|[1-9]\d*)_(0|[1-9]\d*)", s["pred"])
                           for s in new_symbols):
                        raise ValueError("SATBench predicates must use x_<coordinate> names and arity 0")
                if working is not None and query is not None and query != working.query_ast:
                    raise ValueError("The fixed query cannot be changed after initialization")
                if task["type"] != "proving" and query is not None:
                    raise ValueError("A SAT task has no query_ast")
                parse_ok = True
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                diagnostic = f"FORMALIZATION_ERROR: {exc}"

        result: dict[str, Any] = {"answer": "UNRESOLVED", "diagnostic": diagnostic}
        accepted: list[dict[str, Any]] = []
        if parse_ok:
            if working is None:
                working = Engine(task="prove" if task["type"] == "proving" else "sat",
                                 query_ast=query, config=config.get("engine", {}))
            working.bind_symbols(new_symbols)
            action_index = 0
            previous_truncated = False
            truncation_retry_calls = 0
            async def propose(packet: dict[str, Any]) -> dict[str, Any]:
                nonlocal action_index, previous_truncated, truncation_retry_calls
                action_index += 1
                token_limit = int(model.get("max_tokens_search", 8192))
                if (coordinate_sat and previous_truncated
                      and action_index == 2
                      and policy.get("sat_truncation_retry_max_tokens", 0)):
                    raised_limit = min(policy["sat_truncation_retry_max_tokens"],
                                       token_limit + token_limit // 4)
                    if raised_limit > token_limit:
                        token_limit = raised_limit
                        truncation_retry_calls += 1
                record = await client.call(
                    {**model, "name": model_name},
                    step=f"{stream}/r{round_index}/search{action_index}/{reasoning_prompt_version}",
                    messages=reasoning_messages(packet),
                    max_tokens=token_limit, **usage_settings,
                )
                calls.append(record)
                previous_truncated = (record.get("error") or {}).get("code") == "TRUNCATED"
                if not record.get("ok"):
                    error_code = (record.get("error") or {}).get("code", "API_ERROR")
                    if error_code == "TRUNCATED":
                        return {"answer": "invalid", "error": (
                            "The previous request exhausted its output budget before a complete answer. "
                            "Produce a concrete compact JSON answer; prioritize the complete assignment "
                            "or answer before optional lemmas. Do not repeat the input formulas.")}
                    return {"action": "invalid", "error": error_code}
                try:
                    return json_object(record.get("content", ""))
                except (ValueError, TypeError):
                    return {"action": "invalid", "error": "INVALID_JSON"}
            try:
                result = await working.update(parsed, propose=propose,
                                              budget=config.get("engine", {}))
                result["metrics"]["sat_truncation_retry_calls"] = truncation_retry_calls
                diagnostic = result.get("diagnostic")
                if working.pending_inputs:
                    working = engine
                else:
                    accepted = parsed
                    engine = working
                    symbols = new_symbols
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                result = {"answer": "UNRESOLVED", "diagnostic": f"ENCODING_ERROR: {exc}"}

        answer = canonical_answer(result.get("answer")) or "UNRESOLVED"
        certified = answer in {"True", "False", "SAT", "UNSAT"}
        certificate_valid = None
        audit_started = time.perf_counter()
        if certified and engine is not None:
            verification = engine.verify_certificates()
            certificate_valid = verification is True or (isinstance(verification, dict) and verification.get("valid") is True)
            if verification is False or (isinstance(verification, dict) and verification.get("valid") is not True):
                answer, certified = "UNRESOLVED", False
                result["diagnostic"] = "CERTIFICATE_VERIFICATION_FAILED"
        final = round_index == sample["updates"]
        gold = canonical_answer(sample["reference"]["final_answer"]) if final else None
        evaluation: dict[str, Any] = {}
        if final and coordinate_sat:
            from .evaluation import evaluate_final_assignment
            state = engine.to_dict() if engine is not None else {}
            evaluation = evaluate_final_assignment(
                sample, answer, (state.get("A") or {}).get("assignment"),
                engine.compiler.atom_ids if engine is not None else None,
            )
        label_correct = answer == gold if final else None
        correct = label_correct
        if final and answer in {"True", "False", "SAT", "UNSAT"}:
            correct = bool(label_correct and certified and certificate_valid)
        if final and coordinate_sat and answer == "SAT":
            correct = bool(correct and evaluation.get("assignment_valid_original") is True)
        audit_seconds = time.perf_counter() - audit_started
        from .report import ROUND_METRICS
        metrics = {key: 0 for key in ROUND_METRICS}
        metrics.update(result.get("metrics", {}))
        metrics["llm_translate_calls"] = parse_call_count
        metrics["checker_seconds"] += audit_seconds
        metrics["final_audit_seconds"] = audit_seconds
        metrics.setdefault("verified_lemmas_total", len(engine.I) if engine else 0)
        current_api = sum((c.get("timing") or {}).get("current_invocation_elapsed_seconds",
                          (c.get("timing") or {}).get("logical_elapsed_seconds", 0)) or 0 for c in calls)
        elapsed = time.perf_counter() - started
        round_result = {
            "round_index": round_index, "answer": answer, "gold": gold,
            "correct": correct, "label_correct": label_correct,
            "certificate_valid": certificate_valid,
            "assignment_valid_translated": certificate_valid if answer == "SAT" else None,
            "assignment_valid": evaluation.get("assignment_valid_original") if coordinate_sat
                                else certificate_valid if answer == "SAT" else None,
            "formalization_failed": not parse_ok or str(result.get("diagnostic") or "").startswith("ENCODING_ERROR"),
            "status": "certified" if certified else "completed_unknown" if answer == "Unknown" else "unresolved", "calls": calls,
            "local_seconds": max(0.0, elapsed - current_api), "elapsed_seconds": elapsed,
            "metrics": metrics, "contexts": result.get("contexts", {}),
            "diagnostic": result.get("diagnostic"), "received_premises": len(incoming),
            "accepted_premises": len(accepted),
            **evaluation,
        }
        storage_started = time.perf_counter()
        store.finish_round(stream, round_index, round_result,
                           engine=engine.to_dict() if engine else saved["engine"],
                           symbols=symbols, accepted=accepted, certified=certified)
        storage_seconds = time.perf_counter() - storage_started
        round_result["storage_seconds"] = storage_seconds
        round_result["local_seconds"] += storage_seconds
        round_result["elapsed_seconds"] += storage_seconds
        store.update_round_metrics(stream, round_index, round_result)
    rounds = store.rounds(stream)
    return {"sample_id": sample["sample_id"], "dataset": sample["dataset"],
            "updates": sample["updates"], "model_name": model_name,
            "model_id": model["model"], "provider": model.get("provider"),
            "status": rounds[-1]["status"] if rounds else "not_run", "rounds": rounds}
