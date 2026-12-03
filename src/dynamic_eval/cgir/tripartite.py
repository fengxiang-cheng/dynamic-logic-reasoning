from __future__ import annotations

import asyncio
import copy
import inspect
import json
import time
from dataclasses import asdict, dataclass, fields
from typing import Any, Awaitable, Callable

from .engine import Engine as VerifierEngine
from .logic import (AST, CNFCompiler, LogicError, atoms_in, canonical,
                    constants_in, evaluate_ast, substitute, validate_ast)

STATE_VERSION = "tripartite-memory-v1"
ProposalCallback = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


@dataclass
class EngineConfig:
    max_steps: int = 500_000
    max_llm_calls: int = 2
    max_seconds: float = 300.0
    verifier_max_steps: int = 100_000
    verifier_max_seconds: float = 30.0
    check_added_max_steps: int = 100_000
    check_added_max_seconds: float = 10.0
    max_new_lemmas: int = 16

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                raise ValueError(f"{field.name} must be nonnegative")
            if not field.name.endswith("seconds") and type(value) is not int:
                raise ValueError(f"{field.name} must be an integer")

    @classmethod
    def coerce(cls, value: EngineConfig | dict[str, Any] | None) -> EngineConfig:
        if isinstance(value, cls):
            return copy.copy(value)
        if value is None:
            return cls()
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown tripartite config fields: {sorted(unknown)}")
        return cls(**value)


class Engine:
    def __init__(self, task: str = "sat", query_ast: AST | None = None,
                 config: EngineConfig | dict[str, Any] | None = None) -> None:
        aliases = {"sat": "sat", "satisfiability": "sat", "prove": "prove", "proving": "prove"}
        if task.lower() not in aliases:
            raise ValueError("task must be 'sat' or 'prove'")
        self.task = aliases[task.lower()]
        self.query_ast = validate_ast(query_ast, query=True) if query_ast is not None else None
        self.config = EngineConfig.coerce(config)
        self.compiler = CNFCompiler()
        if self.query_ast is not None:
            self.compiler.register(self.query_ast)
            self.compiler.encode(self.query_ast)
        self.premises: dict[str, AST] = {}
        self.premise_text: dict[str, str] = {}
        self.symbols: list[dict[str, Any]] = []
        self.domain: list[str] = []
        self.A: dict[str, Any] = {"label": "UNRESOLVED", "verified": False,
                                  "assignment": None, "certificate": None, "epoch": -1}
        self.I: list[dict[str, Any]] = []
        self.epoch = -1
        self.pending_inputs: dict[str, dict[str, Any]] = {}
        self.last_diagnostic = "OK"
        self.events: list[dict[str, Any]] = []

    @property
    def answer(self) -> str:
        return self.A["label"]

    @property
    def R(self) -> dict[str, Any]:
        return {"D": copy.deepcopy(self.symbols), "F": copy.deepcopy(self.premises),
                "q": copy.deepcopy(self.query_ast), "domain": list(self.domain),
                "premise_text": copy.deepcopy(self.premise_text)}

    def bind_symbols(self, symbols: list[dict[str, Any]]) -> None:
        old = {s["pred"]: s for s in self.symbols}
        new: dict[str, dict[str, Any]] = {}
        for symbol in symbols:
            if (not isinstance(symbol, dict) or not isinstance(symbol.get("pred"), str)
                    or not symbol["pred"] or type(symbol.get("arity")) is not int
                    or symbol["arity"] not in (0, 1) or not isinstance(symbol.get("meaning"), str)):
                raise LogicError("Invalid symbol dictionary")
            pred = symbol["pred"]
            normalized = {key: copy.deepcopy(symbol[key]) for key in ("pred", "arity", "meaning")}
            if pred in new or (pred in old and old[pred] != normalized):
                raise LogicError("A symbol meaning cannot change", "APPEND_ONLY_VIOLATION")
            if pred in self.compiler.signatures and self.compiler.signatures[pred] != symbol["arity"]:
                raise LogicError("A symbol arity cannot change", "APPEND_ONLY_VIOLATION")
            new[pred] = normalized
        if not old.keys() <= new.keys():
            raise LogicError("Existing symbols cannot be removed", "APPEND_ONLY_VIOLATION")
        self.symbols = sorted(new.values(), key=lambda s: s["pred"])

    def _effective(self) -> dict[str, AST]:
        result: dict[str, AST] = {}
        for pid, ast in self.premises.items():
            if ast[0] == "forall":
                for constant in self.domain:
                    result[canonical([pid, constant])] = substitute(ast[2], ast[1], constant)
            else:
                result[canonical([pid])] = ast
        return result

    def _append(self, incoming: list[dict[str, Any]], query_ast: AST | None) -> list[AST]:
        pending = copy.deepcopy(self.pending_inputs)
        self.pending_inputs = pending
        seen: dict[str, Any] = {}
        for item in incoming:
            if not isinstance(item, dict) or not isinstance(item.get("pid"), str) or not item["pid"] or "ast" not in item:
                raise LogicError("Each premise requires a nonempty pid and ast")
            pid = item["pid"]
            if pid in seen and seen[pid] != item["ast"]:
                raise LogicError("Duplicate premise IDs disagree", "APPEND_ONLY_VIOLATION")
            seen[pid] = item["ast"]
            pending[pid] = copy.deepcopy(item)
        query = self.query_ast
        if query_ast is not None:
            query = validate_ast(query_ast, query=True)
            if self.query_ast is not None and query != self.query_ast:
                raise LogicError("A fixed query cannot change", "APPEND_ONLY_VIOLATION")
        if self.task == "prove" and query is None:
            raise LogicError("A proving task requires a fixed ground query")
        parsed = {}
        compiler = CNFCompiler.from_dict(self.compiler.to_dict())
        if query is not None:
            compiler.register(query)
        for pid, item in pending.items():
            ast = validate_ast(item["ast"])
            if pid in self.premises and self.premises[pid] != ast:
                raise LogicError(f"Premise {pid!r} changed", "APPEND_ONLY_VIOLATION")
            compiler.register(ast)
            if pid not in self.premises:
                parsed[pid] = ast
        for symbol in self.symbols:
            arity = compiler.signatures.get(symbol["pred"])
            if arity is not None and arity != symbol["arity"]:
                raise LogicError("Formula disagrees with registered symbol arity")
        previous = self._effective()
        self.premises.update(parsed)
        self.premise_text.update({pid: str(pending[pid].get("text", "")) for pid in parsed})
        self.query_ast = query
        constants = set(self.domain)
        for ast in list(parsed.values()) + ([query] if query is not None else []):
            constants.update(constants_in(ast))
        self.domain = sorted(constants) or ["__cgir_domain_0"]
        effective = self._effective()
        added = [ast for origin, ast in effective.items() if origin not in previous]
        for ast in added + ([query] if query is not None else []):
            compiler.encode(ast)
        self.compiler = compiler
        self.pending_inputs = {}
        if parsed or self.epoch < 0:
            self.epoch += 1
        return added

    def _packet(self, config: EngineConfig, hint: dict[str, bool] | None,
                feedback: list[str]) -> dict[str, Any]:
        ids = self.compiler.atom_ids
        return {"operation": "LLMProve" if self.task == "prove" else "LLMSAT",
                "task": self.task, "epoch": self.epoch,
                "F": [{"pid": pid, "ast": copy.deepcopy(ast)} for pid, ast in self.premises.items()],
                "I": [{"id": row["id"], "ast": copy.deepcopy(row["ast"])} for row in self.I],
                "D": copy.deepcopy(self.symbols), "query": copy.deepcopy(self.query_ast),
                "domain": list(self.domain),
                "atoms": [{"id": str(var), "ast": json.loads(key)} for key, var in ids.items()],
                "hint": {str(ids[key]): value for key, value in hint.items()} if hint is not None else None,
                "hint_fixes_variables": False,
                "max_new_lemmas": config.max_new_lemmas,
                "verification_feedback": feedback[-8:]}

    def _assignment(self, raw: Any) -> dict[str, bool]:
        if not isinstance(raw, dict) or any(type(value) is not bool for value in raw.values()):
            raise LogicError("SAT assignment must map every atom ID to a JSON Boolean")
        by_id = {str(var): key for key, var in self.compiler.atom_ids.items()}
        values: dict[str, bool] = {}
        for supplied, value in raw.items():
            key = by_id.get(str(supplied), supplied)
            if key not in self.compiler.atom_ids:
                raise LogicError(f"SAT assignment contains unknown atom {supplied!r}")
            if key in values and values[key] != value:
                raise LogicError("SAT assignment contains contradictory aliases")
            values[key] = value
        if set(values) != set(self.compiler.atom_ids):
            raise LogicError("SAT assignment must specify every listed semantic atom")
        return values

    def _satisfies(self, values: dict[str, bool], formulas: list[AST] | None = None) -> bool:
        try:
            return all(evaluate_ast(ast, values, self.domain)
                       for ast in (list(self.premises.values()) if formulas is None else formulas))
        except (LogicError, KeyError, TypeError):
            return False

    @staticmethod
    def _limits(config: EngineConfig, metrics: dict[str, Any], deadline: float,
                kind: str) -> dict[str, Any]:
        return {"max_steps": max(0, min(getattr(config, kind + "_max_steps"),
                                          config.max_steps - metrics["steps"])),
                "max_seconds": max(0.0, min(getattr(config, kind + "_max_seconds"),
                                              deadline - time.monotonic())),
                "max_llm_calls": 0, "deterministic_fallback": True}

    async def _verify_claim(self, target: AST | None, config: EngineConfig,
                            metrics: dict[str, Any], deadline: float) -> tuple[str, dict[str, Any] | None]:
        started = time.monotonic()
        metrics["verifier_calls"] += 1
        if target is not None:
            for pid, ast in self.premises.items():
                if ast == target:
                    metrics["verifier_seconds"] += time.monotonic() - started
                    return "verified", {"kind": "premise", "pid": pid, "target": copy.deepcopy(target)}
        if target is not None:
            validate_ast(target, query=True)
        backend = VerifierEngine("sat", config=self._limits(config, metrics, deadline, "verifier"))
        pids = list(self.premises)
        rows = [{"pid": f"f:{i}", "ast": self.premises[pid]} for i, pid in enumerate(pids)]
        if target is not None:
            rows.append({"pid": "negated_claim", "ast": ["not", target]})
        result = await backend.update(rows)
        metrics["verifier_steps"] += result["metrics"]["steps"]
        metrics["steps"] += result["metrics"]["steps"]
        metrics["verifier_deterministic_branches"] += result["metrics"]["deterministic_branches"]
        if result["answer"] == "UNSAT" and backend.verify_certificates()["valid"]:
            certificate = {"kind": "refutation", "target": copy.deepcopy(target),
                           "premise_ids": pids, "backend": backend.to_dict()}
            status = "verified"
        elif result["answer"] == "SAT":
            status, certificate = "rejected", None
        else:
            metrics["verifier_timeouts"] += 1
            status, certificate = "unresolved", None
        metrics["verifier_seconds"] += time.monotonic() - started
        return status, certificate

    async def _check_added(self, added: list[AST], old: dict[str, bool], config: EngineConfig,
                           metrics: dict[str, Any], deadline: float) -> dict[str, bool] | None:
        started = time.monotonic()
        metrics["reuse_check_attempted"] = 1
        metrics["checked_added_formulas"] = len(added)
        new_keys = set(self.compiler.atom_ids) - set(old)
        if not new_keys:
            extension = dict(old) if self._satisfies(old, added) else None
        else:
            rows = [{"pid": f"added:{i}", "ast": ast} for i, ast in enumerate(added)]
            rows.extend({"pid": f"fixed:{i}", "ast": json.loads(key) if value else ["not", json.loads(key)]}
                        for i, (key, value) in enumerate(old.items()))
            backend = VerifierEngine("sat", config=self._limits(config, metrics, deadline, "check_added"))
            result = await backend.update(rows)
            metrics["check_added_steps"] += result["metrics"]["steps"]
            metrics["steps"] += result["metrics"]["steps"]
            extension = None
            if result["answer"] == "SAT":
                model = backend.contexts["base"].model or {}
                extension = {key: model.get(backend.compiler.atom_ids.get(key, -1), False)
                             for key in self.compiler.atom_ids}
                if any(extension[key] != value for key, value in old.items()) or not self._satisfies(extension, added):
                    extension = None
            elif result["answer"] == "UNRESOLVED":
                metrics["check_added_timeouts"] += 1
        metrics["check_added_seconds"] += time.monotonic() - started
        if extension is not None:
            metrics["reuse_check_succeeded"] = 1
        return extension

    async def _lemmas(self, raw: Any, config: EngineConfig, metrics: dict[str, Any],
                      deadline: float, feedback: list[str]) -> None:
        if not isinstance(raw, list):
            metrics["rejected_lemmas"] += 1
            feedback.append("lemmas must be a list of {ast: formula} objects")
            return
        known = {canonical(row["ast"]) for row in self.I}
        for i, row in enumerate(raw):
            if i >= config.max_new_lemmas:
                metrics["rejected_lemmas"] += len(raw) - i
                feedback.append("Too many new lemmas in this response")
                break
            try:
                ast = validate_ast(row.get("ast") if isinstance(row, dict) else row)
                key = canonical(ast)
                if key in known:
                    continue
                if ast[0] != "forall" and any(canonical(atom) not in self.compiler.atom_ids for atom in atoms_in(ast)):
                    raise LogicError("A lemma may only use the supplied semantic atoms")
                status, certificate = await self._verify_claim(ast, config, metrics, deadline)
                if status != "verified":
                    metrics["rejected_lemmas"] += 1
                    feedback.append(f"Lemma {i} was not verified from F alone ({status})")
                    continue
                self.I.append({"id": f"i:{len(self.I) + 1}", "ast": ast,
                               "certificate": certificate, "epoch": self.epoch})
                known.add(key)
                metrics["verified_lemmas_added"] += 1
            except (LogicError, TypeError, ValueError, KeyError) as exc:
                metrics["rejected_lemmas"] += 1
                feedback.append(f"Lemma {i} rejected: {exc}")

    def _set_answer(self, label: str, *, assignment: dict[str, bool] | None = None,
                    certificate: dict[str, Any] | None = None) -> None:
        self.A = {"label": label, "verified": label in {"True", "False", "SAT", "UNSAT"},
                  "assignment": copy.deepcopy(assignment), "certificate": copy.deepcopy(certificate),
                  "epoch": self.epoch}

    async def update(self, premises: list[dict[str, Any]], *, query_ast: AST | None = None,
                     propose: ProposalCallback | None = None,
                     budget: int | dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.monotonic()
        settings = asdict(self.config)
        if isinstance(budget, int):
            settings["max_steps"] = budget
        elif budget is not None:
            settings.update(budget)
        config = EngineConfig.coerce(settings)
        deadline = started + config.max_seconds
        metrics: dict[str, Any] = {key: 0 for key in (
            "steps", "llm_calls", "llm_errors", "answer_reused", "reuse_eligible",
            "reuse_check_attempted", "reuse_check_succeeded", "llm_reasoning_calls",
            "llm_reasoning_calls_avoided", "verified_lemmas_added", "verified_lemmas_total",
            "rejected_lemmas", "verifier_calls", "verifier_steps", "verifier_timeouts",
            "verifier_deterministic_branches", "checked_added_formulas", "check_added_steps",
            "check_added_timeouts", "full_model_checks")}
        metrics.update({"checker_seconds": 0.0, "verifier_seconds": 0.0,
                        "check_added_seconds": 0.0, "assignment_check_seconds": 0.0,
                        "paths": {}, "encoding_seconds": 0.0})
        self.last_diagnostic = "OK"
        try:
            added = self._append(premises, query_ast)
        except (LogicError, TypeError, ValueError, KeyError) as exc:
            self.last_diagnostic = getattr(exc, "code", "INPUT_ERROR")
            return self._result(metrics, started, answer="UNRESOLVED", error=str(exc))
        metrics["encoding_seconds"] = time.monotonic() - started
        previous = copy.deepcopy(self.A)
        reusable_proof = previous["verified"] and (
            self.task == "prove" and previous["label"] in {"True", "False"}
            or self.task == "sat" and previous["label"] == "UNSAT")
        hint = None
        if reusable_proof:
            metrics.update(answer_reused=1, reuse_eligible=1, llm_reasoning_calls_avoided=1)
            metrics["paths"][self.task] = "reuse_proof"
            self.A["epoch"] = self.epoch
            return self._result(metrics, started)
        if self.task == "sat" and previous["verified"] and previous["label"] == "SAT":
            hint = previous["assignment"]
            metrics["reuse_eligible"] = 1
            extension = await self._check_added(added, hint, config, metrics, deadline)
            if extension is not None:
                self._set_answer("SAT", assignment=extension)
                metrics.update(answer_reused=1, llm_reasoning_calls_avoided=1)
                metrics["paths"]["sat"] = "reuse_assignment"
                return self._result(metrics, started)
        metrics["paths"][self.task] = "llm_prove" if self.task == "prove" else "llm_sat_with_hint" if hint is not None else "llm_sat"
        self._set_answer("UNRESOLVED")
        feedback: list[str] = []
        valid_unproved = False
        failure = "NO_LLM_PROPOSAL" if propose is None else "LLM_CALL_BUDGET_EXHAUSTED"
        for _ in range(config.max_llm_calls if propose is not None else 0):
            if time.monotonic() >= deadline or metrics["steps"] >= config.max_steps:
                failure = "BUDGET_EXHAUSTED"
                break
            metrics["llm_calls"] += 1
            metrics["llm_reasoning_calls"] += 1
            try:
                response = propose(self._packet(config, hint, feedback))
                proposal = await response if inspect.isawaitable(response) else response
                if not isinstance(proposal, dict):
                    raise LogicError("Reasoning response must be a JSON object")
                if proposal.get("error"):
                    raise LogicError(str(proposal["error"])[:1000])
                label = {"true": "True", "false": "False", "unknown": "Unknown", "sat": "SAT",
                         "unsat": "UNSAT", "unresolved": "UNRESOLVED"}.get(str(proposal.get("answer", "")).lower())
                allowed = {"True", "False", "Unknown"} if self.task == "prove" else {"SAT", "UNSAT", "UNRESOLVED"}
                if label not in allowed:
                    raise LogicError("Missing or invalid answer label for this operation")
                await self._lemmas(proposal.get("lemmas", []), config, metrics, deadline, feedback)
                if label in {"Unknown", "UNRESOLVED"}:
                    self._set_answer(label)
                    self.last_diagnostic = "NO_PROOF_FOUND" if label == "Unknown" else "LLM_UNRESOLVED"
                    return self._result(metrics, started)
                if label == "SAT":
                    checked = time.monotonic()
                    try:
                        assignment = self._assignment(proposal.get("assignment"))
                        metrics["full_model_checks"] += 1
                        if not self._satisfies(assignment):
                            violated = [pid for pid, ast in self.premises.items()
                                        if not evaluate_ast(ast, assignment, self.domain)][:4]
                            raise LogicError("Proposed SAT assignment violates accumulated F; "
                                             f"check premise IDs {violated}")
                    finally:
                        metrics["assignment_check_seconds"] += time.monotonic() - checked
                    self._set_answer("SAT", assignment=assignment)
                    return self._result(metrics, started)
                target = None if label == "UNSAT" else self.query_ast if label == "True" else ["not", self.query_ast]
                status, certificate = await self._verify_claim(target, config, metrics, deadline)
                if status == "verified":
                    self._set_answer(label, certificate=certificate)
                    return self._result(metrics, started)
                failure = "CLAIM_VERIFICATION_LIMIT" if status == "unresolved" else "ANSWER_CLAIM_REJECTED"
                feedback.append(f"The proposed {label} answer was {status}; no answer certificate was accepted")
                valid_unproved = self.task == "prove" and status == "rejected"
                if status == "unresolved":
                    break
            except (LogicError, ValueError, TypeError, KeyError, asyncio.TimeoutError) as exc:
                metrics["llm_errors"] += 1
                failure = "LLM_RESPONSE_ERROR"
                feedback.append(str(exc)[:1000])
        if valid_unproved and failure == "ANSWER_CLAIM_REJECTED":
            self._set_answer("Unknown")
        self.last_diagnostic = failure
        return self._result(metrics, started)

    def _result(self, metrics: dict[str, Any], started: float, *, answer: str | None = None,
                error: str | None = None) -> dict[str, Any]:
        metrics["verified_lemmas_total"] = len(self.I)
        metrics["checker_seconds"] = metrics["verifier_seconds"] + metrics["check_added_seconds"] + metrics["assignment_check_seconds"]
        metrics["elapsed_seconds"] = time.monotonic() - started
        metrics["stored_formulas"] = len(self.premises)
        metrics["stored_atoms"] = len(self.compiler.atom_ids)
        label = answer or self.answer
        name = "base" if self.task == "sat" else "prove"
        assignment = self.A["assignment"]
        context = {"status": label, "verified": self.A["verified"] and answer is None,
                   "model": {str(self.compiler.atom_ids[key]): value for key, value in assignment.items()} if assignment is not None else None,
                   "proof_id": "answer" if self.A["certificate"] is not None else None,
                   "epoch": self.epoch}
        self.events.append({"epoch": self.epoch, "answer": label, "diagnostic": self.last_diagnostic,
                            "metrics": copy.deepcopy(metrics)})
        result = {"answer": label, "label": label, "answer_verified": context["verified"],
                  "diagnostic": self.last_diagnostic, "epoch": self.epoch,
                  "contexts": {name: context}, "metrics": metrics}
        if error is not None:
            result["error"] = error
        return result

    def _certificate_valid(self, certificate: Any, target: AST | None) -> bool:
        if not isinstance(certificate, dict) or certificate.get("target") != target:
            return False
        if certificate.get("kind") == "premise":
            return target is not None and self.premises.get(certificate.get("pid")) == target
        if certificate.get("kind") != "refutation":
            return False
        pids = certificate.get("premise_ids")
        if not isinstance(pids, list) or len(set(pids)) != len(pids) or any(pid not in self.premises for pid in pids):
            return False
        expected = {f"f:{i}": self.premises[pid] for i, pid in enumerate(pids)}
        if target is not None:
            expected["negated_claim"] = ["not", target]
        backend = VerifierEngine.from_dict(certificate["backend"])
        return (backend.task == "sat" and backend.query_ast is None and backend.premises == expected
                and backend.contexts["base"].result == "UNSAT" and backend.verify_certificates()["valid"])

    def verify_certificates(self) -> dict[str, Any]:
        checks: dict[str, bool] = {}
        try:
            checks["lemmas"] = all(self._certificate_valid(row["certificate"], row["ast"]) for row in self.I)
            label = self.answer
            if label == "SAT":
                values = self.A["assignment"]
                checks["answer"] = (self.task == "sat" and self.A["verified"] and isinstance(values, dict)
                                    and set(values) == set(self.compiler.atom_ids)
                                    and all(type(v) is bool for v in values.values()) and self._satisfies(values))
            elif label in {"True", "False", "UNSAT"}:
                target = None if label == "UNSAT" else self.query_ast if label == "True" else ["not", self.query_ast]
                compatible = self.task == "sat" if label == "UNSAT" else self.task == "prove"
                checks["answer"] = compatible and self.A["verified"] and self._certificate_valid(self.A["certificate"], target)
            else:
                checks["answer"] = (label in {"Unknown", "UNRESOLVED"} and not self.A["verified"]
                                    and self.A["assignment"] is None and self.A["certificate"] is None
                                    and (label != "Unknown" or self.task == "prove"))
        except (LogicError, KeyError, ValueError, TypeError, IndexError, RecursionError):
            checks["malformed"] = False
        return {"valid": all(checks.values()) and not self.pending_inputs, "contexts": checks,
                "answer_verified": bool(checks.get("answer")) and self.A["verified"]}

    def to_dict(self) -> dict[str, Any]:
        answer = copy.deepcopy(self.A)
        if answer["assignment"] is not None:
            answer["assignment"] = {str(self.compiler.atom_ids[key]): value
                                    for key, value in answer["assignment"].items()}
        return copy.deepcopy({"version": STATE_VERSION, "task": self.task,
                              "config": asdict(self.config), "A": answer, "I": self.I, "R": self.R,
                              "compiler": self.compiler.to_dict(), "epoch": self.epoch,
                              "pending_inputs": self.pending_inputs, "last_diagnostic": self.last_diagnostic,
                              "events": self.events})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Engine:
        if data.get("version") != STATE_VERSION:
            raise LogicError("State encoding version does not match", "VERSION_MISMATCH")
        R = data["R"]
        obj = cls(data["task"], R["q"], data["config"])
        obj.compiler = CNFCompiler.from_dict(data["compiler"])
        obj.premises = {pid: validate_ast(ast) for pid, ast in R["F"].items()}
        obj.premise_text = copy.deepcopy(R.get("premise_text", {}))
        obj.domain = list(R["domain"])
        obj.epoch = int(data["epoch"])
        required = set().union(*(constants_in(ast) for ast in obj.premises.values()))
        if obj.query_ast is not None:
            required.update(constants_in(obj.query_ast))
        if obj.premises or obj.epoch >= 0:
            if not obj.domain or len(set(obj.domain)) != len(obj.domain) or not required.issubset(obj.domain):
                raise LogicError("Saved domain is invalid")
        obj.bind_symbols(R["D"])
        obj.A, obj.I = copy.deepcopy(data["A"]), copy.deepcopy(data["I"])
        if obj.A["assignment"] is not None:
            obj.A["assignment"] = obj._assignment(obj.A["assignment"])
        for row in obj.I:
            validate_ast(row["ast"])
        if len({canonical(row["ast"]) for row in obj.I}) != len(obj.I):
            raise LogicError("Duplicate saved lemma")
        obj.pending_inputs = copy.deepcopy(data.get("pending_inputs", {}))
        obj.last_diagnostic = data.get("last_diagnostic", "OK")
        obj.events = copy.deepcopy(data.get("events", []))
        expected = CNFCompiler.from_dict(obj.compiler.to_dict())
        fresh = CNFCompiler()
        for ast in list(obj._effective().values()) + ([obj.query_ast] if obj.query_ast is not None else []):
            expected.register(ast)
            expected.encode(ast)
            fresh.register(ast)
            fresh.encode(ast)
        if (expected.to_dict() != obj.compiler.to_dict()
                or set(fresh.atom_ids) != set(obj.compiler.atom_ids)
                or set(fresh.aux_ids) != set(obj.compiler.aux_ids)
                or fresh.signatures != obj.compiler.signatures):
            raise LogicError("Saved compiler does not cover accumulated formulas")
        checks = obj.verify_certificates()
        if not all(checks["contexts"].values()):
            raise LogicError("Saved tripartite evidence failed certificate verification")
        return obj


TripartiteEngine = Engine
TripartiteConfig = EngineConfig


def verify_certificate(state: Engine | dict[str, Any]) -> bool:
    try:
        engine = state if isinstance(state, Engine) else Engine.from_dict(state)
        return bool(engine.verify_certificates()["valid"])
    except (LogicError, KeyError, TypeError, ValueError, IndexError, RecursionError):
        return False
