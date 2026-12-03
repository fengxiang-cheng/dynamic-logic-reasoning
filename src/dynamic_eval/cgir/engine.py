from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, fields
from typing import Any

from .logic import (
    AST, CNFCompiler, ClauseDB, LogicError, SearchState, canonical,
    combine_results, constants_in, substitute, validate_ast,
)

STATE_VERSION = "cgir-cnf-v1"


@dataclass
class EngineConfig:
    max_steps: int = 100_000
    max_llm_calls: int = 64
    max_seconds: float = 30.0
    max_memory_tokens: int = 2048
    max_records: int = 32
    deterministic_fallback: bool = True

    def __post_init__(self) -> None:
        if any(getattr(self, key) < 0 for key in ("max_steps", "max_llm_calls", "max_seconds")):
            raise ValueError("Search budgets must be nonnegative")
        if self.max_memory_tokens < 128 or self.max_records < 1:
            raise ValueError("Memory budget must allow at least one useful record")

    @classmethod
    def coerce(cls, value: EngineConfig | dict[str, Any] | None) -> EngineConfig:
        if isinstance(value, cls):
            return copy.copy(value)
        if value is None:
            return cls()
        allowed = {field.name for field in fields(cls)}
        unknown = set(value) - allowed
        if unknown:
            raise ValueError(f"Unknown CGIR config fields: {sorted(unknown)}")
        return cls(**value)


class Context:
    def __init__(self, name: str, assumption: AST | None) -> None:
        self.name = name
        self.assumption = copy.deepcopy(assumption)
        self.db = ClauseDB(name)
        self.search = SearchState(self.db)
        self.source_formulas: dict[str, AST] = {}
        self.result = "UNRESOLVED"
        self.model: dict[int, bool] | None = None
        self.proof_id: str | None = None
        self.epoch = -1

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "assumption": self.assumption, "db": self.db.to_dict(),
                "search": self.search.to_dict(), "source_formulas": self.source_formulas,
                "result": self.result, "model": {str(k): v for k, v in self.model.items()} if self.model is not None else None,
                "proof_id": self.proof_id, "epoch": self.epoch}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Context:
        obj = cls(data["name"], data["assumption"])
        obj.db = ClauseDB.from_dict(data["db"])
        if obj.db.context_id != obj.name:
            raise LogicError("Serialized clause database has the wrong context")
        obj.search = SearchState.from_dict(data["search"], obj.db)
        obj.source_formulas = copy.deepcopy(data["source_formulas"])
        obj.result = data["result"]
        obj.model = {int(k): bool(v) for k, v in data["model"].items()} if data["model"] is not None else None
        obj.proof_id = data["proof_id"]
        obj.epoch = int(data["epoch"])
        return obj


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
        self.premises: dict[str, AST] = {}
        self.premise_text: dict[str, str] = {}
        self.domain: list[str] = []
        self.contexts: dict[str, Context] = {}
        self.epoch = -1
        self.events: list[dict[str, Any]] = []
        self.pending_inputs: dict[str, dict[str, Any]] = {}
        self.last_diagnostic = "OK"
        self.answer = "UNRESOLVED"

    def _create_contexts(self) -> None:
        if self.contexts:
            return
        if self.task == "prove":
            if self.query_ast is None:
                raise LogicError("A proving task requires a fixed ground query")
            self.contexts = {"plus": Context("plus", self.query_ast),
                             "minus": Context("minus", ["not", self.query_ast])}
        else:
            self.contexts = {"base": Context("base", None)}

    def _expected_sources(self, context: Context) -> dict[str, AST]:
        sources: dict[str, AST] = {}
        if context.assumption is not None:
            sources[canonical(["query", context.name])] = context.assumption
        for pid, ast in self.premises.items():
            if ast[0] == "forall":
                for constant in self.domain:
                    sources[canonical(["premise", pid, constant])] = substitute(ast[2], ast[1], constant)
            else:
                sources[canonical(["premise", pid])] = ast
        return sources

    def _append_sources(self, context: Context, *, new_epoch: bool) -> list[str]:
        if new_epoch:
            context.search.backtrack(0)
        new_cids: list[str] = []
        for origin, ast in self._expected_sources(context).items():
            if origin in context.source_formulas:
                if context.source_formulas[origin] != ast:
                    raise LogicError("An existing source formula changed", "APPEND_ONLY_VIOLATION")
                continue
            context.source_formulas[origin] = copy.deepcopy(ast)
            for clause in self.compiler.encode(ast):
                cid = context.db.add(clause, origin=origin)
                if cid is not None:
                    new_cids.append(cid)
                    context.search.enqueue_clause(cid)
        return list(dict.fromkeys(new_cids))

    def _source_model_valid(self, context: Context, model: dict[int, bool]) -> bool:
        if not context.search.model_satisfies(model):
            return False
        try:
            return all(self.compiler.evaluate(ast, model, self.domain) for ast in self.premises.values()) and (
                context.assumption is None or self.compiler.evaluate(context.assumption, model, self.domain))
        except LogicError:
            return False


    async def update(self, premises: list[dict[str, Any]], *, query_ast: AST | None = None,
                     budget: int | dict[str, Any] | None = None) -> dict[str, Any]:
        started = time.monotonic()
        config_data = asdict(self.config)
        if isinstance(budget, int):
            config_data["max_steps"] = budget
        elif budget is not None:
            config_data.update(budget)
        config = EngineConfig.coerce(config_data)
        metrics: dict[str, Any] = {"steps": 0, "llm_calls": 0, "llm_errors": 0,
                                  "deterministic_branches": 0, "llm_branches": 0,
                                  "llm_resolutions": 0, "llm_models": 0, "new_clauses": 0,
                                  "learned_clauses": 0, "reused_clauses": 0,
                                  "checked_new_clauses": 0, "full_model_checks": 0,
                                  "paths": {}, "encoding_seconds": 0.0, "search_seconds": 0.0}
        incoming = copy.deepcopy(self.pending_inputs)
        try:
            if query_ast is not None:
                candidate_query = validate_ast(query_ast, query=True)
                if self.query_ast is not None and candidate_query != self.query_ast:
                    raise LogicError("A query cannot change inside a saved state", "APPEND_ONLY_VIOLATION")
                self.query_ast = candidate_query
            if self.task == "prove" and self.query_ast is None:
                raise LogicError("Proving requires query_ast")
            for item in premises:
                if not isinstance(item, dict) or not isinstance(item.get("pid"), str) or not item["pid"] or "ast" not in item:
                    raise LogicError("Each premise requires a nonempty pid and ast")
                incoming[item["pid"]] = copy.deepcopy(item)
            parsed: dict[str, AST] = {}
            trial_compiler = CNFCompiler.from_dict(self.compiler.to_dict())
            if self.query_ast is not None:
                trial_compiler.register(self.query_ast)
            for pid, item in incoming.items():
                ast = validate_ast(item["ast"])
                if pid in self.premises and self.premises[pid] != ast:
                    raise LogicError(f"Premise {pid!r} changed", "APPEND_ONLY_VIOLATION")
                trial_compiler.register(ast)
                if pid not in self.premises:
                    parsed[pid] = ast
        except LogicError as exc:
            self.pending_inputs = incoming
            self.last_diagnostic = exc.code
            self.answer = "UNRESOLVED"
            self.events.append({"epoch": self.epoch + 1, "kind": "input_rejected", "code": exc.code, "error": str(exc)})
            return self._result(metrics, started, error=str(exc))
        self.pending_inputs = {}
        self.compiler = trial_compiler
        self._create_contexts()
        new_epoch = bool(parsed) or self.epoch < 0
        if new_epoch:
            self.epoch += 1
        for pid, ast in parsed.items():
            self.premises[pid] = ast
            self.premise_text[pid] = str(incoming[pid].get("text", ""))
        known_constants = set(self.domain)
        for ast in list(parsed.values()) + ([self.query_ast] if self.query_ast is not None else []):
            known_constants.update(constants_in(ast))
        self.domain = sorted(known_constants) or ["__cgir_domain_0"]
        new_cids = {name: self._append_sources(context, new_epoch=new_epoch)
                    for name, context in self.contexts.items()}
        metrics["new_clauses"] = sum(len(cids) for cids in new_cids.values())
        metrics["encoding_seconds"] = time.monotonic() - started
        learned_before = sum(sum(clause.parents is not None for clause in context.db.clauses.values()) for context in self.contexts.values())
        initial_steps = {name: context.search.steps for name, context in self.contexts.items()}
        deadline = started + config.max_seconds
        self.last_diagnostic = "OK"

        def used_steps() -> int:
            return sum(context.search.steps - initial_steps[name] for name, context in self.contexts.items())

        def exhausted() -> bool:
            return used_steps() >= config.max_steps or time.monotonic() >= deadline

        for name, context in self.contexts.items():
            if context.result == "UNSAT":
                metrics["paths"][name] = "preserve_unsat"
                context.epoch = self.epoch
                continue
            if context.result == "SAT" and context.model is not None:
                old_model = context.model
                candidate = self.compiler.complete_model(old_model)
                old_unchanged = all(candidate.get(var) == value for var, value in old_model.items())
                metrics["checked_new_clauses"] += len(new_cids[name])
                if old_unchanged and context.search.model_satisfies(candidate, new_cids[name]):
                    context.model = candidate
                    context.epoch = self.epoch
                    metrics["paths"][name] = "reuse_model"
                    continue
                metrics["paths"][name] = "repair_model"
            else:
                metrics["paths"][name] = "resume_search" if context.search.trail else "initial_search"
            context.result = "UNRESOLVED"
            context.proof_id = None
            metrics["reused_clauses"] += sum(clause.parents is not None for clause in context.db.clauses.values())
            while not exhausted():
                search = context.search
                if search.queue:
                    conflict = search.propagate_one()
                    if conflict is not None:
                        proof = search.analyze(conflict)
                        if proof is not None:
                            context.result, context.proof_id, context.model = "UNSAT", proof, None
                            break
                    continue
                var = search.choose_branch()
                if var is None:
                    model = self.compiler.complete_model(search.values)
                    metrics["full_model_checks"] += 1
                    if not self._source_model_valid(context, model):
                        raise LogicError("Internal invariant failure: completed CNF model failed source validation")
                    context.result, context.model = "SAT", model
                    break
                if not config.deterministic_fallback:
                    self.last_diagnostic = "NO_VALID_PROPOSAL"
                    break
                if exhausted():
                    break
                search.branch(var, search.phase.get(var, False))
                metrics["deterministic_branches"] += 1
            context.epoch = self.epoch
            if context.result == "UNRESOLVED" and self.last_diagnostic == "OK":
                self.last_diagnostic = "BUDGET_EXHAUSTED"
        self.answer = self.contexts["base"].result if self.task == "sat" else combine_results(
            self.contexts["plus"].result, self.contexts["minus"].result)
        metrics["steps"] = used_steps()
        metrics["learned_clauses"] = sum(sum(clause.parents is not None for clause in context.db.clauses.values()) for context in self.contexts.values()) - learned_before
        metrics["search_seconds"] = time.monotonic() - started - metrics["encoding_seconds"]
        self.events.append({"epoch": self.epoch, "kind": "update", "new_pids": list(parsed),
                            "answer": self.answer, "diagnostic": self.last_diagnostic, "metrics": copy.deepcopy(metrics)})
        return self._result(metrics, started)

    def _result(self, metrics: dict[str, Any], started: float, error: str | None = None) -> dict[str, Any]:
        metrics["elapsed_seconds"] = time.monotonic() - started
        metrics["stored_clauses"] = sum(len(context.db.clauses) for context in self.contexts.values())
        result: dict[str, Any] = {"answer": self.answer, "label": self.answer,
                                  "diagnostic": self.last_diagnostic, "epoch": self.epoch,
                                  "contexts": {name: {"status": context.result,
                                                       "model": {str(k): v for k, v in context.model.items()} if context.model is not None else None,
                                                       "proof_id": context.proof_id, "epoch": context.epoch}
                                               for name, context in self.contexts.items()}, "metrics": metrics}
        if error is not None:
            result["error"] = error
        return result

    def verify_certificates(self) -> dict[str, Any]:
        checks: dict[str, bool] = {}
        for name, context in self.contexts.items():
            compiler = CNFCompiler.from_dict(self.compiler.to_dict())
            expected = self._expected_sources(context)
            sources = {origin: compiler.encode(ast) for origin, ast in expected.items()}
            valid = expected == context.source_formulas and compiler.to_dict() == self.compiler.to_dict()
            valid = valid and context.db.verify(sources)
            if context.result == "UNSAT":
                valid = valid and context.proof_id is not None and context.db.verify(sources, context.proof_id)
            elif context.result == "SAT":
                valid = valid and context.model is not None and self._source_model_valid(context, context.model)
            checks[name] = bool(valid)
        return {"valid": bool(checks) and all(checks.values()) and not self.pending_inputs, "contexts": checks}

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy({"version": STATE_VERSION, "task": self.task, "query_ast": self.query_ast,
                              "config": asdict(self.config), "compiler": self.compiler.to_dict(),
                              "premises": self.premises, "premise_text": self.premise_text,
                              "domain": self.domain, "contexts": {name: context.to_dict() for name, context in self.contexts.items()},
                              "epoch": self.epoch, "events": self.events, "pending_inputs": self.pending_inputs,
                              "last_diagnostic": self.last_diagnostic, "answer": self.answer})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Engine:
        if data.get("version") != STATE_VERSION:
            raise LogicError("State encoding version does not match", "VERSION_MISMATCH")
        obj = cls(data["task"], data["query_ast"], data["config"])
        obj.compiler = CNFCompiler.from_dict(data["compiler"])
        obj.premises = {pid: validate_ast(ast) for pid, ast in data["premises"].items()}
        obj.premise_text = copy.deepcopy(data.get("premise_text", {}))
        obj.domain = list(data["domain"])
        obj.contexts = {name: Context.from_dict(context) for name, context in data["contexts"].items()}
        expected_assumptions = {"base": None} if obj.task == "sat" else {"plus": obj.query_ast, "minus": ["not", obj.query_ast]}
        if obj.contexts and (set(obj.contexts) != set(expected_assumptions) or any(context.assumption != expected_assumptions[name] for name, context in obj.contexts.items())):
            raise LogicError("Serialized query assumptions do not match this task")
        obj.epoch = int(data["epoch"])
        obj.events = copy.deepcopy(data.get("events", []))
        obj.pending_inputs = copy.deepcopy(data.get("pending_inputs", {}))
        obj.last_diagnostic = data.get("last_diagnostic", "OK")
        obj.answer = data.get("answer", "UNRESOLVED")
        if obj.contexts:
            required_constants = set().union(*(constants_in(ast) for ast in obj.premises.values()))
            if obj.query_ast is not None:
                required_constants.update(constants_in(obj.query_ast))
            if not obj.domain or len(set(obj.domain)) != len(obj.domain) or not required_constants.issubset(obj.domain):
                raise LogicError("Serialized domain omits a named constant")
            checks = obj.verify_certificates()
            if not all(checks["contexts"].values()):
                raise LogicError("Serialized evidence failed certificate verification")
            for context in obj.contexts.values():
                preceding: dict[int, bool] = {}
                level = 0
                for item in context.search.trail:
                    lit, item_level, reason = item["literal"], item["level"], item["reason"]
                    if item_level < level or item_level > level + 1:
                        raise LogicError("Serialized trail has inconsistent decision levels")
                    if reason is None:
                        if item_level != level + 1:
                            raise LogicError("Serialized root assignment is an unsupported decision")
                        level = item_level
                    else:
                        clause = context.db.clauses[reason].literals
                        if item_level != level or lit not in clause or any(
                            abs(other) not in preceding or preceding[abs(other)] == (other > 0)
                            for other in clause if other != lit
                        ):
                            raise LogicError("Serialized propagation reason was not unit")
                    preceding[abs(lit)] = lit > 0
                if level != context.search.level:
                    raise LogicError("Serialized current level differs from its trail")
        return obj
