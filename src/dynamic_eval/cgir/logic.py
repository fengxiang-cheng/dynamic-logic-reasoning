from __future__ import annotations

import copy
import json
from collections import Counter, deque
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

AST = list[Any]


class LogicError(ValueError):
    def __init__(self, message: str, code: str = "PARSE_ERROR") -> None:
        super().__init__(message)
        self.code = code


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def validate_ast(ast: AST, *, query: bool = False) -> AST:
    def visit(node: Any, bound: str | None = None, root: bool = False) -> None:
        if not isinstance(node, list) or not node or not isinstance(node[0], str):
            raise LogicError("Each formula must be a nonempty JSON list")
        op = node[0]
        if op in {"true", "false"}:
            if len(node) != 1:
                raise LogicError(f"{op} takes no arguments")
        elif op == "atom":
            if len(node) != 3 or not isinstance(node[1], str) or not node[1] or not isinstance(node[2], list):
                raise LogicError("atom must be ['atom', predicate, [arguments]]")
            if node[1] in {"=", "!=", "eq", "equals"}:
                raise LogicError("Equality is not implemented", "OUT_OF_FRAGMENT")
            if any(not isinstance(arg, str) or not arg for arg in node[2]):
                raise LogicError("Function terms are not implemented", "OUT_OF_FRAGMENT")
            if bound is not None and len(node[2]) != 1:
                raise LogicError("Quantified rules must use unary predicates", "OUT_OF_FRAGMENT")
        elif op == "not":
            if len(node) != 2:
                raise LogicError("not takes one formula")
            visit(node[1], bound)
        elif op in {"and", "or"}:
            for child in node[1:]:
                visit(child, bound)
        elif op in {"implies", "xor", "iff"}:
            if len(node) != 3:
                raise LogicError(f"{op} takes two formulas")
            visit(node[1], bound)
            visit(node[2], bound)
        elif op == "forall":
            if len(node) != 3 or not isinstance(node[1], str) or not node[1]:
                raise LogicError("forall must be ['forall', variable, body]")
            if not root or bound is not None or query:
                raise LogicError("Only one outer forall is supported; queries must be ground", "OUT_OF_FRAGMENT")
            visit(node[2], node[1])
        elif op in {"exists", "function", "eq", "equals"}:
            raise LogicError(f"{op} is outside the implemented fragment", "OUT_OF_FRAGMENT")
        else:
            raise LogicError(f"Unknown formula operator: {op}")
    visit(ast, root=True)
    return copy.deepcopy(ast)


def constants_in(ast: AST, bound: frozenset[str] = frozenset()) -> set[str]:
    if ast[0] == "atom":
        return set(ast[2]) - bound
    if ast[0] == "forall":
        return constants_in(ast[2], bound | {ast[1]})
    return set().union(*(constants_in(child, bound) for child in ast[1:] if isinstance(child, list)))


def atoms_in(ast: AST) -> Iterable[AST]:
    if ast[0] == "atom":
        yield ast
    elif ast[0] == "forall":
        yield from atoms_in(ast[2])
    else:
        for child in ast[1:]:
            if isinstance(child, list):
                yield from atoms_in(child)


def substitute(ast: AST, variable: str, constant: str) -> AST:
    if ast[0] == "atom":
        return ["atom", ast[1], [constant if arg == variable else arg for arg in ast[2]]]
    return [ast[0], *(substitute(child, variable, constant) if isinstance(child, list) else child for child in ast[1:])]


def evaluate_ast(ast: AST, atom_values: Mapping[str, bool], domain: Iterable[str] = ()) -> bool:
    op = ast[0]
    if op == "atom":
        key = canonical(ast)
        if key not in atom_values:
            raise LogicError(f"Model lacks atom {key}")
        return bool(atom_values[key])
    if op == "true":
        return True
    if op == "false":
        return False
    if op == "forall":
        elements = list(domain)
        if not elements:
            raise LogicError("FOL domains must be nonempty")
        return all(evaluate_ast(substitute(ast[2], ast[1], c), atom_values, elements) for c in elements)
    values = [evaluate_ast(child, atom_values, domain) for child in ast[1:]]
    if op == "not":
        return not values[0]
    if op == "and":
        return all(values)
    if op == "or":
        return any(values)
    if op == "implies":
        return not values[0] or values[1]
    if op == "xor":
        return values[0] != values[1]
    if op == "iff":
        return values[0] == values[1]
    raise LogicError(f"Cannot evaluate operator {op}", "OUT_OF_FRAGMENT")


def normalize_clause(literals: Iterable[int]) -> tuple[int, ...] | None:
    values = set(literals)
    if any(type(lit) is not int or lit == 0 for lit in values):
        raise LogicError("CNF literals must be nonzero integers")
    if any(-lit in values for lit in values):
        return None
    return tuple(sorted(values, key=lambda lit: (abs(lit), lit < 0)))


def resolve_clauses(left: Iterable[int], right: Iterable[int], pivot: int) -> tuple[int, ...] | None:
    if type(pivot) is not int or pivot <= 0:
        raise LogicError("Resolution pivot must be a positive variable ID")
    a, b = set(left), set(right)
    if pivot in a and -pivot in b:
        a.remove(pivot)
        b.remove(-pivot)
    elif -pivot in a and pivot in b:
        a.remove(-pivot)
        b.remove(pivot)
    else:
        raise LogicError("Parents do not have complementary pivot literals")
    return normalize_clause(a | b)


class CNFCompiler:
    def __init__(self) -> None:
        self.atom_ids: dict[str, int] = {}
        self.aux_ids: dict[str, int] = {}
        self.next_var = 1
        self.signatures: dict[str, int] = {}

    def register(self, ast: AST) -> None:
        for atom in atoms_in(ast):
            pred, arity = atom[1], len(atom[2])
            if pred in self.signatures and self.signatures[pred] != arity:
                raise LogicError(f"Predicate {pred!r} changed arity")
            self.signatures[pred] = arity

    def _id(self, table: dict[str, int], key: str) -> int:
        if key not in table:
            table[key] = self.next_var
            self.next_var += 1
        return table[key]

    def encode(self, ast: AST) -> list[tuple[int, ...]]:
        clauses: list[tuple[int, ...]] = []
        def add(*lits: int) -> None:
            clause = normalize_clause(lits)
            if clause is not None:
                clauses.append(clause)

        def visit(node: AST) -> int:
            op = node[0]
            if op == "atom":
                return self._id(self.atom_ids, canonical(node))
            if op == "not":
                return -visit(node[1])
            if op == "forall":
                raise LogicError("Quantifiers must be instantiated before CNF encoding")
            literals = [visit(child) for child in node[1:]]
            v = self._id(self.aux_ids, canonical(node))
            if op == "true" or (op == "and" and not literals):
                add(v)
            elif op == "false" or (op == "or" and not literals):
                add(-v)
            elif op == "and":
                for lit in literals:
                    add(-v, lit)
                add(v, *(-lit for lit in literals))
            elif op == "or":
                for lit in literals:
                    add(v, -lit)
                add(-v, *literals)
            elif op == "implies":
                a, b = literals
                add(v, a)
                add(v, -b)
                add(-v, -a, b)
            elif op in {"xor", "iff"}:
                a, b = literals
                target = v if op == "xor" else -v
                add(-target, a, b)
                add(-target, -a, -b)
                add(target, -a, b)
                add(target, a, -b)
            else:
                raise LogicError(f"Unsupported CNF operator {op}", "OUT_OF_FRAGMENT")
            return v
        add(visit(ast))
        return list(dict.fromkeys(clauses))

    def complete_model(self, values: Mapping[int, bool]) -> dict[int, bool]:
        result = {int(var): bool(value) for var, value in values.items()}
        for var in self.atom_ids.values():
            result.setdefault(var, False)
        atom_values = {key: result[var] for key, var in self.atom_ids.items()}
        for key, var in self.aux_ids.items():
            result[var] = evaluate_ast(json.loads(key), atom_values)
        return result

    def evaluate(self, ast: AST, model: Mapping[int, bool], domain: Iterable[str]) -> bool:
        values = {key: bool(model[var]) for key, var in self.atom_ids.items() if var in model}
        return evaluate_ast(ast, values, domain)

    def to_dict(self) -> dict[str, Any]:
        return {"atom_ids": self.atom_ids.copy(), "aux_ids": self.aux_ids.copy(),
                "next_var": self.next_var, "signatures": self.signatures.copy()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CNFCompiler:
        obj = cls()
        obj.atom_ids = {str(k): int(v) for k, v in data["atom_ids"].items()}
        obj.aux_ids = {str(k): int(v) for k, v in data["aux_ids"].items()}
        obj.signatures = {str(k): int(v) for k, v in data["signatures"].items()}
        ids = [*obj.atom_ids.values(), *obj.aux_ids.values()]
        obj.next_var = int(data["next_var"])
        if len(set(ids)) != len(ids) or any(v <= 0 for v in ids) or obj.next_var <= max(ids, default=0):
            raise LogicError("Invalid serialized compiler IDs")
        return obj


@dataclass
class Clause:
    cid: str
    literals: tuple[int, ...]
    origin: str | None = None
    parents: tuple[str, str] | None = None
    pivot: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"cid": self.cid, "literals": list(self.literals), "origin": self.origin,
                "parents": list(self.parents) if self.parents else None, "pivot": self.pivot}


class ClauseDB:
    def __init__(self, context_id: str) -> None:
        self.context_id = context_id
        self.clauses: dict[str, Clause] = {}
        self.by_literals: dict[tuple[int, ...], str] = {}
        self.occ: dict[int, set[str]] = {}
        self.children: dict[str, set[str]] = {}
        self.counter = 0

    def add(self, literals: Iterable[int], *, origin: str | None = None,
            parents: tuple[str, str] | None = None, pivot: int | None = None) -> str | None:
        normalized = normalize_clause(literals)
        if normalized is None:
            return None
        if parents is not None:
            if origin is not None or len(parents) != 2 or any(parent not in self.clauses for parent in parents):
                raise LogicError("Resolution parents must belong to this context")
            expected = resolve_clauses(self.clauses[parents[0]].literals, self.clauses[parents[1]].literals, pivot or 0)
            if expected != normalized:
                raise LogicError("Invalid resolution conclusion")
        elif origin is None:
            raise LogicError("A clause needs a source origin or a checked derivation")
        if normalized in self.by_literals:
            return self.by_literals[normalized]
        self.counter += 1
        cid = f"{self.context_id}:c{self.counter}"
        self.clauses[cid] = Clause(cid, normalized, origin, parents, pivot)
        self.by_literals[normalized] = cid
        for lit in normalized:
            self.occ.setdefault(lit, set()).add(cid)
        for parent in parents or ():
            self.children.setdefault(parent, set()).add(cid)
        return cid

    def resolve(self, a: str, b: str, pivot: int) -> str | None:
        if a not in self.clauses or b not in self.clauses:
            raise LogicError("Unknown or foreign-scope parent clause")
        result = resolve_clauses(self.clauses[a].literals, self.clauses[b].literals, pivot)
        if result is None:
            return None
        return self.add(result, parents=(a, b), pivot=pivot)

    def verify(self, source_clauses: Mapping[str, Iterable[Iterable[int]]], root: str | None = None) -> bool:
        allowed = {origin: {tuple(clause) for clause in clauses} for origin, clauses in source_clauses.items()}
        checked: set[str] = set()
        visiting: set[str] = set()
        def check(cid: str) -> bool:
            if cid in checked:
                return True
            if cid in visiting or cid not in self.clauses or not cid.startswith(self.context_id + ":c"):
                return False
            visiting.add(cid)
            node = self.clauses[cid]
            if node.parents:
                valid = node.origin is None and all(check(parent) for parent in node.parents)
                try:
                    valid = valid and resolve_clauses(self.clauses[node.parents[0]].literals,
                                                     self.clauses[node.parents[1]].literals, node.pivot or 0) == node.literals
                except (LogicError, KeyError):
                    valid = False
            else:
                valid = node.origin in allowed and node.literals in allowed[node.origin]
            visiting.remove(cid)
            if valid:
                checked.add(cid)
            return valid
        if root is not None:
            return root in self.clauses and self.clauses[root].literals == () and check(root)
        return all(check(cid) for cid in self.clauses)

    def to_dict(self) -> dict[str, Any]:
        return {"context_id": self.context_id, "counter": self.counter,
                "clauses": [clause.to_dict() for clause in self.clauses.values()]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClauseDB:
        db = cls(data["context_id"])
        for raw in data["clauses"]:
            node = Clause(raw["cid"], tuple(raw["literals"]), raw.get("origin"),
                          tuple(raw["parents"]) if raw.get("parents") else None, raw.get("pivot"))
            if normalize_clause(node.literals) != node.literals or node.cid in db.clauses:
                raise LogicError("Malformed serialized clause")
            db.clauses[node.cid] = node
            db.by_literals[node.literals] = node.cid
            for lit in node.literals:
                db.occ.setdefault(lit, set()).add(node.cid)
            for parent in node.parents or ():
                db.children.setdefault(parent, set()).add(node.cid)
        db.counter = int(data["counter"])
        return db


class SearchState:
    def __init__(self, db: ClauseDB) -> None:
        self.db = db
        self.trail: list[dict[str, Any]] = []
        self.values: dict[int, bool] = {}
        self.levels: dict[int, int] = {}
        self.reasons: dict[int, str | None] = {}
        self.level = 0
        self.phase: dict[int, bool] = {}
        self.queue: deque[str] = deque(db.clauses)
        self.queued: set[str] = set(db.clauses)
        self.steps = 0

    def enqueue_clause(self, cid: str) -> None:
        if cid not in self.queued:
            self.queue.append(cid)
            self.queued.add(cid)

    def rescan(self) -> None:
        self.queue = deque(self.db.clauses)
        self.queued = set(self.db.clauses)

    def assign(self, literal: int, reason: str | None) -> None:
        var, value = abs(literal), literal > 0
        if var in self.values:
            if self.values[var] != value:
                raise LogicError("Attempt to assign opposite values without conflict analysis")
            return
        self.values[var] = value
        self.levels[var] = self.level
        self.reasons[var] = reason
        self.phase[var] = value
        self.trail.append({"literal": literal, "level": self.level, "reason": reason})
        for cid in sorted(self.db.occ.get(-literal, ())):
            self.enqueue_clause(cid)

    def backtrack(self, target: int) -> None:
        while self.trail and self.trail[-1]["level"] > target:
            item = self.trail.pop()
            var = abs(item["literal"])
            del self.values[var], self.levels[var], self.reasons[var]
        self.level = target
        self.rescan()

    def clause_state(self, cid: str) -> tuple[bool, list[int]]:
        unassigned = []
        for lit in self.db.clauses[cid].literals:
            var = abs(lit)
            if var not in self.values:
                unassigned.append(lit)
            elif self.values[var] == (lit > 0):
                return True, []
        return False, unassigned

    def propagate_one(self) -> str | None:
        cid = self.queue.popleft()
        self.queued.remove(cid)
        self.steps += 1
        satisfied, free = self.clause_state(cid)
        if not satisfied:
            if not free:
                return cid
            if len(free) == 1:
                self.assign(free[0], cid)
        return None

    def analyze(self, conflict: str) -> str | None:
        cid = conflict
        literals = self.db.clauses[cid].literals
        if any(abs(lit) not in self.values or self.values[abs(lit)] == (lit > 0) for lit in literals):
            raise LogicError("Conflict clause is not falsified by this trail")
        actual_level = max((self.levels[abs(lit)] for lit in literals), default=0)
        if actual_level < self.level:
            self.backtrack(actual_level)
        if actual_level == 0:
            while self.db.clauses[cid].literals:
                members = set(self.db.clauses[cid].literals)
                item = next(entry for entry in reversed(self.trail) if -entry["literal"] in members)
                if item["reason"] is None:
                    raise LogicError("A speculative decision leaked into root proof")
                cid = self.db.resolve(cid, item["reason"], abs(item["literal"]))
                if cid is None:
                    raise LogicError("Unexpected tautological conflict resolvent")
                self.steps += 1
            return cid
        while sum(self.levels[abs(lit)] == actual_level for lit in self.db.clauses[cid].literals) > 1:
            members = set(self.db.clauses[cid].literals)
            item = next(entry for entry in reversed(self.trail)
                        if entry["level"] == actual_level and -entry["literal"] in members and entry["reason"] is not None)
            cid = self.db.resolve(cid, item["reason"], abs(item["literal"]))
            if cid is None:
                raise LogicError("Unexpected tautological conflict resolvent")
            self.steps += 1
        learned = self.db.clauses[cid].literals
        asserting = next(lit for lit in learned if self.levels[abs(lit)] == actual_level)
        target = max((self.levels[abs(lit)] for lit in learned if lit != asserting), default=0)
        self.backtrack(target)
        self.assign(asserting, cid)
        return None

    def choose_branch(self) -> int | None:
        counts: Counter[int] = Counter()
        for cid in self.db.clauses:
            satisfied, free = self.clause_state(cid)
            if not satisfied:
                counts.update(abs(lit) for lit in free)
        if not counts:
            return None
        return min(counts, key=lambda var: (-counts[var], var))

    def branch(self, var: int, value: bool) -> None:
        if type(var) is not int or var <= 0 or var in self.values or var not in {abs(lit) for lit in self.db.occ}:
            raise LogicError("Branch variable must be an unassigned variable in this context")
        if type(value) is not bool:
            raise LogicError("Branch value must be a JSON boolean")
        self.level += 1
        self.assign(var if value else -var, None)
        self.steps += 1

    def model_satisfies(self, model: Mapping[int, bool], cids: Iterable[str] | None = None) -> bool:
        return all(any(abs(lit) in model and model[abs(lit)] == (lit > 0) for lit in self.db.clauses[cid].literals)
                   for cid in (self.db.clauses if cids is None else cids))

    def to_dict(self) -> dict[str, Any]:
        return {"trail": copy.deepcopy(self.trail), "level": self.level,
                "phase": {str(k): v for k, v in self.phase.items()}, "queue": list(self.queue), "steps": self.steps}

    @classmethod
    def from_dict(cls, data: dict[str, Any], db: ClauseDB) -> SearchState:
        state = cls(db)
        state.trail = copy.deepcopy(data["trail"])
        state.level = int(data["level"])
        for item in state.trail:
            lit = int(item["literal"])
            var = abs(lit)
            if var in state.values or item["level"] > state.level or (item["reason"] is not None and item["reason"] not in db.clauses):
                raise LogicError("Invalid serialized trail")
            state.values[var] = lit > 0
            state.levels[var] = int(item["level"])
            state.reasons[var] = item["reason"]
        state.phase = {int(k): bool(v) for k, v in data["phase"].items()}
        state.queue = deque(data["queue"])
        state.queued = set(state.queue)
        if any(cid not in db.clauses for cid in state.queue):
            raise LogicError("Invalid pending propagation clause")
        state.steps = int(data.get("steps", 0))
        return state


def combine_results(plus: str, minus: str) -> str:
    return {("SAT", "UNSAT"): "True", ("UNSAT", "SAT"): "False",
            ("SAT", "SAT"): "Unknown", ("UNSAT", "UNSAT"): "Inconsistent"}.get((plus, minus), "UNRESOLVED")
