from __future__ import annotations

from collections import Counter
import json
import math
import re
from typing import Any, Mapping


_READABLE_LITERAL = re.compile(
    r"\s*(¬?)\s*x\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*"
)
_CANONICAL_VARIABLE = re.compile(r"x_(0|[1-9]\d*)_(0|[1-9]\d*)_(0|[1-9]\d*)")
_PUBLIC_MAPPING = re.compile(r"x\s*\(\s*i\s*,\s*j\s*,\s*k\s*\)")


def _source_mapping(reference: Mapping[str, Any]) -> tuple[list[int], list[list[int]]]:
    dims = reference.get("dims")
    if (not isinstance(dims, list) or len(dims) != 3
            or any(type(d) is not int or d <= 0 for d in dims)):
        raise ValueError("INVALID_REFERENCE_DIMENSIONS")
    n = math.prod(dims)
    if type(reference.get("num_vars")) is not int or reference["num_vars"] != n:
        raise ValueError("INVALID_REFERENCE_VARIABLE_COUNT")
    clauses = reference.get("clauses")
    if (not isinstance(clauses, list)
            or any(not isinstance(c, list) for c in clauses)
            or any(type(lit) is not int or not 1 <= abs(lit) <= n
                   for c in clauses for lit in c)):
        raise ValueError("INVALID_REFERENCE_CNF")
    readable = reference.get("readable")
    if not isinstance(readable, str) or not readable.strip():
        raise ValueError("MISSING_READABLE_REFERENCE")
    parsed: list[tuple[int, ...]] = []
    for raw_clause in readable.split("∧"):
        text = raw_clause.strip()
        if not (text.startswith("(") and text.endswith(")")):
            raise ValueError("UNSUPPORTED_READABLE_REFERENCE")
        clause = []
        for raw_literal in text[1:-1].split("∨"):
            match = _READABLE_LITERAL.fullmatch(raw_literal)
            if match is None:
                raise ValueError("UNSUPPORTED_READABLE_REFERENCE")
            indices = tuple(map(int, match.groups()[1:]))
            if any(i >= d for i, d in zip(indices, dims)):
                raise ValueError("READABLE_VARIABLE_OUT_OF_BOUNDS")
            i, j, k = indices
            variable = 1 + i * dims[1] * dims[2] + j * dims[2] + k
            clause.append(-variable if match[1] else variable)
        parsed.append(tuple(sorted(clause)))
    if Counter(parsed) != Counter(tuple(sorted(c)) for c in clauses):
        raise ValueError("REFERENCE_NUMBERING_NOT_VERIFIED")
    return dims, clauses


def evaluate_final_assignment(
    sample: Mapping[str, Any], answer: str,
    assignment: Mapping[str | int, bool] | None,
    atom_ids: Mapping[str, int] | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "assignment_valid_original": None,
        "assignment_original_diagnostic": "NOT_APPLICABLE",
        "reference_mapping_verified": None,
    }
    if sample.get("dataset") != "satbench" or str(answer).upper() != "SAT":
        return result
    if not _PUBLIC_MAPPING.search(str(sample.get("task", {}).get("variable_mapping_text", ""))):
        result["assignment_original_diagnostic"] = "PUBLIC_COORDINATE_MAPPING_MISSING"
        return result
    try:
        dims, clauses = _source_mapping(sample.get("reference", {}))
    except ValueError as exc:
        result.update(reference_mapping_verified=False,
                      assignment_original_diagnostic=str(exc))
        return result
    result["reference_mapping_verified"] = True
    if not isinstance(assignment, Mapping) or not isinstance(atom_ids, Mapping):
        result["assignment_original_diagnostic"] = "ASSIGNMENT_OR_SYMBOL_MAPPING_MISSING"
        return result
    values: dict[int, bool] = {}
    for key, value in assignment.items():
        if (type(value) is not bool or type(key) not in (str, int)
                or not re.fullmatch(r"[1-9]\d*", str(key))):
            result["assignment_original_diagnostic"] = "INVALID_ASSIGNMENT_VALUE_OR_ID"
            return result
        identifier = int(key)
        if identifier in values and values[identifier] != value:
            result["assignment_original_diagnostic"] = "CONFLICTING_ASSIGNMENT_IDS"
            return result
        values[identifier] = value
    source_values: dict[int, bool] = {}
    for encoded_atom, compiler_id in atom_ids.items():
        try:
            atom = json.loads(encoded_atom)
        except (TypeError, ValueError):
            result["assignment_original_diagnostic"] = "INVALID_COMPILER_ATOM"
            return result
        if (not isinstance(atom, list) or len(atom) != 3 or atom[0] != "atom"
                or not isinstance(atom[1], str) or atom[2] != []):
            continue
        match = _CANONICAL_VARIABLE.fullmatch(atom[1])
        if match is None:
            continue
        if type(compiler_id) is not int or compiler_id <= 0:
            result["assignment_original_diagnostic"] = "INVALID_COMPILER_VARIABLE_ID"
            return result
        indices = tuple(map(int, match.groups()))
        if any(i >= d for i, d in zip(indices, dims)):
            result["assignment_original_diagnostic"] = "ASSIGNMENT_COORDINATE_OUT_OF_BOUNDS"
            return result
        if compiler_id not in values:
            continue
        i, j, k = indices
        variable = 1 + i * dims[1] * dims[2] + j * dims[2] + k
        if variable in source_values and source_values[variable] != values[compiler_id]:
            result["assignment_original_diagnostic"] = "CONFLICTING_SOURCE_ASSIGNMENT"
            return result
        source_values[variable] = values[compiler_id]
    required = {abs(lit) for clause in clauses for lit in clause}
    missing = sorted(required - source_values.keys())
    if missing:
        result.update(assignment_original_diagnostic="ASSIGNMENT_INCOMPLETE_OR_UNMAPPED",
                      assignment_original_missing_variable_ids=missing)
        return result
    for variable in range(1, math.prod(dims) + 1):
        source_values.setdefault(variable, False)
    canonical_values = {}
    for variable, value in sorted(source_values.items()):
        i, rem = divmod(variable - 1, dims[1] * dims[2])
        j, k = divmod(rem, dims[2])
        canonical_values[f"x_{i}_{j}_{k}"] = value
    violated = [index for index, clause in enumerate(clauses)
                if not any(source_values[abs(lit)] == (lit > 0) for lit in clause)]
    result.update(
        assignment_valid_original=not violated,
        assignment_original_diagnostic="VALID" if not violated else "ORIGINAL_CNF_VIOLATED",
        assignment_original=canonical_values,
        assignment_original_violated_clause_indices=violated,
    )
    return result
