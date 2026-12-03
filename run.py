from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import uuid

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dynamic_eval.cgir import IMPLEMENTATION_VERSION
from dynamic_eval.cgir.client import CGIROpenRouterClient
from dynamic_eval.cgir.evaluation import _source_mapping
from dynamic_eval.cgir.report import write_report
from dynamic_eval.cgir.runner import identity_digest, run_sample
from dynamic_eval.cgir.store import StateStore
from dynamic_eval.cgir.tripartite_prompts import PROMPT_VERSION
from dynamic_eval.io_utils import read_jsonl, sha256_file, write_json, write_jsonl

PAPER_MODELS = {"proverqa": "gpt_oss_120b", "satbench": "deepseek_v4_flash"}


def load_samples(dataset: str) -> list[dict]:
    name = dataset + ".jsonl"
    questions = read_jsonl(ROOT / "questions" / name)
    scoring = read_jsonl(ROOT / "grading" / name)
    samples = []
    for index, (question, key) in enumerate(zip(questions, scoring, strict=True), start=1):
        sample_id = f"{dataset}.{index:03d}"
        encoded = json.dumps(question, ensure_ascii=False, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != key["question_sha256"]:
            raise ValueError(f"{sample_id}: question and scoring key do not match")
        batches = [
            [{"pid": pid, "text": text} for pid, text in zip(ids, texts, strict=True)]
            for ids, texts in zip(key["premise_ids"], question["batches"], strict=True)
        ]
        if dataset == "satbench":
            _source_mapping(key["reference"])
        task = {
            "background_text": question.get("background", ""),
            "options": question.get("options", []),
            "query_text": question["question"],
            "type": "proving" if dataset == "proverqa" else "sat",
            "variable_mapping_text": question.get("variable_mapping", ""),
        }
        samples.append({"sample_id": sample_id, "dataset": dataset,
                        "updates": len(batches) - 1, "batches": batches,
                        "task": task, "reference": key["reference"]})
    if Counter(row["updates"] for row in samples) != {1: 60, 2: 70, 3: 70}:
        raise ValueError(f"Invalid problem set: {dataset}")
    return samples


def run_metadata(rows: list[dict], config: dict, model_names: list[str]) -> dict:
    config = {**config, "models": {name: config["models"][name] for name in model_names}}
    paths = [ROOT / "run.py", *sorted((ROOT / "src").rglob("*.py"))]
    meta = {"implementation": IMPLEMENTATION_VERSION, "config": config,
            "data_digest": identity_digest(rows),
            "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in paths},
            "samples": len(rows), "streams": len(rows) * len(model_names),
            "rounds": sum(len(r["batches"]) for r in rows) * len(model_names)}
    meta["identity"] = identity_digest(meta)
    return meta


async def execute(rows: list[dict], metadata: dict, output: Path, *, client=None) -> dict:
    if client is None and not os.environ.get("OPENROUTER_API_KEY"):
        raise ValueError("OPENROUTER_API_KEY is required")
    identity, config = metadata["identity"], metadata["config"]
    directory = output / identity[:16]
    directory.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as cleanup:
        lock = cleanup.enter_context((directory / "run.lock").open("a"))
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This run is already active") from None
        manifest_path = directory / "manifest.json"
        manifest = (json.loads(manifest_path.read_text()) if manifest_path.exists()
                    else {**metadata, "invocations": []})
        if manifest["identity"] != identity:
            raise ValueError("Run identity mismatch")
        invocation = uuid.uuid4().hex
        if client is None:
            client = CGIROpenRouterClient(
                {**config, "run_id": identity, "run_version": IMPLEMENTATION_VERSION,
                 "invocation_id": invocation, "dataset_digest": metadata["data_digest"],
                 "prompt_version": PROMPT_VERSION}, directory / "calls.jsonl")
            cleanup.push_async_callback(client.close)
        store = StateStore(directory / "memory.sqlite3")
        cleanup.callback(store.close)
        results = directory / "samples.jsonl"
        prior = read_jsonl(results) if results.exists() else []
        completed = {(r["model_name"], r["sample_id"]): r for r in prior}
        expected = {(name, row["sample_id"]) for name in config["models"] for row in rows}
        if len(completed) != len(prior) or completed.keys() - expected:
            raise ValueError("Saved samples do not match this run")
        semaphore = asyncio.Semaphore(config["sample_concurrency"])

        async def run_one(row, name, model):
            async with semaphore:
                return await run_sample(row, name, model, config, client, store, run_identity=identity)

        manifest["status"] = "running"
        write_json(manifest_path, manifest)
        started = time.perf_counter()
        tasks = [asyncio.create_task(run_one(row, name, model))
                 for name, model in config["models"].items() for row in rows
                 if (name, row["sample_id"]) not in completed]
        try:
            for task in asyncio.as_completed(tasks):
                result = await task
                key = (result["model_name"], result["sample_id"])
                completed[key] = result
                write_jsonl(results, [completed[k] for k in sorted(completed)])
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            duration = time.perf_counter() - started
            manifest["invocations"].append({"invocation_id": invocation, "active_wall_seconds": duration})
            manifest["status"] = "complete" if completed.keys() == expected else "partial"
            write_json(manifest_path, manifest)
            counts = Counter((row["dataset"], row["updates"]) for row in rows)
            groups = [{"model_name": name, "model_id": model["model"], "provider": model["provider"],
                       "dataset": dataset, "updates": updates, "expected_n": count}
                      for name, model in config["models"].items()
                      for (dataset, updates), count in counts.items()]
            write_report(directory / "report", list(completed.values()), expected_groups=groups,
                         current_invocation_id=invocation, wall_clock_seconds=duration)
    return {"directory": str(directory), "status": manifest["status"], "completed_streams": len(completed)}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", choices=("run", "validate"), default="run")
    parser.add_argument("--dataset", choices=("all", *PAPER_MODELS), default="all")
    parser.add_argument("--model", choices=("all", *PAPER_MODELS.values()))
    parser.add_argument("--config", type=Path, default=ROOT / "config/default.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        datasets = list(PAPER_MODELS) if args.dataset == "all" else [args.dataset]
        for dataset in datasets:
            rows = load_samples(dataset)
            if args.command == "validate":
                print(json.dumps({"dataset": dataset, "samples": len(rows),
                                  "rounds": sum(len(r["batches"]) for r in rows)}))
                continue
            rows = rows[:args.limit]
            if args.model == "all":
                names = list(config["models"])
            else:
                names = [args.model or PAPER_MODELS[dataset]]
            metadata = run_metadata(rows, config, names)
            if args.dry_run:
                print(json.dumps({"dataset": dataset, "models": names, "samples": len(rows),
                                  "streams": metadata["streams"], "rounds": metadata["rounds"],
                                  "paid_requests": 0}))
            else:
                print(json.dumps(asyncio.run(execute(rows, metadata, args.output))))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
