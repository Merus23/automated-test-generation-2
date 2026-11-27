#!/usr/bin/env python3
import csv
import json
import re
from pathlib import Path

GENERATED_TESTS_DIR = Path("experiments/generated_tests")
REEXECUTION_TESTS_DIR = Path("experiments/reexecucao/generated_tests")
OUTPUT_CSV = Path("experiments/missing_imports_by_model_strategy.csv")

MODELS = {
    "m1": "meta-llama/llama-3.3-70b-instruct",
    "m2": "google/gemma-3n-e4b-it",
    "m3": "google/gemma-4-31b-it",
    "m4": "anthropic/claude-haiku-4.5",
}
REEXECUTED = {"m3", "m4"}
PROMPT_TYPES = {
    "zs": "zero_shot",
    "fs": "few_shot",
    "cot": "chain_of_thought",
    "as": "anti_smell",
}

IMPORT_RE = re.compile(r"^\s*import\s+", re.MULTILINE)


def has_import(java_source: str) -> bool:
    return bool(IMPORT_RE.search(java_source))


def condition_roots(model_dir: str, strategy: str) -> list[Path]:
    roots = [GENERATED_TESTS_DIR / model_dir / strategy]
    if model_dir in REEXECUTED:
        roots.append(REEXECUTION_TESTS_DIR / model_dir / strategy)
    return roots


def main() -> None:
    rows = []
    for model_dir, model in MODELS.items():
        for strategy, prompt_type in PROMPT_TYPES.items():
            total = 0
            no_imports = 0
            for root in condition_roots(model_dir, strategy):
                if not root.is_dir():
                    continue
                for metadata_path in root.rglob("metadata.json"):
                    java_path = metadata_path.parent / "test.java"
                    if not java_path.is_file():
                        continue

                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if metadata.get("model") != model or metadata.get("prompt_type") != prompt_type:
                        continue
                    if metadata.get("sut_project") == "unknown":
                        continue

                    total += 1
                    source = java_path.read_text(encoding="utf-8", errors="replace")
                    if not has_import(source):
                        no_imports += 1

            if total == 0:
                continue
            rows.append(
                {
                    "model": model,
                    "strategy": prompt_type,
                    "total_tests": total,
                    "tests_without_imports": no_imports,
                    "pct_without_imports": round(no_imports / total * 100, 2),
                }
            )

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "strategy",
                "total_tests",
                "tests_without_imports",
                "pct_without_imports",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
