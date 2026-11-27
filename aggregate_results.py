import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

# Numerical-granularity smells produced by scripts_dissertacao/right_test_smell.py,
# laid out as <SMELLS_DIR>/<model_dir>/<strategy>.csv.
SMELLS_DIR = Path(os.environ.get("SMELLS_DIR", Path.home() / "Documents/Writing/smells"))
SMELL_KEY = ["model", "prompt_type", "sut_project", "focal_class", "focal_method"]
PERCENTILES = [25, 50, 75, 90, 95]

PROMPT_TYPES = {
    "zs": "zero_shot",
    "fs": "few_shot",
    "cot": "chain_of_thought",
    "as": "anti_smell",
}

STRATEGY_LABELS = {
    "as": "cot com instruções anti smell",
    "cot": "cot",
    "fs": "few shot",
    "zs": "zero shot",
}

AGG_FIELDS = [
    "Modelo",
    "tipo de prompt",
    "taxa de compilação",
    "cobertura por linha média",
    "cobertura por ramo média",
    "avg_mutation_score",
    "avg_ccn",
    "avg_nloc",
    "avg_smell_count",
    "avg_smell_density",
    "smell_p25",
    "smell_p50",
    "smell_p75",
    "smell_p90",
    "smell_p95",
]


def compute_metrics(df: pd.DataFrame) -> dict:
    total = len(df)

    compiled = int(df["compiles"].sum())
    failed = df[df["compiles"] == False]
    sut_failures = int((failed["compilation_failure_cause"] == "sut_build_failure").sum())
    dep_failures = int((failed["compilation_failure_cause"] == "dependency").sum())
    syntax_failures = int((failed["compilation_failure_cause"] == "syntax").sum())
    other_failures = len(failed) - sut_failures - dep_failures - syntax_failures

    eligible = total - sut_failures
    compile_rate = compiled / total * 100 if total > 0 else 0.0
    compile_rate_excl_sut = compiled / eligible * 100 if eligible > 0 else 0.0

    cov_eval = df[df["coverage_evaluated"] == True]
    avg_line = cov_eval["line_coverage"].mean() if len(cov_eval) > 0 else float("nan")

    branch_eval = df[df["has_branches"] == True]
    avg_branch = branch_eval["branch_coverage"].mean() if len(branch_eval) > 0 else float("nan")

    mut_eval = df[df["mutation_evaluated"] == True]
    avg_mut = mut_eval["mutation_score"].mean() if len(mut_eval) > 0 else float("nan")

    compiled_df = df[df["compiles"] == True]
    n_compiled = len(compiled_df)

    def _stat(col):
        if col in compiled_df.columns and n_compiled > 0:
            s = compiled_df[col]
            return s.mean(), s.min(), s.max()
        return float("nan"), float("nan"), float("nan")

    ccn_avg, ccn_min, ccn_max = _stat("avg_ccn")
    nloc_avg, nloc_min, nloc_max = _stat("avg_nloc")

    return {
        "total": total,
        "compiled": compiled,
        "compile_rate_pct": round(compile_rate, 4),
        "sut_build_failures": sut_failures,
        "sut_build_failures_pct": round(sut_failures / total * 100, 4) if total > 0 else 0.0,
        "dep_failures": dep_failures,
        "dep_failures_pct": round(dep_failures / total * 100, 4) if total > 0 else 0.0,
        "syntax_failures": syntax_failures,
        "syntax_failures_pct": round(syntax_failures / total * 100, 4) if total > 0 else 0.0,
        "other_failures": other_failures,
        "other_failures_pct": round(other_failures / total * 100, 4) if total > 0 else 0.0,
        "eligible": eligible,
        "compile_rate_excl_sut_pct": round(compile_rate_excl_sut, 4),
        "cov_evaluated": len(cov_eval),
        "cov_evaluated_pct": round(len(cov_eval) / total * 100, 4) if total > 0 else 0.0,
        "avg_line_coverage": round(avg_line, 6) if not pd.isna(avg_line) else "",
        "branch_tests": len(branch_eval),
        "branch_tests_pct": round(len(branch_eval) / total * 100, 4) if total > 0 else 0.0,
        "avg_branch_coverage": round(avg_branch, 6) if not pd.isna(avg_branch) else "",
        "mut_evaluated": len(mut_eval),
        "mut_evaluated_pct": round(len(mut_eval) / total * 100, 4) if total > 0 else 0.0,
        "avg_mutation_score": round(avg_mut, 6) if not pd.isna(avg_mut) else "",
        "n_compiled": n_compiled,
        "avg_ccn": round(ccn_avg, 6) if not pd.isna(ccn_avg) else "",
        "min_ccn": round(ccn_min, 6) if not pd.isna(ccn_min) else "",
        "max_ccn": round(ccn_max, 6) if not pd.isna(ccn_max) else "",
        "avg_nloc": round(nloc_avg, 6) if not pd.isna(nloc_avg) else "",
        "min_nloc": round(nloc_min, 6) if not pd.isna(nloc_min) else "",
        "max_nloc": round(nloc_max, 6) if not pd.isna(nloc_max) else "",
    }


def _model_folder(csv_file: Path, root: Path) -> str:
    parts = csv_file.relative_to(root).parts
    return parts[0] if len(parts) > 1 else ""


def folder_models(csv_files: list[Path], root: Path) -> dict[str, str]:
    """Returns, per model folder, the model id that appears most often across its CSVs."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for csv_file in csv_files:
        df = pd.read_csv(csv_file, usecols=lambda c: c == "model")
        if "model" in df.columns:
            counts[_model_folder(csv_file, root)].update(df["model"].dropna())
    return {folder: c.most_common(1)[0][0] for folder, c in counts.items() if c}


def restrict_to_condition(df: pd.DataFrame, model: str | None, prompt_type: str | None) -> pd.DataFrame:
    """Keeps only the rows of the expected model and prompt type (when known)."""
    if model is not None and "model" in df.columns:
        df = df[df["model"] == model]
    if prompt_type is not None and "prompt_type" in df.columns:
        df = df[df["prompt_type"] == prompt_type]
    return df


def numerical_smells_path(model_dir: str, strategy: str) -> Path:
    return SMELLS_DIR / model_dir / f"{strategy.split('_')[0]}.csv"


def numerical_smell_metrics(compiled: pd.DataFrame, smells: pd.DataFrame | None) -> dict:
    """Smell metrics of the compiled tests, taken from the numerical-granularity smells.

    The boolean-granularity smell columns written by evaluator.py are never used.
    Smells are matched to the compiled cases by (model, prompt_type, sut_project,
    focal_class, focal_method); compiled cases without a match are excluded and counted.
    Percentiles refer to the distribution of the smell density.
    """
    blank = {"avg_smell_count": "", "avg_smell_density": ""}
    blank.update({f"smell_p{p}": "" for p in PERCENTILES})
    keys = compiled[SMELL_KEY].drop_duplicates()
    if smells is None:
        return {**blank, "smell_unmatched": len(keys)}

    matched = smells.merge(keys, on=SMELL_KEY, how="inner")
    found = keys.merge(smells[SMELL_KEY].drop_duplicates(), on=SMELL_KEY, how="inner")
    unmatched = len(keys) - len(found)
    if matched.empty:
        return {**blank, "smell_unmatched": unmatched}

    density = matched["smell_density_num"]
    quantiles = density.quantile([p / 100 for p in PERCENTILES])
    result = {
        "avg_smell_count": round(matched["smell_count_num"].mean(), 6),
        "avg_smell_density": round(density.mean(), 6),
        "smell_unmatched": unmatched,
    }
    result.update({f"smell_p{p}": round(quantiles[p / 100], 6) for p in PERCENTILES})
    return result


def aggregate(results_dir: str, output_path: str, models: set[str] | None = None) -> None:
    root = Path(results_dir)
    csv_files = sorted(root.rglob("*.csv"))
    if models:
        csv_files = [f for f in csv_files if _model_folder(f, root) in models]
    if not csv_files:
        print(f"No CSV files found under {root}")
        return

    expected_models = folder_models(csv_files, root)

    rows = []
    for csv_file in csv_files:
        model_id = _model_folder(csv_file, root)
        prompt_type = csv_file.stem

        df = pd.read_csv(csv_file)
        expected_model = expected_models.get(model_id)
        expected_prompt = PROMPT_TYPES.get(prompt_type.split("_")[0])
        if expected_prompt is None:
            print(f"  {model_id}/{prompt_type}: unknown strategy, prompt type not filtered")

        selected = restrict_to_condition(df, expected_model, expected_prompt)
        dropped = len(df) - len(selected)
        if dropped:
            print(f"  {model_id}/{prompt_type}: dropped {dropped} rows of other models or prompt types")
        if selected.empty:
            print(f"  {model_id}/{prompt_type}: no rows left, skipped")
            continue
        df = selected

        model_name = expected_model or ""

        metrics = compute_metrics(df)
        print(f"  {model_id}/{prompt_type}: total={metrics['total']}, compiled={metrics['compiled']}, cov_eval={metrics['cov_evaluated']}")

        smells_path = numerical_smells_path(model_id, prompt_type)
        smells = None
        if smells_path.is_file():
            smells = restrict_to_condition(pd.read_csv(smells_path), expected_model, expected_prompt)
        else:
            print(f"  {model_id}/{prompt_type}: {smells_path} not found, smell columns left empty")
        smell_metrics = numerical_smell_metrics(df[df["compiles"] == True], smells)
        if smells is not None and smell_metrics["smell_unmatched"]:
            print(f"  {model_id}/{prompt_type}: {smell_metrics['smell_unmatched']} compiled cases without numerical smells, excluded from the smell columns")

        row = {
            "Modelo": model_name,
            "tipo de prompt": STRATEGY_LABELS.get(prompt_type, prompt_type),
            "taxa de compilação": metrics["compile_rate_pct"],
            "cobertura por linha média": metrics["avg_line_coverage"],
            "cobertura por ramo média": metrics["avg_branch_coverage"],
            "avg_mutation_score": metrics["avg_mutation_score"],
            "avg_ccn": metrics["avg_ccn"],
            "avg_nloc": metrics["avg_nloc"],
        }
        row.update({field: smell_metrics[field] for field in AGG_FIELDS if field in smell_metrics})
        rows.append(row)

    out_df = pd.DataFrame(rows, columns=AGG_FIELDS)
    out_df.to_csv(output_path, index=False)
    print(f"Saved {len(rows)} rows to {output_path}")


if __name__ == "__main__":
    results_dir = sys.argv[1] if len(sys.argv) > 1 else "experiments/results"
    output_path = sys.argv[2] if len(sys.argv) > 2 else "experiments/aggregated_metrics.csv"
    models = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    aggregate(results_dir, output_path, models)
