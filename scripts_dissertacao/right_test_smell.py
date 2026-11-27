#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

# ---------------------------------------------------------------------------
# Configuracao
# ---------------------------------------------------------------------------

EXPERIMENTS_ROOT = Path(
    os.environ.get(
        "EXPERIMENTS_ROOT",
        Path.home() / "Documents/MasterDegree/automated-test-generation-2",
    )
)
GENERATED_TESTS_DIR = Path(
    os.environ.get(
        "GENERATED_TESTS_DIR", EXPERIMENTS_ROOT / "experiments" / "generated_tests"
    )
)
TSDETECT_JAR = (
    EXPERIMENTS_ROOT
    / "TestSmellDetector"
    / "target"
    / "TestSmellDetector-0.1-jar-with-dependencies.jar"
)
# The statistical scripts read the smells from ~/Documents/Writing/smells, so the
# default output must not depend on where this script is stored.
OUTPUT_DIR = Path(os.environ.get("SMELLS_DIR", Path.home() / "Documents/Writing/smells"))

PROMPT_TYPES = {
    "zs": "zero_shot",
    "fs": "few_shot",
    "cot": "chain_of_thought",
    "as": "anti_smell",
}

# Colunas de metadados do CSV produzido pelo CSVWriter.kt. Tudo o que nao
# estiver aqui e tratado como coluna de smell.
NON_SMELL_COLS = {
    "App",
    "TestClass",
    "TestFilePath",
    "ProductionFilePath",
    "RelativeTestFilePath",
    "RelativeProductionFilePath",
    "NumberOfMethods",
}

# Rotulos usados nas tabelas da dissertacao.
STRATEGY_LABELS = {
    "zs": "zero-shot",
    "fs": "few-shot",
    "cot": "cot",
    "as": "cot com instrucoes anti smell",
}

BATCH_SIZE = 200
JAVA_TIMEOUT_BATCH = 1800  # segundos, para um lote inteiro
JAVA_TIMEOUT_SINGLE = 120  # segundos, para um par isolado

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Coleta dos pares (teste, classe de producao)
# ---------------------------------------------------------------------------


def collect_pairs(model_dir: Path, strategy: str, only_compilable: bool) -> list[dict]:
    """Varre generated_tests/<modelo>/<estrategia>/ e devolve os pares elegiveis.

    Cada par carrega o metadata necessario para reidentificar a linha na saida
    do detector e para agregar por modelo/estrategia depois.
    """
    strategy_dir = model_dir / strategy
    if not strategy_dir.is_dir():
        return []

    pairs: list[dict] = []
    for metadata_path in sorted(strategy_dir.glob("*/*/metadata.json")):
        case_dir = metadata_path.parent
        test_java = case_dir / "test.java"
        if not test_java.is_file():
            continue

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        compiles = None
        results_path = case_dir / "results.json"
        if results_path.is_file():
            try:
                compiles = json.loads(results_path.read_text(encoding="utf-8")).get(
                    "compiles"
                )
            except (json.JSONDecodeError, OSError):
                compiles = None

        # O pipeline original so aplica as demais metricas a testes compilaveis;
        # manter o mesmo criterio preserva a comparabilidade com os numeros ja
        # reportados no texto.
        if only_compilable and compiles is not True:
            continue

        sut_class_path = metadata.get("sut_class_path", "")
        if not sut_class_path or not Path(sut_class_path).is_file():
            pairs.append(
                {
                    "test_id": case_dir.name,
                    "sut_project": metadata.get("sut_project", ""),
                    "focal_class": metadata.get("focal_class", ""),
                    "focal_method": metadata.get("focal_method", ""),
                    "model": metadata.get("model", ""),
                    "prompt_type": metadata.get("prompt_type", ""),
                    "compiles": compiles,
                    "test_java": str(test_java),
                    "sut_class_path": sut_class_path,
                    "error": "sut_class_path inexistente",
                }
            )
            continue

        pairs.append(
            {
                "test_id": case_dir.name,
                "sut_project": metadata.get("sut_project", ""),
                "focal_class": metadata.get("focal_class", ""),
                "focal_method": metadata.get("focal_method", ""),
                "model": metadata.get("model", ""),
                "prompt_type": metadata.get("prompt_type", ""),
                "compiles": compiles,
                "test_java": str(test_java),
                "sut_class_path": sut_class_path,
                "error": None,
            }
        )
    return pairs


# ---------------------------------------------------------------------------
# Invocacao do detector
# ---------------------------------------------------------------------------


def run_detector(batch: list[dict], work_dir: Path) -> dict[str, dict]:
    """Executa o TsDetect com -g numerical sobre um lote de pares.

    O campo `App` do CSV de entrada recebe o indice global do par (`_idx`), o
    que permite reassociar cada linha da saida ao par de origem mesmo quando o
    JAR aborta no meio e trunca o arquivo.

    Returns:
        Mapa `_idx` -> linha do CSV de saida. Pares ausentes do mapa nao foram
        processados e devem ser reprocessados individualmente.
    """
    input_csv = work_dir / "input.csv"
    output_csv = work_dir / "output.csv"
    if output_csv.exists():
        output_csv.unlink()

    # O TsDetect nao espera cabecalho: a primeira linha ja e tratada como dado.
    with open(input_csv, "w", encoding="utf-8", newline="") as fh:
        for pair in batch:
            fh.write(f"{pair['_idx']},{pair['test_java']},{pair['sut_class_path']}\n")

    timeout = JAVA_TIMEOUT_BATCH if len(batch) > 1 else JAVA_TIMEOUT_SINGLE
    try:
        subprocess.run(
            [
                "java",
                "-jar",
                str(TSDETECT_JAR),
                "-f",
                str(input_csv),
                "-o",
                str(output_csv),
                "-g",
                "numerical",
            ],
            capture_output=True,
            text=True,
            cwd=work_dir,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        pass  # aproveita o que tiver sido escrito ate o timeout

    if not output_csv.exists():
        return {}

    rows: dict[str, dict] = {}
    try:
        with open(output_csv, encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                app = (row.get("App") or "").strip()
                if app:
                    rows[app] = row
    except OSError:
        return rows
    return rows


def summarize_row(row: dict) -> dict:
    """Converte uma linha do detector nas metricas numericas por teste."""
    smell_cols = {k: v for k, v in row.items() if k and k not in NON_SMELL_COLS}

    counts: dict[str, int] = {}
    for name, raw in smell_cols.items():
        try:
            counts[name] = int(float(str(raw).strip() or 0))
        except ValueError:
            # Em `numerical` as celulas sao inteiras; um "true" residual indica
            # que o JAR caiu no caminho booleano e nao deve ser lido como 1.
            counts[name] = 0

    try:
        number_of_methods = int(row.get("NumberOfMethods") or 0)
    except ValueError:
        number_of_methods = 0

    smell_count = sum(counts.values())
    denominator = max(1, number_of_methods)
    return {
        "number_of_methods": number_of_methods,
        "smell_count_num": smell_count,
        "smell_density_num": smell_count / denominator,
        "counts": counts,
    }


def process_batch(batch: list[dict]) -> tuple[list[dict], list[dict]]:
    """Processa um lote e reprocessa individualmente o que ficou faltando.

    Returns:
        (registros bem-sucedidos, registros com erro)
    """
    work_dir = Path(tempfile.mkdtemp(prefix=f"tsdetect_{uuid.uuid4().hex[:8]}_"))
    ok: list[dict] = []
    failed: list[dict] = []
    try:
        rows = run_detector(batch, work_dir)

        missing = [p for p in batch if str(p["_idx"]) not in rows]
        for pair in batch:
            row = rows.get(str(pair["_idx"]))
            if row is not None:
                ok.append({**pair, **summarize_row(row)})

        # O aborto do Runner.kt trunca a saida; os sobreviventes vao um a um.
        for pair in missing:
            single_dir = Path(tempfile.mkdtemp(prefix="tsdetect_one_"))
            try:
                single_rows = run_detector([pair], single_dir)
                row = single_rows.get(str(pair["_idx"]))
                if row is not None:
                    ok.append({**pair, **summarize_row(row)})
                else:
                    failed.append({**pair, "error": "detector falhou no par isolado"})
            finally:
                shutil.rmtree(single_dir, ignore_errors=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return ok, failed


# ---------------------------------------------------------------------------
# Escrita dos CSVs
# ---------------------------------------------------------------------------


def write_strategy_csv(
    path: Path, records: list[dict], smell_names: list[str]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    base_cols = [
        "test_id",
        "sut_project",
        "focal_class",
        "focal_method",
        "model",
        "prompt_type",
        "compiles",
        "number_of_methods",
        "smell_count_num",
        "smell_density_num",
    ]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(base_cols + smell_names)
        for rec in sorted(records, key=lambda r: (r["sut_project"], r["test_id"])):
            counts = rec.get("counts", {})
            writer.writerow(
                [
                    rec["test_id"],
                    rec["sut_project"],
                    rec["focal_class"],
                    rec["focal_method"],
                    rec["model"],
                    rec["prompt_type"],
                    rec["compiles"],
                    rec["number_of_methods"],
                    rec["smell_count_num"],
                    f"{rec['smell_density_num']:.6f}",
                ]
                + [counts.get(name, 0) for name in smell_names]
            )


def restrict_to_conditions(
    all_records: dict[tuple[str, str], list[dict]]
) -> dict[tuple[str, str], list[dict]]:
    """Keeps, per (folder, strategy), only the folder's model and the strategy's prompt type.

    The folder's model is the one that appears most often across its strategies.
    """
    folder_models: dict[str, Counter] = defaultdict(Counter)
    for (model_dir, _), records in all_records.items():
        folder_models[model_dir].update(r["model"] for r in records)

    restricted: dict[tuple[str, str], list[dict]] = {}
    for (model_dir, strategy), records in all_records.items():
        counts = folder_models[model_dir]
        model = counts.most_common(1)[0][0] if counts else None
        prompt_type = PROMPT_TYPES.get(strategy)
        kept = [
            r
            for r in records
            if r["model"] == model
            and (prompt_type is None or r["prompt_type"] == prompt_type)
        ]
        if len(kept) != len(records):
            log(
                f"[{model_dir}/{strategy}] summary ignores {len(records) - len(kept)} "
                f"tests of other models or prompt types"
            )
        restricted[(model_dir, strategy)] = kept
    return restricted


def build_summary(all_records: dict[tuple[str, str], list[dict]]) -> list[dict]:
    """Agrega por (modelo, estrategia) nas duas formas discutidas nas notas.

    `mean_density` e a media das razoes por arquivo -- o mesmo criterio do
    `aggregate_results.py`. `pooled_density` e a razao das somas, que e a
    definicao usada por Silva et al. As duas divergem, e o texto precisa dizer
    qual esta sendo reportada.

    Records must already be restricted to one model and prompt type per
    (folder, strategy); see restrict_to_conditions.
    """
    summary: list[dict] = []
    for (model_dir, strategy), records in sorted(all_records.items()):
        if not records:
            continue
        densities = [r["smell_density_num"] for r in records]
        total_smells = sum(r["smell_count_num"] for r in records)
        total_methods = sum(r["number_of_methods"] for r in records)
        summary.append(
            {
                "model_dir": model_dir,
                "model": records[0]["model"],
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS.get(strategy, strategy),
                "n_tests": len(records),
                "mean_density": round(mean(densities), 6),
                "pooled_density": round(total_smells / total_methods, 6)
                if total_methods
                else 0.0,
                "mean_smell_count": round(mean(r["smell_count_num"] for r in records), 6),
                "mean_methods": round(mean(r["number_of_methods"] for r in records), 6),
                "total_smells": total_smells,
                "total_methods": total_methods,
            }
        )
    return summary


# ---------------------------------------------------------------------------
# Orquestracao
# ---------------------------------------------------------------------------


def process_strategy(
    pairs: list[dict], workers: int, label: str
) -> tuple[list[dict], list[dict]]:
    for idx, pair in enumerate(pairs):
        pair["_idx"] = idx

    valid = [p for p in pairs if not p["error"]]
    errors = [p for p in pairs if p["error"]]

    batches = [valid[i : i + BATCH_SIZE] for i in range(0, len(valid), BATCH_SIZE)]
    records: list[dict] = []
    done = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_batch, b): b for b in batches}
        for future in as_completed(futures):
            ok, failed = future.result()
            records.extend(ok)
            errors.extend(failed)
            done += 1
            log(f"    {label}: lote {done}/{len(batches)} ({len(records)} testes)")

    return records, errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reprocessa test smells com granularidade numerical."
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Diretorios de modelo a processar (default: todos os m* encontrados).",
    )
    parser.add_argument(
        "--strategies",
        nargs="*",
        default=None,
        help="Estrategias a processar (default: todas as encontradas).",
    )
    parser.add_argument(
        "--all-tests",
        action="store_true",
        help="Inclui testes que nao compilam (default: apenas compilaveis).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocessa mesmo que o CSV de saida ja exista.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="Lotes processados em paralelo.",
    )
    args = parser.parse_args()

    if not TSDETECT_JAR.is_file():
        print(f"ERRO: JAR nao encontrado em {TSDETECT_JAR}", file=sys.stderr)
        return 1
    if not GENERATED_TESTS_DIR.is_dir():
        print(f"ERRO: {GENERATED_TESTS_DIR} nao encontrado", file=sys.stderr)
        return 1

    model_dirs = sorted(
        d for d in GENERATED_TESTS_DIR.iterdir() if d.is_dir() and d.name.startswith("m")
    )
    if args.models:
        wanted = set(args.models)
        model_dirs = [d for d in model_dirs if d.name in wanted]
    if not model_dirs:
        print("ERRO: nenhum diretorio de modelo selecionado", file=sys.stderr)
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: dict[tuple[str, str], list[dict]] = {}
    all_errors: list[dict] = []
    smell_names: list[str] = []

    for model_dir in model_dirs:
        strategies = sorted(d.name for d in model_dir.iterdir() if d.is_dir())
        if args.strategies:
            strategies = [s for s in strategies if s in set(args.strategies)]

        for strategy in strategies:
            out_csv = OUTPUT_DIR / model_dir.name / f"{strategy}.csv"
            label = f"{model_dir.name}/{strategy}"

            if out_csv.is_file() and not args.force:
                log(f"[{label}] ja existe, pulando (use --force para refazer)")
                with open(out_csv, encoding="utf-8") as fh:
                    cached = list(csv.DictReader(fh))
                if cached and not smell_names:
                    smell_names = [
                        k
                        for k in cached[0]
                        if k
                        not in {
                            "test_id",
                            "sut_project",
                            "focal_class",
                            "focal_method",
                            "model",
                            "prompt_type",
                            "compiles",
                            "number_of_methods",
                            "smell_count_num",
                            "smell_density_num",
                        }
                    ]
                all_records[(model_dir.name, strategy)] = [
                    {
                        "model": r["model"],
                        "prompt_type": r["prompt_type"],
                        "smell_density_num": float(r["smell_density_num"]),
                        "smell_count_num": int(r["smell_count_num"]),
                        "number_of_methods": int(r["number_of_methods"]),
                    }
                    for r in cached
                ]
                continue

            pairs = collect_pairs(model_dir, strategy, not args.all_tests)
            if not pairs:
                log(f"[{label}] nenhum teste elegivel")
                continue

            log(f"[{label}] {len(pairs)} testes")
            records, errors = process_strategy(pairs, args.workers, label)
            all_errors.extend(errors)

            if records and not smell_names:
                smell_names = sorted(records[0]["counts"].keys())

            write_strategy_csv(out_csv, records, smell_names)
            all_records[(model_dir.name, strategy)] = records
            log(f"[{label}] {len(records)} ok, {len(errors)} erros -> {out_csv}")

    # Summary per (folder, strategy), restricted to the folder's model and the
    # strategy's prompt type. The statistical scripts do not read this file: they
    # read the per-strategy CSVs and apply the same filter themselves.
    summary = build_summary(restrict_to_conditions(all_records))
    summary_path = OUTPUT_DIR / "summary.csv"
    if summary:
        with open(summary_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
        log(f"\nResumo -> {summary_path}")

    if all_errors:
        errors_path = OUTPUT_DIR / "errors.csv"
        with open(errors_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["model", "prompt_type", "test_id", "test_java", "error"])
            for err in all_errors:
                writer.writerow(
                    [
                        err.get("model", ""),
                        err.get("prompt_type", ""),
                        err.get("test_id", ""),
                        err.get("test_java", ""),
                        err.get("error", ""),
                    ]
                )
        log(f"{len(all_errors)} erros -> {errors_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
