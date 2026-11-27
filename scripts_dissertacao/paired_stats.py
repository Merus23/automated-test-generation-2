#!/usr/bin/env python3
from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

RESULTS = Path.home() / "Documents/MasterDegree/automated-test-generation-2/experiments/results"
SMELLS = Path.home() / "Documents/Writing/smells"
CONSOLIDADO = Path.home() / "Documents/Writing/consolidado"
OUT = Path.home() / "Documents/Writing/stats/pp3-pp4-significancia.csv"

PROMPT_TYPE = {"zs": "zero_shot", "fs": "few_shot", "cot": "chain_of_thought", "as": "anti_smell"}

KEY = ["sut_project", "focal_class", "focal_method"]
ALPHA = 0.05

# m1/as mistura Llama com Gemma 3n: sempre filtrar pela coluna `model`, nunca pelo diretorio.
MODELS = {
    "m1": ("Llama 3.3 70B", "meta-llama/llama-3.3-70b-instruct"),
    "m2": ("Gemma 3n E4B", "google/gemma-3n-e4b-it"),
    "m3": ("Gemma 4 31B", "google/gemma-4-31b-it"),
    "m4": ("Claude Haiku 4.5", "anthropic/claude-haiku-4.5"),
}

# metrica -> (coluna, condicao de elegibilidade, direcao desejada)
# 'maior' = valor mais alto e melhor; 'menor' = valor mais baixo e melhor.
METRICS = {
    "Comp": ("compiles", "todos", "maior"),
    "CL": ("line_coverage", "coverage_evaluated", "maior"),
    "CR": ("branch_coverage", "com_ramos", "maior"),
    "Mut": ("mutation_score", "mutation_evaluated", "maior"),
    "CCN": ("avg_ccn", "compila", "menor"),
    "NLOC": ("avg_nloc", "compila", "menor"),
    "Smells": ("smell_count_num", "compila", "menor"),
    "Dens.": ("smell_density_num", "compila", "menor"),
}


def load(mdir: str, strategy: str, model_id: str) -> pd.DataFrame:
    """Um registro por caso focal, ja filtrado pelo modelo e sem sobrecargas ambiguas."""
    origem = RESULTS / mdir / f"{strategy}.csv"
    origem_smells = SMELLS / mdir / f"{strategy}.csv"
    if (CONSOLIDADO / "results" / mdir / f"{strategy}.csv").exists():
        origem = CONSOLIDADO / "results" / mdir / f"{strategy}.csv"
        origem_smells = CONSOLIDADO / "smells" / mdir / f"{strategy}.csv"

    df = pd.read_csv(origem)
    df = df[(df.model == model_id) & (df.prompt_type == PROMPT_TYPE[strategy])]

    smells = pd.read_csv(origem_smells)
    smells = smells[(smells.model == model_id) & (smells.prompt_type == PROMPT_TYPE[strategy])]
    df = df.merge(
        smells[KEY + ["smell_count_num", "smell_density_num"]].drop_duplicates(KEY),
        on=KEY,
        how="left",
    )

    # Sobrecargas: mesmo nome de metodo na mesma classe, sem assinatura que as separe entre
    # estrategias. Sao descartadas para nao fundir casos distintos numa media.
    return df[~df.duplicated(KEY, keep=False)]


def eligible(df: pd.DataFrame, rule: str) -> pd.Series:
    if rule == "todos":
        return pd.Series(True, index=df.index)
    if rule == "compila":
        return df.compiles
    if rule == "coverage_evaluated":
        return df.compiles & df.coverage_evaluated
    if rule == "com_ramos":
        # Sem ramos, a cobertura de ramo e zero estrutural e nao carrega informacao.
        return df.compiles & df.coverage_evaluated & df.has_branches
    if rule == "mutation_evaluated":
        return df.compiles & df.mutation_evaluated
    raise ValueError(rule)


def blocks(frames: dict[str, pd.DataFrame], column: str, rule: str) -> pd.DataFrame:
    """Blocos completos: casos focais elegiveis em TODAS as condicoes."""
    parts = []
    for name, df in frames.items():
        sub = df[eligible(df, rule)][KEY + [column]].rename(columns={column: name})
        parts.append(sub.set_index(KEY))
    out = pd.concat(parts, axis=1, join="inner").dropna()
    return out.astype(float)


def dominance(a: pd.Series, b: pd.Series, better: str):
    """Proporcao de pares nao empatados em que B supera A, e quantos pares sustentam a razao.

    O contador de pares efetivos existe para o relatorio interno: sem ele, uma dominancia de
    1,000 apoiada em tres pares parece identica a uma apoiada em mil.
    """
    diff = b - a
    nonzero = diff[diff != 0]
    if nonzero.empty:
        return None, 0
    wins = (nonzero > 0) if better == "maior" else (nonzero < 0)
    return float(wins.mean()), len(nonzero)


def paired_test(a: pd.Series, b: pd.Series, is_binary: bool):
    if is_binary:
        table = [
            [int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())],
            [int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())],
        ]
        return float(mcnemar(table, exact=False, correction=True).pvalue)
    if (a - b).abs().sum() == 0:
        return None
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def omnibus(block: pd.DataFrame, is_binary: bool):
    if is_binary:
        return float(cochrans_q(block.values.astype(int)).pvalue)
    cols = [block[c].values for c in block.columns]
    if all((block[c] == block[block.columns[0]]).all() for c in block.columns):
        return None  # condicoes identicas em todo o bloco: o Friedman e indefinido
    p = float(stats.friedmanchisquare(*cols).pvalue)
    return None if pd.isna(p) else p


def analyse(label: str, mdir: str, model, conditions: list[str]) -> list[dict]:
    name, model_id = model
    frames = {c: load(mdir, c, model_id) for c in conditions}
    rows = []

    for metric, (column, rule, better) in METRICS.items():
        block = blocks(frames, column, rule)
        is_binary = metric == "Comp"
        if len(block) < 5:
            rows.append(
                {"pp": label, "modelo": name, "metrica": metric, "n": len(block),
                 "teste": "-", "p": None, "p_holm": None, "dominancia": None,
                 "nota": "bloco insuficiente"}
            )
            continue

        # Familia = modelo x metrica. O Holm corrige apenas dentro dela, nunca entre modelos.
        if len(conditions) > 2:
            rows.append(
                {"pp": label, "modelo": name, "metrica": metric, "n": len(block),
                 "teste": "Cochran Q" if is_binary else "Friedman",
                 "p": omnibus(block, is_binary), "p_holm": None,
                 "dominancia": None, "nota": "omnibus"}
            )

        pairs = [(conditions[i], conditions[j])
                 for i in range(len(conditions)) for j in range(i + 1, len(conditions))]
        raw = []
        for left, right in pairs:
            raw.append(paired_test(block[left], block[right], is_binary))

        valid = [p for p in raw if p is not None]
        adjusted = dict(zip(
            [i for i, p in enumerate(raw) if p is not None],
            multipletests(valid, alpha=ALPHA, method="holm")[1] if valid else [],
        ))

        for idx, (left, right) in enumerate(pairs):
            ratio, effective = dominance(block[left], block[right], better)
            rows.append({
                "pp": label,
                "modelo": name,
                "metrica": metric,
                "n": len(block),
                "teste": f"{left}->{right} ({'McNemar' if is_binary else 'Wilcoxon'})",
                "p": raw[idx],
                "p_holm": adjusted.get(idx),
                "dominancia": ratio,
                "pares_efetivos": effective,
                "nota": "melhor=maior" if better == "maior" else "melhor=menor",
            })
    return rows


def fmt(value, digits=4):
    return "-" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def main():
    rows = []
    for mdir, model in MODELS.items():
        rows += analyse("PP4", mdir, model, ["cot", "as"])
        rows += analyse("PP3", mdir, model, ["zs", "fs", "cot"])

    table = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)

    for pp in ["PP4", "PP3"]:
        print(f"\n{'=' * 100}\n{pp}\n{'=' * 100}")
        for name, _ in MODELS.values():
            sub = table[(table.pp == pp) & (table.modelo == name)]
            if sub.empty:
                continue
            print(f"\n--- {name}")
            print(f"{'metrica':8s} {'n':>6s}  {'teste':28s} {'p':>9s} {'p_holm':>9s} "
                  f"{'domin.':>8s} {'pares':>6s}  nota")
            for _, r in sub.iterrows():
                efetivos = "-" if pd.isna(r.pares_efetivos) else f"{int(r.pares_efetivos)}"
                print(f"{r.metrica:8s} {r.n:6d}  {r.teste:28s} "
                      f"{fmt(r.p):>9s} {fmt(r.p_holm):>9s} {fmt(r.dominancia, 3):>8s} "
                      f"{efetivos:>6s}  {r.nota}")

    print(f"\nCSV completo: {OUT}")


if __name__ == "__main__":
    main()
