#!/usr/bin/env python3
import argparse
import contextlib
import io
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests

RESULTS = Path.home() / "Documents/MasterDegree/automated-test-generation-2/experiments/results"
SMELLS = Path.home() / "Documents/Writing/smells"
OUT_DIR = Path.home() / "Documents/Writing/stats"

KEY = ["sut_project", "focal_class", "focal_method"]
ALPHA = 0.05
Z = 1.959963985  # normal padrao a 95%
SEED = 20260902
# The exact Hodges-Lehmann estimator materialises all n(n+1)/2 Walsh averages
# (about 180 MB for the largest condition, n = 6,736). Above this n the run stops
# instead of silently switching to a different estimator.
HL_EXACT_MAX_N = 10_000

# m1/as mistura Llama com Gemma 3n: sempre filtrar pela coluna `model`, nunca pelo diretorio.
MODELS = {
    "m1": ("Llama 3.3 70B", "meta-llama/llama-3.3-70b-instruct"),
    "m2": ("Gemma 3n E4B", "google/gemma-3n-e4b-it"),
    "m3": ("Gemma 4 31B", "google/gemma-4-31b-it"),
    "m4": ("Claude Haiku 4.5", "anthropic/claude-haiku-4.5"),
}

# Os tres portes da familia Gemma 3, pareados entre si dentro de cada estrategia (PP2).
GEMMA3 = {
    "m7": ("Gemma 3 4B", "google/gemma-3-4b-it"),
    "m8": ("Gemma 3 12B", "google/gemma-3-12b-it"),
    "m9": ("Gemma 3 27B", "google/gemma-3-27b-it"),
}

STRATEGY_LABEL = {"zs": "ZS", "fs": "FS", "cot": "COT", "as": "AS"}

# Gemma 4 (m3) e Haiku (m4) completados pela reexecucao: antigos + novos, gerados por
# consolida_reexecucao.py. Quando existe o CSV consolidado de (modelo, estrategia), ele substitui
# o original; os demais modelos seguem lendo RESULTS e SMELLS.
CONSOLIDADO = Path.home() / "Documents/Writing/consolidado"

# Filtrar tambem pela estrategia: m2/zs.csv contem 375 testes Few-Shot do Gemma 3n.
PROMPT_TYPE = {"zs": "zero_shot", "fs": "few_shot", "cot": "chain_of_thought", "as": "anti_smell"}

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

MIN_BLOCK = 5


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------

def load(mdir: str, strategy: str, model_id: str) -> pd.DataFrame:
    """Um registro por caso focal, ja filtrado pelo modelo e sem sobrecargas ambiguas."""
    origem = RESULTS / mdir / f"{strategy}.csv"
    origem_smells = SMELLS / mdir / f"{strategy}.csv"
    if CONSOLIDADO is not None and (CONSOLIDADO / "results" / mdir / f"{strategy}.csv").exists():
        origem = CONSOLIDADO / "results" / mdir / f"{strategy}.csv"
        origem_smells = CONSOLIDADO / "smells" / mdir / f"{strategy}.csv"
    if not origem.exists():
        raise SystemExit(f"{origem} nao existe. Rode consolida_reexecucao.py antes.")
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


# ---------------------------------------------------------------------------
# Efeitos para metrica binaria (compilabilidade)
# ---------------------------------------------------------------------------

def binary_effects(a: pd.Series, b: pd.Series) -> dict:
    """Diferenca de risco pareada, odds ratio pareada e Cohen's h, com IC95%.

    a = condicao de referencia, b = condicao contrastada. Os discordantes sao
    disc_b (0 em a, 1 em b) e disc_c (1 em a, 0 em b).
    """
    n = len(a)
    both = int(((a == 1) & (b == 1)).sum())
    disc_b = int(((a == 0) & (b == 1)).sum())
    disc_c = int(((a == 1) & (b == 0)).sum())
    neither = int(((a == 0) & (b == 0)).sum())

    p_a, p_b = float(a.mean()), float(b.mean())

    # Diferenca de risco pareada e erro padrao de McNemar.
    dr = p_b - p_a
    var = (disc_b + disc_c) - (disc_b - disc_c) ** 2 / n
    se = np.sqrt(max(var, 0.0)) / n
    dr_lo, dr_hi = dr - Z * se, dr + Z * se

    # Odds ratio pareada: razao entre os discordantes, com correcao de continuidade
    # de 0,5 quando alguma das celulas e zero.
    if disc_b == 0 or disc_c == 0:
        bb, cc = disc_b + 0.5, disc_c + 0.5
        corrigido = True
    else:
        bb, cc = float(disc_b), float(disc_c)
        corrigido = False
    odds = bb / cc
    half = Z * np.sqrt(1 / bb + 1 / cc)
    or_lo, or_hi = float(np.exp(np.log(odds) - half)), float(np.exp(np.log(odds) + half))

    # Cohen's h: usa apenas as proporcoes marginais, entra como medida complementar.
    h = 2 * np.arcsin(np.sqrt(p_b)) - 2 * np.arcsin(np.sqrt(p_a))

    # McNemar exato quando ha poucos discordantes; assintotico com correcao caso contrario.
    exato = (disc_b + disc_c) < 25
    table = [[neither, disc_b], [disc_c, both]]
    p = float(mcnemar(table, exact=exato, correction=not exato).pvalue)

    return {
        "n_pares": n, "n_discordantes": disc_b + disc_c,
        "disc_melhorou": disc_b, "disc_piorou": disc_c,
        "prop_a": p_a, "prop_b": p_b,
        "dif_bruta": dr, "dif_relativa": (p_b / p_a - 1) if p_a > 0 else np.nan,
        "dr_pp": dr * 100, "dr_ic_lo_pp": dr_lo * 100, "dr_ic_hi_pp": dr_hi * 100,
        "or_pareada": odds, "or_ic_lo": or_lo, "or_ic_hi": or_hi,
        "or_corrigida": corrigido,
        "cohen_h": float(h),
        "teste": "McNemar exato" if exato else "McNemar",
        "p": p,
    }


# ---------------------------------------------------------------------------
# Efeitos para metricas numericas
# ---------------------------------------------------------------------------

def hodges_lehmann(diff: np.ndarray) -> tuple:
    """Exact Hodges-Lehmann estimator (median of the Walsh averages) with a 95% CI.

    The interval takes the order statistics of the Walsh averages given by the normal
    approximation of the Wilcoxon signed-rank statistic. The estimate is always the true
    Hodges-Lehmann estimator, whatever the number of pairs (up to HL_EXACT_MAX_N).
    """
    n = len(diff)
    if n == 0:
        return np.nan, np.nan, np.nan, "-"
    if n > HL_EXACT_MAX_N:
        raise ValueError(f"{n} pairs exceed HL_EXACT_MAX_N={HL_EXACT_MAX_N}")
    m = n * (n + 1) // 2
    # Walsh averages (x_i + x_j) / 2 for i <= j, filled row by row to avoid index arrays.
    walsh = np.empty(m, dtype=float)
    pos = 0
    for i in range(n):
        row = (diff[i] + diff[i:]) / 2.0
        walsh[pos:pos + row.size] = row
        pos += row.size
    k = max(int(np.floor(m / 2 - Z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24))), 0)
    mid_lo, mid_hi = (m - 1) // 2, m // 2
    walsh.partition(sorted({k, m - 1 - k, mid_lo, mid_hi}))
    hl = float((walsh[mid_lo] + walsh[mid_hi]) / 2.0)
    return hl, float(walsh[k]), float(walsh[m - 1 - k]), "exato"


def rank_biserial(diff: np.ndarray) -> float:
    """r_rb = (W+ - W-) / (W+ + W-) sobre os postos das diferencas nao nulas."""
    nz = diff[diff != 0]
    if nz.size == 0:
        return np.nan
    ranks = stats.rankdata(np.abs(nz))
    w_pos = ranks[nz > 0].sum()
    w_neg = ranks[nz < 0].sum()
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total else np.nan


def rank_biserial_ci(diff: np.ndarray, boot: int, rng: np.random.Generator) -> tuple:
    """IC95% percentilico do r_rb por reamostragem dos pares."""
    nz = diff[diff != 0]
    if nz.size < 5 or boot <= 0:
        return np.nan, np.nan
    idx = rng.integers(0, len(diff), size=(boot, len(diff)))
    vals = np.array([rank_biserial(diff[row]) for row in idx])
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def dominance(a: pd.Series, b: pd.Series, better: str):
    """Proporcao de pares nao empatados em que B supera A, e quantos pares a sustentam."""
    diff = b - a
    nonzero = diff[diff != 0]
    if nonzero.empty:
        return np.nan, 0
    wins = (nonzero > 0) if better == "maior" else (nonzero < 0)
    return float(wins.mean()), len(nonzero)


def numeric_effects(a: pd.Series, b: pd.Series, better: str, boot: int,
                    rng: np.random.Generator) -> dict:
    diff = (b - a).to_numpy(dtype=float)
    ratio, efetivos = dominance(a, b, better)
    hl, hl_lo, hl_hi, hl_modo = hodges_lehmann(diff)
    r_rb = rank_biserial(diff)
    rrb_lo, rrb_hi = rank_biserial_ci(diff, boot, rng)

    media_a, media_b = float(a.mean()), float(b.mean())
    p = None if np.abs(diff).sum() == 0 else float(
        stats.wilcoxon(a, b, zero_method="wilcox").pvalue)

    return {
        "n_pares": len(a), "n_discordantes": efetivos,
        "prop_a": media_a, "prop_b": media_b,
        "mediana_a": float(a.median()), "mediana_b": float(b.median()),
        "dif_bruta": media_b - media_a,
        "dif_relativa": (media_b / media_a - 1) if media_a != 0 else np.nan,
        "hl": hl, "hl_ic_lo": hl_lo, "hl_ic_hi": hl_hi, "hl_modo": hl_modo,
        "r_rb": r_rb, "rrb_ic_lo": rrb_lo, "rrb_ic_hi": rrb_hi,
        "dominancia": ratio,
        "teste": "Wilcoxon",
        "p": p,
    }


# ---------------------------------------------------------------------------
# Omnibus com tamanho de efeito global
# ---------------------------------------------------------------------------

def omnibus(block: pd.DataFrame, is_binary: bool) -> dict | None:
    """Cochran Q ou Friedman, acompanhados do Kendall's W = chi2 / (n (k - 1))."""
    n, k = len(block), block.shape[1]
    if is_binary:
        res = cochrans_q(block.values.astype(int))
        stat, p = float(res.statistic), float(res.pvalue)
        teste = "Cochran Q"
    else:
        if all((block[c] == block[block.columns[0]]).all() for c in block.columns):
            return None  # condicoes identicas em todo o bloco: o Friedman e indefinido
        res = stats.friedmanchisquare(*[block[c].values for c in block.columns])
        stat, p = float(res.statistic), float(res.pvalue)
        if pd.isna(p):
            return None
        teste = "Friedman"
    return {"teste": teste, "estatistica": stat, "gl": k - 1, "p": p,
            "kendall_w": stat / (n * (k - 1)), "n_pares": n}


# ---------------------------------------------------------------------------
# Analise de uma familia de condicoes pareadas
# ---------------------------------------------------------------------------

def comparison_rng(*labels: str) -> np.random.Generator:
    """Independent random stream per comparison, derived from SEED and its labels."""
    return np.random.default_rng([SEED, zlib.crc32("|".join(labels).encode("utf-8"))])


def analyse(pp: str, grupo: str, conditions: list[tuple[str, str, str, str]],
            boot: int) -> tuple[list[dict], list[dict]]:
    """conditions: lista de (rotulo, diretorio, estrategia, model_id), na ordem do contraste."""
    frames = {rot: load(mdir, est, mid) for rot, mdir, est, mid in conditions}
    labels = list(frames)
    pares = [(labels[i], labels[j])
             for i in range(len(labels)) for j in range(i + 1, len(labels))]

    linhas, globais = [], []
    for metric, (column, rule, better) in METRICS.items():
        block = blocks(frames, column, rule)
        is_binary = metric == "Comp"

        if len(block) < MIN_BLOCK:
            linhas.append({"pp": pp, "grupo": grupo, "metrica": metric, "comparacao": "-",
                           "n_pares": len(block), "teste": "-", "melhor": better,
                           "nota": "bloco insuficiente"})
            continue

        if len(labels) > 2:
            glob = omnibus(block, is_binary)
            if glob:
                globais.append({"pp": pp, "grupo": grupo, "metrica": metric,
                                "melhor": better, **glob})

        # Familia = grupo x metrica. O Holm corrige apenas dentro dela, nunca entre modelos.
        efeitos = []
        for left, right in pares:
            if is_binary:
                efeitos.append(binary_effects(block[left], block[right]))
            else:
                efeitos.append(numeric_effects(block[left], block[right], better, boot,
                                               comparison_rng(pp, grupo, metric, left, right)))

        brutos = [e["p"] for e in efeitos]
        validos = [p for p in brutos if p is not None]
        ajustados = dict(zip(
            [i for i, p in enumerate(brutos) if p is not None],
            multipletests(validos, alpha=ALPHA, method="holm")[1] if validos else [],
        ))

        for idx, (left, right) in enumerate(pares):
            linhas.append({
                "pp": pp, "grupo": grupo, "metrica": metric,
                "comparacao": f"{left} -> {right}",
                "melhor": better,
                **efeitos[idx],
                "p_holm": ajustados.get(idx),
                "significativo": (ajustados.get(idx) is not None
                                  and ajustados[idx] < ALPHA),
            })
    return linhas, globais


# ---------------------------------------------------------------------------
# Relatorio
# ---------------------------------------------------------------------------

def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    return f"{value:.{digits}f}"


def report(table: pd.DataFrame, globais: pd.DataFrame) -> None:
    """Imprime o relatorio legivel; o chamador o duplica em stats/efeitos-relatorio.txt."""
    for pp in ["PP4", "PP3", "PP2"]:
        sub_pp = table[table.pp == pp]
        if sub_pp.empty:
            continue
        print(f"\n{'=' * 118}\n{pp}\n{'=' * 118}")
        for grupo in sub_pp.grupo.unique():
            print(f"\n--- {grupo}")
            g = globais[(globais.pp == pp) & (globais.grupo == grupo)] if not globais.empty \
                else globais
            if not g.empty:
                print("    omnibus:", "; ".join(
                    f"{r.metrica} {r.teste} p={fmt(r.p)} W={fmt(r.kendall_w, 3)} (n={r.n_pares})"
                    for _, r in g.iterrows()))
            sub = sub_pp[sub_pp.grupo == grupo]
            print(f"{'metrica':7s} {'comparacao':26s} {'n':>6s} {'disc':>6s} "
                  f"{'dif.bruta':>10s} {'dif.rel':>8s} {'efeito':>8s} "
                  f"{'IC95 efeito':>20s} {'p':>9s} {'p_holm':>9s}")
            for _, r in sub.iterrows():
                if r.get("nota") == "bloco insuficiente":
                    print(f"{r.metrica:7s} {'-':26s} {r.n_pares:6d}  bloco insuficiente")
                    continue
                if r.metrica == "Comp":
                    efeito, lo, hi = r.dr_pp, r.dr_ic_lo_pp, r.dr_ic_hi_pp
                    extra = (f"  OR={fmt(r.or_pareada, 2)} "
                             f"[{fmt(r.or_ic_lo, 2)};{fmt(r.or_ic_hi, 2)}] h={fmt(r.cohen_h, 3)}")
                else:
                    efeito, lo, hi = r.r_rb, r.rrb_ic_lo, r.rrb_ic_hi
                    extra = (f"  HL={fmt(r.hl, 3)} [{fmt(r.hl_ic_lo, 3)};{fmt(r.hl_ic_hi, 3)}]"
                             f" dom={fmt(r.dominancia, 3)}")
                marca = "*" if r.get("significativo") else " "
                print(f"{r.metrica:7s} {r.comparacao:26s} {int(r.n_pares):6d} "
                      f"{int(r.n_discordantes):6d} {fmt(r.dif_bruta, 3):>10s} "
                      f"{fmt(r.dif_relativa * 100 if pd.notna(r.dif_relativa) else None, 1):>7s}% "
                      f"{fmt(efeito, 3):>8s} [{fmt(lo, 3):>8s};{fmt(hi, 3):>8s}] "
                      f"{fmt(r.p):>9s} {fmt(r.p_holm):>9s}{marca}{extra}")
    print("\n* significativo a alpha = 0,05 apos correcao de Holm dentro do grupo x metrica.")
    print("Comp: efeito = diferenca de risco em p.p.; demais: efeito = r_rb.")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--boot", type=int, default=2000,
                    help="reamostragens do IC do r_rb (0 desliga; padrao 2000)")
    ap.add_argument("--pp", nargs="*", choices=["PP2", "PP3", "PP4"],
                    default=["PP4", "PP3", "PP2"], help="quais perguntas analisar")
    args = ap.parse_args()

    linhas, globais = [], []

    if "PP4" in args.pp:
        for mdir, (nome, mid) in MODELS.items():
            l, g = analyse("PP4", nome,
                           [("COT", mdir, "cot", mid), ("AS", mdir, "as", mid)], args.boot)
            linhas += l
            globais += g

    if "PP3" in args.pp:
        for mdir, (nome, mid) in MODELS.items():
            l, g = analyse("PP3", nome,
                           [(STRATEGY_LABEL[s], mdir, s, mid) for s in ("zs", "fs", "cot")],
                           args.boot)
            linhas += l
            globais += g

    if "PP2" in args.pp:
        # Gemma 3 4B/12B/27B were all evaluated with the post-3c7dfd4 evaluator (see
        # evaluator.py), so this comparison is internally consistent, but its absolute
        # coverage and mutation values are not comparable with PP3/PP4 (May environment).
        for est in ("zs", "fs", "cot", "as"):
            l, g = analyse("PP2", f"Gemma 3 ({STRATEGY_LABEL[est]})",
                           [(nome, mdir, est, mid) for mdir, (nome, mid) in GEMMA3.items()],
                           args.boot)
            linhas += l
            globais += g

    table = pd.DataFrame(linhas)
    glob_table = pd.DataFrame(globais)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT_DIR / "efeitos-pareados.csv", index=False)
    glob_table.to_csv(OUT_DIR / "efeitos-omnibus.csv", index=False)

    relatorio = OUT_DIR / "efeitos-relatorio.txt"
    with contextlib.redirect_stdout(io.StringIO()) as buffer:
        report(table, glob_table)
    relatorio.write_text(buffer.getvalue())
    print(buffer.getvalue())
    print(f"\nCSV das comparacoes: {OUT_DIR / 'efeitos-pareados.csv'}")
    print(f"CSV dos testes globais: {OUT_DIR / 'efeitos-omnibus.csv'}")
    print(f"Relatorio legivel: {relatorio}")


if __name__ == "__main__":
    main()
