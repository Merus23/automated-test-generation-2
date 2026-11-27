from pathlib import Path
import pandas as pd

EXP = Path.home() / "Documents/MasterDegree/automated-test-generation-2/experiments/results"
SM = Path.home() / "Documents/Writing/smells"
CONS = Path.home() / "Documents/Writing/consolidado"
NOVOS = Path.home() / "Documents/MasterDegree/automated-test-generation-2/novos_experimentos/results"
KEY = ["sut_project", "focal_class", "focal_method"]
MODELS = {
    "m1": ("Llama 3.3 70B", "meta-llama/llama-3.3-70b-instruct"),
    "m2": ("Gemma 3n E4B", "google/gemma-3n-e4b-it"),
    "m3": ("Gemma 4 31B", "google/gemma-4-31b-it"),
    "m4": ("Haiku 4.5", "anthropic/claude-haiku-4.5"),
}
PT = {"zs": "zero_shot", "fs": "few_shot", "cot": "chain_of_thought", "as": "anti_smell"}
BOOL = ("compiles", "coverage_evaluated", "has_branches", "mutation_evaluated")


def _bools(df):
    for c in BOOL:
        if c in df.columns:
            df[c] = df[c].map(lambda v: str(v).strip().lower() in ("true", "1", "yes"))
    return df


def load(m, s):
    mid = MODELS[m][1]
    r = CONS / "results" / m / f"{s}.csv"
    sm = CONS / "smells" / m / f"{s}.csv"
    if not r.exists():
        r, sm = EXP / m / f"{s}.csv", SM / m / f"{s}.csv"
    res = _bools(pd.read_csv(r))
    res = res[(res.model == mid) & (res.prompt_type == PT[s])]
    sme = pd.read_csv(sm)
    sme = sme[(sme.model == mid) & (sme.prompt_type == PT[s])]
    return res, sme


def metrics(res, sme):
    comp = res[res.compiles]
    cl = comp[comp.coverage_evaluated]
    cr = cl[cl.has_branches]
    mu = comp[comp.mutation_evaluated]
    return {
        "Comp": 100 * res.compiles.mean(),
        "CL": 100 * cl.line_coverage.mean(),
        "CR": 100 * cr.branch_coverage.mean(),
        "Mut": 100 * mu.mutation_score.mean(),
        "CCN": comp.avg_ccn.mean(),
        "NLOC": comp.avg_nloc.mean(),
        "Smells": sme.smell_count_num.mean(),
        "Dens": sme.smell_density_num.mean(),
        "n": len(res),
    }
