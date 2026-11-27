import sys, re; sys.path.insert(0, sys.argv[1])
from pathlib import Path
import pandas as pd
from canon import MODELS, PT, load, metrics
D = Path(sys.argv[1])
EST = {"zs": "zero shot", "fs": "few shot", "cot": "cot", "as": "cot com instruções anti smell"}
princ = []
for m, (nome, _) in MODELS.items():
    for s in PT:
        d = metrics(*load(m, s)); d.update(Modelo=nome, Est=s); princ.append(d)
P = pd.DataFrame(princ).set_index(["Modelo", "Est"])
cols = ["Comp", "CL", "CR", "Mut", "CCN", "NLOC", "Smells", "Dens"]
# zip
z = pd.read_csv(Path.home() / "Documents/MasterDegree/automated-test-generation-2/novos_experimentos/a/aggregated_metrics_mean_std.csv")
inv = {v: k for k, v in EST.items()}
z["Est"] = z["tipo de prompt"].map(inv)
z = z.set_index(["Modelo", "Est"])
Z = pd.DataFrame({"Comp": z["taxa de compilação_mean"], "CL": 100*z["cobertura por linha média_mean"],
                  "CR": 100*z["cobertura por ramo média_mean"], "Mut": 100*z["avg_mutation_score_mean"],
                  "CCN": z["avg_ccn_mean"], "NLOC": z["avg_nloc_mean"], "Smells": z["avg_smell_count_mean"], "Dens": z["avg_smell_density_mean"]})
# a.zip comes from aggregate_results.py, whose smells use TsDetect's `boolean` granularity,
# while Tables 3 and 4 use `numerical` (right_test_smell.py). Their Smells/Dens deviations
# would measure the granularity change, not sampling, so they are left out.
Z[["Smells", "Dens"]] = float("nan")
# Tabela 26 atual (.tex)
tex = open(Path.home() / "Documents/Writing/Template_de_Monografia_do_PPGCO__1_/cap_resultados/tabs/validacao/tab-metricas-validacao.tex").read()
mod = None; t26 = []
LBL = {r"\textit{Zero-Shot}": "zs", r"\textit{Few-Shot}": "fs", r"\ac{COT} \textit{Anti-Smell}": "as", r"\ac{COT}": "cot"}
for ln in tex.splitlines():
    mm = re.search(r"multirow\{4\}\{\*\}\{([^}]*)\}", ln)
    if mm: mod = mm.group(1); continue
    if r"\mdp{" in ln and "&" in ln:
        lab = ln.split("&")[1].strip()
        est = next(v for k, v in LBL.items() if lab.startswith(k))
        vals = [float(x.replace(",", ".")) for x in re.findall(r"\\mdp\{(?:\\textbf\{)?([\d,]+)\}?\}", ln)]
        t26.append(dict(zip(["Modelo", "Est"] + cols, [mod, est] + vals)))
T = pd.DataFrame(t26).set_index(["Modelo", "Est"])
C = pd.read_csv(D / "validacao2_media_dp.csv").set_index(["Modelo", "Est"])[cols]
pd.set_option("display.width", 250)
out = {}
for nome, X in (("Tab. 26 atual", T), ("a.zip", Z), ("recalculado", C)):
    diff = (X[cols] - P.loc[X.index, cols])
    out[nome] = diff.abs().mean()
print("Desvio absoluto médio em relação às Tabelas 3 e 4 (16 combinações):")
print(pd.DataFrame(out).round(3).to_string())
print()
for nome, X in (("Tab. 26 atual", T), ("a.zip", Z), ("recalculado", C)):
    diff = (X[cols] - P.loc[X.index, cols])
    print(nome, "| diferença média com sinal:", diff.mean().round(2).to_dict())
print()
sel = [("Llama 3.3 70B", "as"), ("Haiku 4.5", "as"), ("Gemma 3n E4B", "zs"), ("Haiku 4.5", "fs")]
for k in sel:
    print(k, "princ Comp/CL/CR/Mut", P.loc[k, ["Comp","CL","CR","Mut"]].round(2).tolist(), "| zip", Z.loc[k, ["Comp","CL","CR","Mut"]].round(2).tolist(), "| recalc", C.loc[k, ["Comp","CL","CR","Mut"]].round(2).tolist())
