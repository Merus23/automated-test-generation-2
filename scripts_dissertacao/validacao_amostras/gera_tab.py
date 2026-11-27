import sys
import pandas as pd
D = sys.argv[1]
ms = pd.read_csv(D + "/validacao2_media_dp.csv").set_index(["Modelo", "Est"])
cols = ["Comp", "CL", "CR", "Mut", "CCN", "NLOC", "Smells", "Dens"]
dig = {"Comp": 2, "CL": 2, "CR": 2, "Mut": 2, "CCN": 3, "NLOC": 3, "Smells": 3, "Dens": 3}
melhor = {c: (ms[c].idxmax() if c in ("Comp", "CL", "CR", "Mut") else ms[c].idxmin()) for c in cols}
fmt = lambda v, d: f"{v:.{d}f}".replace(".", ",")
LBL = {"zs": r"\textit{Zero-Shot}          ", "fs": r"\textit{Few-Shot}           ", "cot": r"\ac{COT}                    ", "as": r"\ac{COT} \textit{Anti-Smell}"}
linhas = []
for mod in ["Gemma 3n E4B", "Gemma 4 31B", "Haiku 4.5", "Llama 3.3 70B"]:
    linhas.append(r"    \multirow{4}{*}{" + mod + "}")
    for e in ["zs", "fs", "cot", "as"]:
        cel = []
        for c in cols:
            m = fmt(ms.loc[(mod, e), c], dig[c]); s = fmt(ms.loc[(mod, e), c + "_sd"], dig[c])
            if melhor[c] == (mod, e):
                m = r"\textbf{" + m + "}"
            cel.append(r"\mdp{" + m + "}{" + s + "}")
        linhas.append("      & " + LBL[e] + " & " + "& ".join(cel) + r" \\")
    linhas.append(r"    \hline")
print("\n".join(linhas))
print({c: melhor[c] for c in cols}, file=sys.stderr)
g = ms.groupby(level=0)[["Comp", "Dens"]].mean()
print(g.round(4), file=sys.stderr)
