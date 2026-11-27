#!/usr/bin/env python3
from pathlib import Path

import pandas as pd

EXP = Path.home() / "Documents/MasterDegree/automated-test-generation-2/experiments"
W = Path.home() / "Documents/Writing"
OUT = W / "consolidado"
MODELOS = {"m3": "google/gemma-4-31b-it", "m4": "anthropic/claude-haiku-4.5"}
PT = {"zs": "zero_shot", "fs": "few_shot", "cot": "chain_of_thought", "as": "anti_smell"}
UNIVERSO = 6736
KEY = ["sut_project", "focal_class", "focal_method"]


def sel(df, model, pt):
    return df[(df.model == model) & (df.prompt_type == pt)]


def main():
    for m, model in MODELOS.items():
        for s, pt in PT.items():
            antigo_res = EXP / "results" / m / f"{s}.csv"
            antigo_sm = W / "smells" / m / f"{s}.csv"
            if (m, s) == ("m4", "as"):
                antigo_res = EXP / "reexecucao/results_reavaliacao_maio/m4/as.csv"
                antigo_sm = W / "smells_reexecucao/reavaliacao_maio/m4/as.csv"
            novo_res = EXP / "reexecucao/results" / m / f"{s}.csv"
            novo_sm = W / "smells_reexecucao" / m / f"{s}.csv"

            ra, rn = sel(pd.read_csv(antigo_res), model, pt), sel(pd.read_csv(novo_res), model, pt)
            # test_id dos CSVs de resultados é só a numeração sequencial do arquivo (test_0000...):
            # a identidade do teste é o caso focal. Coincidência entre os lados só por sobrecarga.
            comum = set(map(tuple, ra[KEY].values)) & set(map(tuple, rn[KEY].values))
            res = pd.concat([ra, rn], ignore_index=True)
            assert (res.sut_project != "unknown").all()
            assert len(res) == UNIVERSO, f"{m}/{s}: {len(res)} testes"

            sa, sn = sel(pd.read_csv(antigo_sm), model, pt), sel(pd.read_csv(novo_sm), model, pt)
            sm = pd.concat([sa, sn], ignore_index=True)
            # Nos CSVs de smells o test_id é o nome do diretório do teste (único).
            assert not sm.duplicated(["sut_project", "test_id"]).any(), f"{m}/{s}: smells duplicados"
            n_compil = int((res.compiles == True).sum())

            for sub, df in (("results", res), ("smells", sm)):
                p = OUT / sub / m / f"{s}.csv"
                p.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(p, index=False)
            print(f"{m}/{s}: {len(res)} testes ({len(ra)} antigos + {len(rn)} novos) | "
                  f"casos focais nos dois lados: {len(comum)} | Comp {100 * res.compiles.mean():.2f}% | "
                  f"compiláveis {n_compil} x linhas de smells {len(sm)}")


if __name__ == "__main__":
    main()
