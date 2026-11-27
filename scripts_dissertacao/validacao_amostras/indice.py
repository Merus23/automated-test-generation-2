import sys, json, pickle
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from canon import MODELS, PT
E = Path.home() / "Documents/MasterDegree/automated-test-generation-2/experiments"
G, R = E / "generated_tests", E / "reexecucao"

def dirs_under(root):
    return [p.parent for p in root.rglob("metadata.json") if (p.parent / "test.java").exists()]

idx, unknown = {}, {}
for m, (nome, mid) in MODELS.items():
    for s, pt in PT.items():
        fontes = [G / m / s]
        if m in ("m3", "m4"):
            fontes.append(R / "generated_tests" / m / s)
        ent, unk = {}, 0
        for root in fontes:
            for d in dirs_under(root):
                meta = json.load(open(d / "metadata.json"))
                if meta.get("model") != mid or meta.get("prompt_type") != pt:
                    continue
                if meta.get("sut_project") == "unknown":
                    unk += 1; continue
                k = (meta["sut_project"], d.name)
                res = d / "results.json"
                if (m, s) == ("m4", "as") and root == G / m / s:
                    res = R / "reavaliacao_maio/m4/as" / d.relative_to(G / m / s) / "results.json"
                if k in ent:
                    print("DUPLICADO", m, s, k)
                ent[k] = (res, (meta["sut_project"], meta["focal_class"], meta["focal_method"]))
        idx[(m, s)] = ent; unknown[(m, s)] = unk
        com = sum(1 for v in ent.values() if v[0].exists())
        print(f"{nome:14s} {s:3s} dirs={len(ent):5d} com results.json={com:5d} unknown={unk}")
pickle.dump(idx, open(sys.argv[2] + "/indice.pkl", "wb"))
