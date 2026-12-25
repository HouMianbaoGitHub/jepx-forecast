# -*- coding: utf-8 -*-
"""把 out_dnn/hpo_a{a}.db 中每区前 4 组试验（按验证 MAE）导出为 out_dnn/dnn_params.json，供没有 optuna 的机器（AOBA）运行 jepx_dnn.py --params。"""
import json, optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)
out = {}
for a in range(9):
    st = optuna.load_study(study_name=f"a{a}", storage=f"sqlite:///out_dnn/hpo_a{a}.db")
    tr = sorted([t for t in st.trials if t.value is not None], key=lambda t: t.value)[:4]
    out[str(a)] = [dict(number=t.number, value=t.value, params=t.params) for t in tr]
json.dump(out, open("out_dnn/dnn_params.json", "w"), indent=1)
print("ok", {a: [t["number"] for t in v] for a, v in out.items()})
