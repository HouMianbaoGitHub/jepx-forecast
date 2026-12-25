# -*- coding: utf-8 -*-
"""E71 Transformer 超参搜索（规范版，规则与 E59 DNN、E62b NBEATSx/TFT 相同）：
训练截至 2021-12-05，在 2021-12-06〜2022-12-05（fold 2022-12-05）上评价 MAE，不重训；测试年 2023–26 不参与选择。
模型与网站 P3 成员同口径：run_xp_tf.py cfg base、--ytr 1（asinh c=1）、加权天气（XP_WHIST=era5_weighted XP_WTGT=fc_day1_weighted）。
每个试验调用 run_xp_tf.py（1 个种子），Optuna TPE（seed 0, multivariate），第一组 = 现行默认结构。
  搜索：python hp_tf2.py --trials 60
  报告：python hp_tf2.py --report
之后：前 3 组用 run_xp_tf.py --arch '<json>' --atag hp2r{K} --refit 30 跑 2023–26 × 3 种子（正式口径）。"""
import argparse, json, os, subprocess, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=60); ap.add_argument("--report", action="store_true")
ap.add_argument("--fold", default="2022-12-05"); ap.add_argument("--out", default="out_hp2")
ap.add_argument("--max-ep", type=int, default=80)
args = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, args.out); os.makedirs(OUT, exist_ok=True)
DB = f"sqlite:///{os.path.join(OUT, 'hpo_tf2.db')}"
DEFAULT = dict(look=28, d=64, layers=2, heads=4, ff=2, drop=0.1, lr=1e-3, wd=1e-3, bs=512)
ENV = {**os.environ, "XP_WHIST": "era5_weighted", "XP_WTGT": "fc_day1_weighted"}

import optuna
if args.report:
    st = optuna.load_study(study_name="tf2", storage=DB)
    done = sorted([t for t in st.trials if t.value is not None], key=lambda t: t.value)
    print(f"complete {len(done)} / {len(st.trials)}")
    for k, t in enumerate(done[:10]):
        print(k, round(t.value, 4), json.dumps(t.user_attrs.get("hp", t.params)))
    d0 = [t for t in st.trials if t.number == 0 and t.value is not None]
    if d0: print("default (trial 0):", round(d0[0].value, 4))
    sys.exit()

from xpdata import Base, Fold
B = Base(); Fd = Fold(B, args.fold); Y = B.AP[Fd.test]


def suggest(tr):
    d = tr.suggest_categorical("d", [32, 64, 96, 128, 192])
    return dict(look=tr.suggest_categorical("look", [7, 14, 21, 28]), d=d,
                heads=tr.suggest_categorical("heads", [2, 4, 8]), layers=tr.suggest_int("layers", 1, 4),
                ff=tr.suggest_categorical("ff", [2, 4]), drop=tr.suggest_float("drop", 0.0, 0.35),
                lr=tr.suggest_float("lr", 2e-4, 3e-3, log=True), wd=tr.suggest_float("wd", 1e-5, 3e-2, log=True),
                bs=tr.suggest_categorical("bs", [256, 512, 1024]))


def obj(tr):
    hp = suggest(tr); tr.set_user_attr("hp", hp)
    if hp["d"] % hp["heads"]: raise optuna.TrialPruned()
    tag = f"t{tr.number:03d}"; t0 = time.time()
    cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, "run_xp_tf.py"), "--folds", args.fold, "--cfgs", "base",
           "--seeds", "0", "--ytr", "1", "--max-ep", str(args.max_ep), "--out", args.out,
           "--arch", json.dumps(hp), "--atag", tag]
    r = subprocess.run(cmd, cwd=HERE, env=ENV, capture_output=True, text=True)
    fn = os.path.join(OUT, f"{args.fold}_base_yt1_{tag}_s0.npy")
    if r.returncode or not os.path.exists(fn):
        open(os.path.join(OUT, "errors.log"), "a").write(f"trial {tr.number}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}\n")
        raise optuna.TrialPruned()
    mae = float(np.abs(Y - np.load(fn)).mean())
    rec = dict(n=tr.number, mae=round(mae, 4), hp=hp, sec=round(time.time() - t0))
    open(os.path.join(OUT, "hpo_tf2.jsonl"), "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
    return mae


st = optuna.create_study(study_name="tf2", storage=DB, direction="minimize", load_if_exists=True,
                         sampler=optuna.samplers.TPESampler(seed=0, multivariate=True))
if len(st.trials) == 0: st.enqueue_trial(DEFAULT)
left = args.trials - len([t for t in st.trials if t.state.is_finished()])
if left > 0: st.optimize(obj, n_trials=left)
print("ALL DONE", flush=True)
