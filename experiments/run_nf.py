# -*- coding: utf-8 -*-
"""E62 NBEATSx（Olivares et al., IJF 2023）与 TFT（Lim et al., IJF 2021）基准，用 Nixtla neuralforecast 实现。
口径与本项目 TF 相同：测试期 = 各折日之前 365 天；每 --refit 天用截至当天的全部数据重训（cross_validation refit）；
D 日的预测只用到 D−1 为止的价格。9 个区域作为 9 条序列训练一个全局模型（静态变量 = 区域 one-hot）。
外生变量（均为 30 分钟粒度；小时天气复制成两个时段）：
  futr（目标日已知）：天气预报 WT（XP_WTGT，缺失退回实况）3 项、日历 12 列、时段 sin/cos
  hist（只用过去）：天气实况 W 3 项、系统价格、约定量
三种用法：
  回测（默认超参）：python run_nf.py --model nbeatsx --folds 2023-12-05 ... --seeds 0
  超参搜索（E62b）：python run_nf.py --model nbeatsx --hpo --trials 60
      与 DNN（E59）相同的规则：训练截至 2021-12-05（不重训），在 2021-12-06〜2022-12-05 上评价 MAE；测试年份不参与。
      Optuna TPE，结果存 out_nf/hpo_{model}.db；每个试验另存一行 JSON 到 out_nf/hpo_{model}.jsonl。
  用搜索结果回测：python run_nf.py --model nbeatsx --folds ... --seeds 0 --hpo-rank 0   → 文件名加 _hp0
输出 out_nf/{fold}_{model}[_hpK]_s{seed}.npy，形状 (365, 9, 48)。"""
import argparse, os, time, json
os.environ.setdefault("XP_WHIST", "era5_weighted"); os.environ.setdefault("XP_WTGT", "fc_day1_weighted")
import numpy as np, pandas as pd
from xpdata import Base, AREAS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=["nbeatsx", "tft"]); ap.add_argument("--folds", nargs="+", default=[])
ap.add_argument("--seeds", type=int, nargs="+", default=[0]); ap.add_argument("--refit", type=int, default=30)
ap.add_argument("--max-steps", type=int, default=1500); ap.add_argument("--input-days", type=int, default=7)
ap.add_argument("--start", default="2018-01-01", help="训练数据起点"); ap.add_argument("--out", default="out_nf")
ap.add_argument("--smoke", action="store_true", help="3 个窗口、20 步，只检查流程")
ap.add_argument("--hpo", action="store_true"); ap.add_argument("--trials", type=int, default=60)
ap.add_argument("--hpo-rank", type=int, default=-1, help="使用搜索结果中第 K 好的超参（0 = 最好）")
args = ap.parse_args()
S = 48
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: i for i, d in enumerate(dates)}
HPO_FOLD = "2022-12-05"                                   # 验证年 = 2021-12-06〜2022-12-05


def frame(i_end, start):
    """截至 dates[i_end]（含）的长表与静态表。"""
    i0 = int(np.searchsorted(dates, pd.Timestamp(start))); idx = np.arange(i0, i_end + 1); D = len(idx)
    ds = (dates[idx].values[:, None] + (np.arange(S) * 30).astype("timedelta64[m]")[None]).ravel()
    h2 = lambda x: np.repeat(x, 2, axis=-1)                              # (…,24) → (…,48)
    cal = np.repeat(B.CAL[idx], S, axis=0)                                # (D*48, 12)
    ss = np.tile(np.sin(2 * np.pi * np.arange(S) / S), D); sc = np.tile(np.cos(2 * np.pi * np.arange(S) / S), D)
    sp = B.SP[idx].ravel(); vol = B.V[idx].ravel()
    parts = []
    for a, name in enumerate(AREAS):
        d = {"unique_id": name, "ds": ds, "y": B.AP[idx, a].ravel(), "sp": sp, "vol": vol, "ss": ss, "sc": sc}
        for k in range(3):
            d[f"wf{k}"] = h2(B.WT[idx, a, k]).ravel(); d[f"wo{k}"] = h2(B.W[idx, a, k]).ravel()
        for k in range(cal.shape[1]): d[f"c{k}"] = cal[:, k]
        parts.append(pd.DataFrame(d))
    df = pd.concat(parts, ignore_index=True)
    num = [c for c in df.columns if c not in ("unique_id", "ds")]
    df[num] = df.groupby("unique_id")[num].transform(lambda s: s.ffill().bfill()).fillna(0.0)
    st = pd.DataFrame({"unique_id": AREAS, **{f"a{k}": (np.arange(9) == k).astype(float) for k in range(9)}})
    return df, st


FUTR = [f"wf{k}" for k in range(3)] + [f"c{k}" for k in range(12)] + ["ss", "sc"]
HIST = [f"wo{k}" for k in range(3)] + ["sp", "vol"]
STAT = [f"a{k}" for k in range(9)]
DEFAULT = dict(input_days=args.input_days, max_steps=args.max_steps, lr=1e-3, batch_size=32, windows_batch_size=256,
               scaler="robust", start=args.start)


def suggest(tr):
    """搜索空间（两模型共用部分 + 各自结构参数）。"""
    hp = dict(input_days=tr.suggest_categorical("input_days", [1, 2, 3, 7, 14]),
              max_steps=tr.suggest_categorical("max_steps", [500, 1000, 2000, 3000]),
              lr=tr.suggest_float("lr", 1e-4, 3e-3, log=True),
              batch_size=tr.suggest_categorical("batch_size", [16, 32, 64]),
              windows_batch_size=tr.suggest_categorical("windows_batch_size", [128, 256, 512]),
              scaler=tr.suggest_categorical("scaler", ["robust", "standard", "identity"]),
              start=tr.suggest_categorical("start", ["2016-04-01", "2018-01-01", "2020-01-01"]))
    if args.model == "nbeatsx":
        hp.update(stacks=tr.suggest_categorical("stacks", ["iii", "its"]),          # 3×identity 或 identity+trend+seasonality
                  n_blocks=tr.suggest_categorical("n_blocks", [1, 2, 3]),
                  width=tr.suggest_categorical("width", [256, 512, 1024]),
                  layers=tr.suggest_categorical("layers", [2, 3]),
                  drop=tr.suggest_float("drop", 0.0, 0.5))
    else:
        hp.update(hidden=tr.suggest_categorical("hidden", [32, 64, 128, 256]),
                  heads=tr.suggest_categorical("heads", [1, 2, 4, 8]),
                  drop=tr.suggest_float("drop", 0.0, 0.3))
    return hp


def make_model(seed, hp):
    from neuralforecast.models import NBEATSx, TFT
    from neuralforecast.losses.pytorch import MAE
    kw = dict(h=S, input_size=hp["input_days"] * S, futr_exog_list=FUTR, hist_exog_list=HIST, stat_exog_list=STAT, loss=MAE(),
              max_steps=20 if args.smoke else hp["max_steps"], scaler_type=hp["scaler"], random_seed=seed,
              batch_size=hp["batch_size"], windows_batch_size=hp["windows_batch_size"], learning_rate=hp["lr"],
              enable_progress_bar=False, enable_model_summary=False, logger=False, enable_checkpointing=False)
    if args.model == "nbeatsx":
        if "stacks" in hp:
            st = ["identity"] * 3 if hp["stacks"] == "iii" else ["identity", "trend", "seasonality"]
            kw.update(stack_types=st, n_blocks=[hp["n_blocks"]] * 3, mlp_units=[[hp["width"]] * hp["layers"]] * 3,
                      dropout_prob_theta=hp["drop"])
        return NBEATSx(**kw)
    if "hidden" in hp:
        return TFT(hidden_size=hp["hidden"], n_head=hp["heads"], dropout=hp["drop"], **kw)
    return TFT(hidden_size=64, **kw)


def run_cv(fe, seed, hp, nw, refit):
    from neuralforecast import NeuralForecast
    i1 = pos[pd.Timestamp(fe)]; df, st = frame(i1, hp["start"])
    nf = NeuralForecast(models=[make_model(seed, hp)], freq="30min")
    cv = nf.cross_validation(df=df, static_df=st, n_windows=nw, step_size=S, refit=refit, verbose=False)
    col = [c for c in cv.columns if c not in ("unique_id", "ds", "cutoff", "y")][0]
    cv = cv.sort_values(["unique_id", "ds"])
    P = np.stack([cv.loc[cv.unique_id == a, col].values.reshape(nw, S) for a in AREAS], 1)   # (nw, 9, 48)
    return P, B.AP[i1 - nw + 1:i1 + 1]


if __name__ == "__main__":
    os.makedirs(args.out, exist_ok=True)
    if args.hpo:
        import optuna
        st_ = optuna.create_study(study_name=args.model, storage=f"sqlite:///{args.out}/hpo_{args.model}.db", direction="minimize",
                                  load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=0, multivariate=True))
        def obj(tr):
            hp = suggest(tr); t0 = time.time()
            P, Y = run_cv(HPO_FOLD, 0, hp, 3 if args.smoke else 365, False)   # 训练截至 2021-12-05，不重训
            m = float(np.abs(P - Y).mean()) if np.isfinite(P).all() else 1e9
            rec = dict(n=tr.number, mae=round(m, 4), sec=round(time.time() - t0), **hp)
            open(f"{args.out}/hpo_{args.model}.jsonl", "a").write(json.dumps(rec) + "\n"); print(json.dumps(rec), flush=True)
            return m
        st_.optimize(obj, n_trials=args.trials)
        raise SystemExit
    hp, tag = dict(DEFAULT), ""
    if args.hpo_rank >= 0:
        import optuna
        st_ = optuna.load_study(study_name=args.model, storage=f"sqlite:///{args.out}/hpo_{args.model}.db")
        tr = sorted([t for t in st_.trials if t.value is not None], key=lambda t: t.value)[args.hpo_rank]
        hp = suggest(optuna.trial.FixedTrial(tr.params)); tag = f"_hp{args.hpo_rank}"
    for fe in args.folds:
        nw = 3 if args.smoke else 365
        for seed in args.seeds:
            fn = f"{args.out}/{fe}_{args.model}{tag}_s{seed}{'_smoke' if args.smoke else ''}.npy"
            if os.path.exists(fn): print("skip", fn); continue
            t0 = time.time(); P, Y = run_cv(fe, seed, hp, nw, args.refit)
            np.save(fn, P.astype(np.float32))
            rec = dict(fold=fe, model=args.model + tag, seed=seed, test_mae=round(float(np.abs(P - Y).mean()), 4), sec=round(time.time() - t0))
            json.dump({**rec, "hp": hp, "argv": vars(args)}, open(fn.replace(".npy", ".run.json"), "w"))
            print(json.dumps(rec), flush=True)
