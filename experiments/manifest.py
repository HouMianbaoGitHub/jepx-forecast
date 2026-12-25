# -*- coding: utf-8 -*-
"""实验登记表（manifest）：扫描所有输出目录，把每个实验版本的预测用同一套指标重新评价，并附上运行记录与说明。
输出：
  runs/manifest.csv     每行 = 一个版本 × 一个测试年（指标 + 种子数 + 代码指纹 + 参数 + 说明 + 状态）
  runs/leaderboard.md   排行榜：2026 测试年全部现行版本；5 个测试年都有的版本的 5 年平均
  runs/tags.csv         版本说明表（可手工编辑 desc / status / note 三列，重跑时保留）
  out_final/            组合方法（修正层 + 偏差修正 + 地板分类等）与按行输出的模型，整理成标准形状后存放
指标（与论文一致）：MAE、rMAE（相对“照搬昨天”）、WAPE、日均价 WAPE、地板时段 MAE、≥30円 时段 MAE、区域价差 MAE。
python manifest.py"""
import glob, json, os, re
import numpy as np, pandas as pd
from xpdata import Base, Fold

HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
B = Base(); dates = pd.DatetimeIndex(B.dates); pos = {d: k for k, d in enumerate(dates)}
FOLDS = ["2022-12-05", "2023-12-05", "2024-12-05", "2025-12-05", "2026-12-05"]
TEST = {f: Fold(B, f).test for f in FOLDS}

# 目录级状态：现行 = 目标日天气用前一日预报（修正后的信息集）
DIRS = {"out_fc": "现行", "out_vst": "现行", "out_area": "现行", "out_sg": "现行", "out_fn": "现行", "out_hp": "现行",
        "out_lear_fc": "现行", "out_split": "现行", "out_final": "现行", "out_bench": "现行（基准，天气版本待确认）", "out_struct": "现行（结构）",
        "out": "旧版：目标日天气用实况（信息泄漏），仅供参考", "out_bug": "有 bug，弃用", "out_lear": "旧版天气", "out_lear_d1": "待注明"}
RX = re.compile(r"^(\d{4}-\d{2}-\d{2})_(.+?)(?:_s(\d+))?\.npy$")
RX_STACK = re.compile(r"^stack_(\d{4}-\d{2}-\d{2})_(.+)\.npy$")


def describe(d, tag):
    """按规则给出默认中文说明（tags.csv 中手工填写的优先）。"""
    rules = [(r"^base_fn_r30$", "TF + 燃料标准化（价格 ÷ LNG 成本指数），月重训"),
             (r"^base_yt([\d.]+)_r30$", "TF，目标 asinh 变换 c={0}，月重训"), (r"^base_w(\d+)_r30$", "TF，只用最近 {0} 年训练，月重训"),
             (r"^base_sg(\d+)_r30$", "分时段 TF：每 {0} 个时段一个模型，月重训"), (r"^base_sg(\d+)$", "分时段 TF：每 {0} 个时段一个模型，不重训"),
             (r"^base_q_r30$", "TF 分位数版（中位数），月重训"), (r"^base_q$", "TF 分位数版（中位数），不重训"),
             (r"^base_r30$", "TF 日 token（价格 + 天气），每 30 天重训 —— 主模型"), (r"^base$", "TF 日 token（价格 + 天气），不重训"),
             (r"^base_fuel$", "TF + 燃料价格特征，不重训"), (r"^lag_hjks_fuel$", "TF + 需给实绩 + HJKS + 燃料，不重训"),
             (r"^lag_hjks$", "TF + 需给实绩 + HJKS 已知停机，不重训"), (r"^lag$", "TF + 需给实绩，不重训"), (r"^oracle$", "TF + 目标日实际需给/停机（上限）"),
             (r"^hp_121149$", "高价加权 w=0（对照）"), (r"^hp_245573$", "高价加权 w=0.5"), (r"^hp_851682$", "高价加权 w=1.0"),
             (r"^area_graph_sp1_r30$", "电网结构注意力 + 价差损失，月重训"), (r"^area_graph_r30$", "电网结构注意力，月重训"),
             (r"^area_sp1_ic_r30$", "区域注意力 + 价差损失 + 连系线，月重训"), (r"^area_sp1_r30$", "区域注意力 + 价差损失，月重训"),
             (r"^area_r30$", "区域注意力（9 区互相注意），月重训"), (r"^lear_(.+)$", "LEAR（按区域的 LASSO 自回归），{0}"),
             (r"^stack_(.+)$", "修正层（XGBoost 学 TF 残差），变体 {0}")]
    for pat, txt in rules:
        m = re.match(pat, tag)
        if m: return txt.format(*m.groups())
    return ""


def runinfo(paths):
    """读取运行记录（.run.json）：返回代码指纹、主要参数、运行时间、机器。"""
    for p in paths:
        j = os.path.splitext(p)[0] + ".run.json"
        if os.path.exists(j):
            r = json.load(open(j, encoding="utf-8"))
            git = r.get("git_commit", "") + ("+改动" if r.get("git_dirty") else "")
            return dict(code=f"{r['script']}@{r['code_sha']}", git=git, argv=" ".join(r.get("argv", [])), run_time=r.get("time", ""), host=r.get("host", ""),
                        env=";".join(f"{k}={v}" for k, v in r.get("env", {}).items()),
                        data=f"{r.get('data_sha', '')} 至 {r.get('data_end', '')}" if r.get("data_sha") else "", pip=r.get("pip_sha", ""))
    return dict(code="（无记录）", git="", argv="", run_time="", host="", env="", data="", pip="")


def collect():
    """返回 {(目录, 版本, 测试年): (预测 (T,9,48), 文件列表)}。"""
    G = {}
    for d in DIRS:
        for p in sorted(glob.glob(f"{d}/*.npy")):
            n = os.path.basename(p)
            if n.endswith("_Q.npy") or "_val" in n: continue
            m = RX_STACK.match(n)
            if m: G.setdefault((d, "stack_" + m.group(2), m.group(1)), []).append(p); continue
            m = RX.match(n)
            if not m or m.group(1) not in TEST: continue
            fe, tag = m.group(1), m.group(2)
            if d.startswith("out_lear"): tag = "lear_" + tag
            G.setdefault((d, tag, fe), []).append(p)
    out = {}
    for (d, tag, fe), ps in G.items():
        T = len(TEST[fe])
        ma = re.match(r"(.+)_a(\d)$", tag); mg = re.match(r"(.+)_g(\d+)$", tag)
        try:
            if ma or mg: continue                                            # 分区 / 分组文件在下面拼装
            arr = [np.load(p) for p in ps]
            arr = [a.reshape(T, 9, 48) for a in arr if a.size == T * 9 * 48]
            if arr: out[(d, tag, fe)] = (np.mean(arr, 0), ps)
        except Exception as e: print("skip", d, tag, fe, e)
    # LEAR：每区一个文件 (T,48)，种子平均后拼成 (T,9,48)
    for (d, tag, fe), ps in G.items():
        ma = re.match(r"(.+)_a(\d)$", tag)
        if not ma or ma.group(2) != "0": continue
        parts = [G.get((d, f"{ma.group(1)}_a{k}", fe)) for k in range(9)]
        if all(parts):
            try: out[(d, ma.group(1), fe)] = (np.stack([np.mean([np.load(p).reshape(len(TEST[fe]), 48) for p in q], 0) for q in parts], 1), sum(parts, []))
            except Exception as e: print("skip lear", tag, fe, e)
    # 分时段模型：每组一个文件 (T,9,K)，拼成 48 个时段
    for (d, tag, fe), ps in G.items():
        mg = re.match(r"(.+_sg(\d+)(?:_r\d+)?)_g0$", tag)
        if not mg: continue
        K = int(mg.group(2)); ng = (48 + K - 1) // K
        parts = [G.get((d, f"{mg.group(1)}_g{j}", fe)) for j in range(ng)]
        if all(parts):
            seeds = sorted({re.search(r"_s(\d+)\.npy$", p).group(1) for p in parts[0]})
            full = [np.concatenate([np.load(next(p for p in q if p.endswith(f"_s{s}.npy"))) for q in parts], -1) for s in seeds
                    if all(any(p.endswith(f"_s{s}.npy") for p in q) for q in parts)]
            if full: out[(d, mg.group(1), fe)] = (np.mean(full, 0), sum(parts, []))
    return out


def metrics(P, fe):
    t = TEST[fe]; Y = B.AP[t]; N = B.AP[t - 1]; e = np.abs(Y - P); dev = lambda z: z - z.mean(1, keepdims=True)
    fl, hi = Y <= 0.011, Y >= 30
    return dict(MAE=e.mean(), rMAE=e.mean() / np.abs(Y - N).mean(), WAPE=e.sum() / np.abs(Y).sum(),
                dWAPE=np.abs(Y.mean(2) - P.mean(2)).sum() / np.abs(Y.mean(2)).sum(),
                MAE_floor=e[fl].mean() if fl.any() else np.nan, MAE_hi30=e[hi].mean() if hi.any() else np.nan,
                spread_MAE=np.abs(dev(Y) - dev(P)).mean())


def derived():
    """把组合方法与按行输出的模型整理成标准文件，放进 out_final/。"""
    os.makedirs("out_final", exist_ok=True); fe = "2026-12-05"; t = TEST[fe]; Y = B.AP[t]
    def bias(P, lam=0.5, n=7):                                    # 滚动偏差修正：最近 7 天、区域 × 3 小时块的残差中位数 × 0.5
        Q = P.copy(); E = (Y - P).reshape(len(t), 9, 8, 6)
        for k in range(n, len(t)): Q[k] += lam * np.repeat(np.median(E[k - n:k], axis=(0, 3)), 6, -1)
        return Q
    def rows2arr(R, col):
        A = np.full(Y.shape, np.nan); k = R.i.map({d: j for j, d in enumerate(t)})
        A[k.values, R.a.values, R.slot.values] = R[col].values; return A
    S = "out_split/stack_2026-12-05_fundsplit_r30r30.npy"
    if os.path.exists(S):
        P = np.load(S).reshape(Y.shape); np.save(f"out_final/{fe}_stack_bias.npy", bias(P).astype(np.float32))
        if os.path.exists("out_fc/capfloor_rows.csv.gz"):
            R = pd.read_csv("out_fc/capfloor_rows.csv.gz"); PF = rows2arr(R, "Pf")
            np.save(f"out_final/{fe}_stack_bias_floor.npy", np.where(PF >= 0.5, 0.01, bias(P)).astype(np.float32))
            np.save(f"out_final/{fe}_xgb1_floor_hi.npy", np.where(rows2arr(R, "Ph") >= 0.7, np.maximum(rows2arr(R, "Rh"), rows2arr(R, "Rall")),
                                                                  np.where(PF >= 0.5, 0.01, rows2arr(R, "Rall"))).astype(np.float32))
    Z = "out_fc/stackX.npz"
    for f in glob.glob("out_fc/tabpfn_stack_n*.npy"):
        z = np.load(Z, allow_pickle=False); p = np.load(f); m = np.isfinite(p)
        R = pd.DataFrame(dict(i=z["i"][m], a=z["a"][m], slot=z["slot"][m], v=p[m]))
        A = rows2arr(R[R.i.isin(t)], "v")
        if np.isfinite(A).all(): np.save(f"out_final/{fe}_tabpfn_{os.path.basename(f)[13:-4]}.npy", A.astype(np.float32))


FINAL_DESC = {"stack_bias": "修正层 + 滚动偏差修正", "stack_bias_floor": "修正层 + 滚动偏差修正 + 地板分类（τ=0.5）—— 当前最佳",
              "xgb1_floor_hi": "单一 XGB 修正（较少特征）+ 地板分类 + 高价分类（τ=0.7）", "tabpfn_n20000": "TabPFN 3.5（修正层同特征，按区域，上下文 2 万行）"}

if __name__ == "__main__":
    derived(); os.makedirs("runs", exist_ok=True)
    TAGF = "runs/tags.csv"
    tags = pd.read_csv(TAGF, dtype=str).fillna("") if os.path.exists(TAGF) else pd.DataFrame(columns=["dir", "tag", "desc", "status", "note"])
    rows = []
    for (d, tag, fe), (P, ps) in sorted(collect().items()):
        if not np.isfinite(P).all(): continue
        seeds = len({re.search(r"_s(\d+)\.npy$", p).group(1) for p in ps if re.search(r"_s(\d+)\.npy$", p)}) or 1
        rows.append(dict(dir=d, tag=tag, fold=fe, n_seeds=seeds, **metrics(P, fe), **runinfo(ps)))
    M = pd.DataFrame(rows)
    # 说明表：新版本自动加入，手工填写的保留
    new = M[["dir", "tag"]].drop_duplicates().merge(tags, how="left", on=["dir", "tag"]).fillna("")
    new["desc"] = [r.desc or FINAL_DESC.get(r.tag, "") or describe(r.dir, r.tag) for r in new.itertuples()]
    new["status"] = [r.status or DIRS.get(r.dir, "") for r in new.itertuples()]
    keep = tags[~tags.set_index(["dir", "tag"]).index.isin(new.set_index(["dir", "tag"]).index)]
    T = pd.concat([new, keep]).sort_values(["dir", "tag"]); T.to_csv(TAGF, index=False, encoding="utf-8-sig")
    M = M.merge(T, on=["dir", "tag"], how="left"); M.to_csv("runs/manifest.csv", index=False, encoding="utf-8-sig")
    # 排行榜
    cur = M[M.status.str.startswith("现行")]; f = lambda x: f"{x:.3f}"
    L = ["# 实验排行榜（自动生成：python manifest.py）", "",
         "指标统一重新计算。rMAE = MAE / “照搬昨天”的 MAE；WAPE = Σ|误差| / Σ|实际|；dWAPE = 日均价的 WAPE。", "",
         "## 2026 测试年（2025-12-06〜2026-12-05），全部现行版本", "",
         "| # | 版本 | 目录 | 说明 | MAE | rMAE | WAPE | dWAPE | 地板 MAE | ≥30円 MAE | 价差 MAE | 种子 | 代码 |", "|" + "---|" * 13]
    for k, r in enumerate(cur[cur.fold == "2026-12-05"].sort_values("MAE").itertuples(), 1):
        L.append(f"| {k} | {r.tag} | {r.dir} | {r.desc} | {f(r.MAE)} | {f(r.rMAE)} | {r.WAPE:.1%} | {r.dWAPE:.1%} | {f(r.MAE_floor)} | {f(r.MAE_hi30)} | {f(r.spread_MAE)} | {r.n_seeds} | {r.code} |")
    full = cur.groupby(["dir", "tag"]).filter(lambda g: g.fold.nunique() == 5)
    if len(full):
        A = full.groupby(["dir", "tag", "desc"], as_index=False)[["MAE", "rMAE", "WAPE"]].mean().sort_values("MAE")
        W = full.pivot_table(index=["dir", "tag"], columns="fold", values="MAE")
        L += ["", "## 5 个测试年都有的版本（5 年平均与各年 MAE）", "", "| 版本 | 目录 | 说明 | 平均 MAE | 平均 rMAE | " + " | ".join(c[:4] for c in W.columns) + " |",
              "|" + "---|" * (5 + W.shape[1])]
        for r in A.itertuples():
            L.append(f"| {r.tag} | {r.dir} | {r.desc} | {f(r.MAE)} | {f(r.rMAE)} | " + " | ".join(f(v) for v in W.loc[(r.dir, r.tag)]) + " |")
    old = M[~M.status.str.startswith("现行")]
    L += ["", f"## 非现行版本（{old[['dir', 'tag']].drop_duplicates().shape[0]} 个，详见 manifest.csv）：旧版天气、bug 版等，不参与比较。"]
    open("runs/leaderboard.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"版本 {M[['dir', 'tag']].drop_duplicates().shape[0]} 个，行 {len(M)}；无运行记录的版本 {(M.code == '（无记录）').sum()} 行")
    print("\n".join(L[:40]))
