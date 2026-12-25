# -*- coding: utf-8 -*-
"""三台机器 + 本地的结果文件总目录（2026-12-13）。
research/machines/{gpu,bigmem,aoba}/ 是各机器结果目录的原样镜像（不改文件名、不合并，保留来源）；
本地 research/xp/ 原地不动。本脚本只读，生成：
  research/machines/manifest.csv  每个文件一行：机器、相对路径、文件夹、类别、大小、修改时间、md5
  research/machines/INDEX.md      按类别 → 文件夹 → 各机器的文件数/大小、日志中提到它的实验编号、跨机器一致性
用法：python archive_index.py [--no-md5]"""
import csv, hashlib, os, re, sys, time
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARCH = os.path.join(ROOT, "machines")
SOURCES = {  # 机器 → 镜像中的 xp 目录（结果文件夹所在处）
    "local": os.path.join(ROOT, "xp"),
    "gpu": os.path.join(ARCH, "gpu", "xp"),
    "bigmem": os.path.join(ARCH, "bigmem", "xp"),
    "aoba": os.path.join(ARCH, "aoba", "stk", "xp"),
}
EXTRA = {  # 不在 xp 下、但也保留的部分（只统计，不归类）
    "gpu": ["history", "out"], "bigmem": ["fund", "hv_tmp"], "aoba": ["xp"],
}
CATS = [  # (类别, 文件夹名正则, 说明)
    ("1 主模型第一层（Transformer）", r"^(out|out_vst|out_p3|out_nb|out_skip|out_arch|out_abl|out_sys|out_win|out_st|out_area|out_fn|out_hiw|out_baseD|out_baseL|out_stage1|out_bug|out_hybrid|out_sg)$",
     "TF 各版本的逐日预测：原版、asinh r30（vst）、P3 成员、相邻区域、消融、系统价目标、窗口、结构 token 等"),
    ("2 Transformer 调参", r"^(out_hp|out_hp2|out_hp2c|out_e71b)$", "E71 等超参数搜索与前 3 组回测"),
    ("3 修正层与最终流程", r"^(out_split|out_final|out_edge|out_hens|out_hens_oos|out_qra|out_d2)$",
     "XGBoost 修正层（含分位数、超越概率）、bias+floor 最终结果、联络线调和、组合、QRA、d2 stack"),
    ("4 对比基准模型", r"^(out_lear|out_lear_fc|out_lear_d1|out_dnn|out_dnn_smoke|out_epf|out_epf_smoke|out_bench|out_bench_lear|out_nf|out_nf_smoke)$",
     "LEAR、DNN（Lago）、epftoolbox、各种基准、NBEATSx / TFT（neuralforecast）"),
    ("5 结构模型与基本面", r"^(out_struct|struct|out_fund|fund)$", "供需曲线平移结构模型（E34–E39）、基本面"),
    ("6 网站模型回测与高价预警", r"^(out_fc|out_spike)$", "网站流程回测、高价预警 XGB（E22、E89）"),
    ("7 输入数据", r"^data$", "JEPX、天气、OCCTO、曲线等输入（JEPX 原始数据不得再分发）"),
    ("8 运行记录与日志", r"^(runs|logs_.*|bench)$", "run.json、manifest、journal、各作业日志"),
]


def cat_of(folder):
    for c, pat, _ in CATS:
        if re.match(pat, folder): return c
    return "9 其他（待归类）"


def md5(p, on):
    if not on: return ""
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def main():
    do_md5 = "--no-md5" not in sys.argv
    journal = open(os.path.join(ROOT, "xp", "runs", "journal.md"), encoding="utf-8").read()
    secs = re.split(r"\n(?=#{2,3} )", journal)
    rows = []
    for m, base in SOURCES.items():
        if not os.path.isdir(base): print("缺少", m, base); continue
        for top in sorted(os.listdir(base)):
            p = os.path.join(base, top)
            if not os.path.isdir(p) or top in ("__pycache__", ".git") or top.startswith("env"): continue
            for dp, dn, fn in os.walk(p):
                dn[:] = [d for d in dn if d not in ("__pycache__", ".git")]
                for f in fn:
                    fp = os.path.join(dp, f); st = os.stat(fp)
                    rows.append(dict(machine=m, path=os.path.relpath(fp, base).replace("\\", "/"), folder=top, category=cat_of(top),
                                     size=st.st_size, mtime=time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime)), md5=md5(fp, do_md5)))
    with open(os.path.join(ARCH, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # 汇总
    agg = defaultdict(lambda: [0, 0, "9999", "0000"])
    for r in rows:
        a = agg[(r["category"], r["folder"], r["machine"])]; a[0] += 1; a[1] += r["size"]; a[2] = min(a[2], r["mtime"]); a[3] = max(a[3], r["mtime"])
    bypath = defaultdict(dict)
    for r in rows: bypath[(r["folder"], r["path"])][r["machine"]] = r["md5"]
    cons = defaultdict(lambda: [0, 0, 0])  # 文件夹 → [多机同名, 内容一致, 内容不同]
    for (fo, _), d in bypath.items():
        if len(d) > 1:
            c = cons[fo]; c[0] += 1
            if do_md5: c[1 if len(set(d.values())) == 1 else 2] += 1
    out = ["# JEPX 研究结果总目录", "",
           f"生成：{time.strftime('%Y-%m-%d %H:%M')}，脚本 research/xp/archive_index.py。共 {len(rows)} 个文件，{sum(r['size'] for r in rows) / 2**30:.2f} GB。",
           "", "- 位置：`research/machines/{gpu,bigmem,aoba}/` 是三台机器结果目录的原样镜像；本地结果仍在 `research/xp/`。",
           "- 同名文件在不同机器上可能内容不同（例如 xgboost 版本不同），引用结果时请写明机器；表中\"跨机器\"列给出同名文件数 / 内容一致 / 内容不同。",
           "- 每个文件的大小、时间、md5 见 `manifest.csv`。", ""]
    folders = sorted({(k[0], k[1]) for k in agg})
    for c in sorted({k[0] for k in folders}):
        desc = next((d for cc, _, d in CATS if cc == c), "")
        out += [f"## {c}", "", desc, "", "| 文件夹 | 机器 | 文件数 | 大小 MB | 时间范围 | 跨机器（同名/一致/不同） | 日志中提到的实验 |", "|---|---|---|---|---|---|---|"]
        for cc, fo in folders:
            if cc != c: continue
            exps = sorted({re.match(r"#{2,3} (E\d+[a-z]?|[^\s（(]+)", s).group(1) for s in secs if re.search(rf"\b{re.escape(fo)}\b", s) and re.match(r"#{2,3} ", s)},
                          key=lambda x: (len(x), x))
            for m in SOURCES:
                if (c, fo, m) not in agg: continue
                n, sz, t0, t1 = agg[(c, fo, m)]
                co = cons.get(fo); cs = f"{co[0]}/{co[1]}/{co[2]}" if co else "—"
                out.append(f"| {fo} | {m} | {n} | {sz / 2**20:.1f} | {t0[:10]}〜{t1[:10]} | {cs} | {', '.join(exps[:12]) + (' …' if len(exps) > 12 else '')} |")
        out.append("")
    ex = []
    for m, ds in EXTRA.items():
        for d in ds:
            p = os.path.join(ARCH, m, d)
            if os.path.isdir(p):
                n = sum(len(f) for _, _, f in os.walk(p)); ex.append(f"| {m} | {d} | {n} |")
    if ex: out += ["## 其他保留目录（不在 xp 下）", "", "| 机器 | 目录 | 文件数 |", "|---|---|---|"] + ex + [""]
    open(os.path.join(ARCH, "INDEX.md"), "w", encoding="utf-8").write("\n".join(out))
    print(f"{len(rows)} files -> manifest.csv, INDEX.md")


if __name__ == "__main__":
    main()
