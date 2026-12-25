# -*- coding: utf-8 -*-
"""E73 OMIE 跨市场验证 · 数据整理（源：OMIE www.omie.es，原始文件不再分发）。
输入 RAW/curva_pbc_uof/curva_pbc_uof_YYYYMM.zip（逐单元申报 O / 成交 C 曲线）、RAW/marginalpdbc/（出清价）。
输出 OUT/omie_hourly.csv：date, period, n_per（24 或 96）, price（官方出清价，缺则 NaN）, p_match（成交卖曲线最高价）,
  v_match（成交卖量 MW）, p_off_at_v（全部申报卖曲线在 v_match 处的价）, p_offS_at_v（只用简单报价 S，2025-10 起才有类型列）；
  以及申报卖曲线 OUT/sell_curves_YYYY.npz：对每个 (date, period) 存 (cumvol, price) 阶梯（float32，按价格升序）。
  只保存卖方；买方存总申报量与成交量。
python omie_prep.py RAW OUT [nproc]"""
import sys, os, io, re, zipfile, glob, numpy as np, pandas as pd
from multiprocessing import Pool

RAW, OUT = sys.argv[1], sys.argv[2]; NP = int(sys.argv[3]) if len(sys.argv) > 3 else 12
os.makedirs(OUT, exist_ok=True)


def per_index(s):
    s = str(s)
    if s.isdigit(): return int(s)
    m = re.match(r"H(\d+)Q(\d)", s); return (int(m[1]) - 1) * 4 + int(m[2])


def parse_day(raw):
    txt = raw.decode("latin1").splitlines()
    hdr = txt[2].split(";"); ncol = 9 if "Tipolog" in txt[2] else 8
    rows = [l.split(";")[:ncol] for l in txt[3:] if l.count(";") >= ncol - 1 and l[:1] not in ("", "*")]
    df = pd.DataFrame(rows, columns=["per", "date", "cty", "unit", "side", "q", "p", "oc", "typ"][:ncol])
    df = df[df.per != ""]
    num = lambda s: pd.to_numeric(s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    df["q"] = num(df.q); df["p"] = num(df.p); df["k"] = df.per.map(per_index)
    if ncol == 8: df["typ"] = ""
    return df


def step_price(cv, pr, v):
    i = np.searchsorted(cv, v, side="left"); return float(pr[min(i, len(pr) - 1)]) if len(pr) else np.nan


def do_month(zp):
    out, curves = [], {}
    with zipfile.ZipFile(zp) as z:
        for nm in sorted(z.namelist()):
            try: df = parse_day(z.read(nm))
            except Exception as e:
                print("parse fail", nm, e, flush=True); continue
            date = pd.to_datetime(df.date.iloc[0], dayfirst=True).date(); nper = int(df.k.max())
            for k, g in df.groupby("k"):
                o = g[g.oc == "O"]; c = g[g.oc == "C"]
                so = o[o.side == "V"].sort_values("p"); cv = so.q.cumsum().values.astype(np.float32); pr = so.p.values.astype(np.float32)
                sc = c[(c.side == "V") & (~c.typ.str.contains("FR"))]
                vm = float(sc.q.sum()); pm = float(sc.p.max()) if len(sc) else np.nan
                sS = so[so.typ == "S"] if (so.typ == "S").any() else None
                pS = step_price(sS.q.cumsum().values, sS.p.values, vm) if sS is not None else np.nan
                out.append(dict(date=str(date), period=int(k), n_per=nper, p_match=pm, v_match=vm,
                                p_off_at_v=step_price(cv, pr, vm), p_offS_at_v=pS,
                                buy_off=float(o[o.side == "C"].q.sum()), sell_off=float(cv[-1]) if len(cv) else np.nan))
                curves[f"{date}_{k}"] = np.stack([cv, pr])
    return out, curves


if __name__ == "__main__":
    zips = sorted(glob.glob(os.path.join(RAW, "curva_pbc_uof", "curva_pbc_uof_*.zip")))
    rows, byyear = [], {}
    with Pool(NP) as pool:
        for i, (o, cv) in enumerate(pool.imap(do_month, zips)):
            rows += o
            for key, a in cv.items(): byyear.setdefault(key[:4], {})[key] = a
            print(f"{i + 1}/{len(zips)} {os.path.basename(zips[i])} rows {len(o)}", flush=True)
    H = pd.DataFrame(rows)
    # 官方出清价
    pr = []
    for f in glob.glob(os.path.join(RAW, "marginalpdbc", "*")):
        blobs = []
        if f.endswith(".zip"):
            with zipfile.ZipFile(f) as z: blobs = [z.read(n) for n in z.namelist()]
        else: blobs = [open(f, "rb").read()]
        for b in blobs:
            for l in b.decode("latin1").splitlines()[1:]:
                p = l.split(";")
                if len(p) >= 5 and p[0].isdigit():
                    pr.append((f"{p[0]}-{int(p[1]):02d}-{int(p[2]):02d}", int(p[3]), float(p[4])))
    P = pd.DataFrame(pr, columns=["date", "period", "price"]).drop_duplicates(["date", "period"])
    H = H.merge(P, on=["date", "period"], how="left").sort_values(["date", "period"])
    H.to_csv(os.path.join(OUT, "omie_hourly.csv"), index=False)
    for y, d in byyear.items():
        np.savez_compressed(os.path.join(OUT, f"sell_curves_{y}.npz"), **d)
    ok = H.dropna(subset=["price"])
    print("rows", len(H), "with price", len(ok), "| |p_match-price| mean", round((ok.p_match - ok.price).abs().mean(), 3),
          "| |p_off_at_v-price| mean", round((ok.p_off_at_v - ok.price).abs().mean(), 3), flush=True)
    print("ALL DONE", flush=True)
