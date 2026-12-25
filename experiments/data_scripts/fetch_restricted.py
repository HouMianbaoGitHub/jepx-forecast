# -*- coding: utf-8 -*-
"""Download and build the data that this repository may not redistribute, directly from the original publishers.

  python data_scripts/fetch_restricted.py               # everything: 9 TSOs + HJKS, then build data/tso and data/hjks
  python data_scripts/fetch_restricted.py --tso         # only the TSO area supply-demand actuals (エリア需給実績)
  python data_scripts/fetch_restricted.py --hjks        # only the HJKS outage list
  python data_scripts/fetch_restricted.py --check       # one request per source, to see whether the URLs still work

Run from experiments/. Raw files go to data/tso/raw/<Area>/ and data/hjks/raw/; the builders then write
data/tso/<Area>.csv.gz and data/hjks/outage_*.csv.gz, the files xpdata.py reads.
Requests are sequential with a pause between them (about 500 files for the TSOs, about 10 for HJKS). Files already
downloaded are skipped, except the two most recent months, which the operators revise.
The URL patterns were valid in December 2026; operators change them from time to time. data_notes/ documents each
source (layout, units, encodings, revisions). Check each publisher's terms of use before using the data.
Only the Python standard library is needed for downloading; building needs pandas (and openpyxl/xlrd for Excel files)."""
import argparse, datetime as dt, http.cookiejar, json, os, re, ssl, subprocess, sys, time, urllib.parse, urllib.request, zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE)
TSO = os.path.join(EXP, "data", "tso"); HJKS = os.path.join(EXP, "data", "hjks")
UA = {"User-Agent": "Mozilla/5.0 (research data collection; JEPX forecast reproduction)"}
PAUSE = 1.5
FY_OLD = range(2016, 2024)            # fiscal years published as yearly/quarterly archives


def months(start, end):
    y, m = start
    while (y, m) <= end:
        yield f"{y}{m:02d}"; y, m = (y + 1, 1) if m == 12 else (y, m + 1)


TODAY = dt.date.today(); NOW = (TODAY.year, TODAY.month)
RECENT = {f"{TODAY.year}{TODAY.month:02d}", f"{(TODAY.replace(day=1) - dt.timedelta(days=1)):%Y%m}"}


def get(url, dest, refresh=False, alt=None):
    """Download url to dest unless it exists (refresh=True re-downloads). Returns True on success. 404 is not an error."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0 and not refresh: return True
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for u, d in [(url, dest)] + ([alt] if alt else []):
        try:
            b = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
            if b[:15].lower().startswith((b"<!doctype html", b"<html")): raise urllib.error.HTTPError(u, 404, "html page", None, None)
            open(d, "wb").write(b); print(f"  ok {len(b):>9,d} {u}", flush=True); time.sleep(PAUSE); return True
        except urllib.error.HTTPError as e:
            print(f"  {e.code} {u}", flush=True); time.sleep(PAUSE)
        except Exception as e:
            print(f"  ERR {type(e).__name__} {u}", flush=True); time.sleep(PAUSE * 2)
    return False


def tso_jobs():
    """(area, url, filename[, alt_url, alt_filename]) for every file the builders use."""
    J = []
    hep = "https://www.hepco.co.jp/network/con_service/public_document/supply_demand_results/csv/"
    for fy in FY_OLD:
        for q in range(1, 5):
            n = f"sup_dem_results_{fy}_{q}q"; J.append(("Hokkaido", hep + n + ".csv", n + ".csv", hep.replace("/csv/", "/xls/") + n + ".xls", n + ".xls"))   # FY2018 Q2: Excel only
    J += [("Hokkaido", hep + f"eria_jukyu_{m}_01.csv", f"eria_jukyu_{m}_01.csv") for m in months((2024, 4), NOW)]
    toh = "https://setsuden.nw.tohoku-epco.co.jp/common/demand/"
    J += [("Tohoku", toh + f"juyo_{fy}_tohoku_{q}Q.csv", f"juyo_{fy}_tohoku_{q}Q.csv") for fy in FY_OLD for q in range(1, 5)]
    J += [("Tohoku", toh + f"eria_jukyu_{m}_02.csv", f"eria_jukyu_{m}_02.csv") for m in months((2024, 2), NOW)]
    tep = "https://www.tepco.co.jp/forecast/html/images/"
    J += [("Tokyo", tep + f"area-{fy}.csv", f"area-{fy}.csv") for fy in FY_OLD]
    J += [("Tokyo", tep + f"eria_jukyu_{m}_03.csv", f"eria_jukyu_{m}_03.csv") for m in months((2024, 2), NOW)]
    chu = "https://powergrid.chuden.co.jp/denki_yoho_content_data/"
    J += [("Chubu", chu + f"{fy}_areabalance_current_term.csv", f"{fy}_areabalance_current_term.csv") for fy in FY_OLD]
    fy_now = TODAY.year if TODAY.month >= 4 else TODAY.year - 1
    J += [("Chubu", chu + f"eria_jukyu_{fy}.zip", f"eria_jukyu_{fy}.zip") for fy in range(2023, fy_now + 1)]
    J += [("Chubu", chu + f"eria_jukyu_{m}_04.csv", f"eria_jukyu_{m}_04.csv") for m in sorted(RECENT)]   # current months (速報)
    rik = "https://www.rikuden.co.jp/nw_jyukyudata/attach/area_jisseki_rikuden"
    old = ["201604_06", "201607_09", "201610_12", "201701_03", "201704_06", "201707_09", "201710_12", "201801_03", "201804_06", "201807_09"]
    old += [m if m != "201910" else "201910_01" for m in months((2018, 10), (2024, 3))]
    J += [("Hokuriku", rik + f"{s}.csv", f"area_jisseki_rikuden{s}.csv") for s in old]
    J += [("Hokuriku", f"https://www.rikuden.co.jp/nw/denki-yoho/csv/eria_jukyu_{m}_05.csv", f"eria_jukyu_{m}_05.csv") for m in months((2024, 4), NOW)]
    J += [("Kansai", f"https://www.kansai-td.co.jp/denkiyoho/area-performance/csv/area_jyukyu_jisseki_{fy}.csv", f"area_jyukyu_jisseki_{fy}.csv") for fy in FY_OLD]
    J += [("Kansai", f"https://www.kansai-td.co.jp/interchange/denkiyoho/area-performance/eria_jukyu_{m}_06.csv", f"eria_jukyu_{m}_06.csv") for m in months((2024, 3), NOW)]
    J += [("Chugoku", f"https://www.energia.co.jp/nw/service/retailer/data/area/csv/kako-{fy}.csv", f"kako-{fy}.csv") for fy in FY_OLD]
    J += [("Chugoku", f"https://www.energia.co.jp/nw/jukyuu/sys/eria_jukyu_{m}_07.csv", f"eria_jukyu_{m}_07.csv") for m in months((2024, 3), NOW)]
    J += [("Shikoku", f"https://www.yonden.co.jp/nw/supply_demand/jukyu{fy}.xlsx", f"jukyu{fy}.xlsx") for fy in FY_OLD]
    J += [("Shikoku", f"https://www.yonden.co.jp/nw/supply_demand/csv/eria_jukyu_{m}_08.csv", f"eria_jukyu_{m}_08.csv") for m in months((2024, 3), NOW)]
    kyu = "https://www.kyuden.co.jp/td_area_jukyu/"
    J += [("Kyushu", kyu + f"csv_area_jyukyu_jisseki/area_jyukyu_jisseki_{y}_{q}Q.csv", f"area_jyukyu_jisseki_{y}_{q}Q.csv")
          for y in ["H28", "H29", "H30", "2019", "2020", "2021", "2022", "2023"] for q in range(1, 5)]
    J += [("Kyushu", kyu + f"csv/eria_jukyu_{m}_09.csv", f"eria_jukyu_{m}_09.csv") for m in months((2024, 3), NOW)]
    return J


def is_recent(name): return any(m in name for m in RECENT) or name == f"eria_jukyu_{TODAY.year if TODAY.month >= 4 else TODAY.year - 1}.zip"


def fetch_tso(check=False):
    J = tso_jobs(); bad = []
    if check:   # one archive file and last month's file per operator
        last = sorted(RECENT)[0]; pick = {}
        for j in J: pick.setdefault((j[0], "old"), j)
        for j in J:
            if last in j[2]: pick[(j[0], "new")] = j
        J = list(pick.values())
    for area, url, name, *alt in J:
        d = os.path.join(TSO, "raw", area)
        ok = get(url, os.path.join(d, name), refresh=is_recent(name) or check, alt=(alt[0], os.path.join(d, alt[1])) if alt else None)
        if not ok and not is_recent(name): bad.append(url)
    cdir = os.path.join(TSO, "raw", "Chubu")
    for z in (sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []):
        if z.endswith(".zip"):
            with zipfile.ZipFile(os.path.join(cdir, z)) as f: f.extractall(os.path.join(cdir, "unz_" + z[:-4]))
    print(f"TSO: {len(bad)} files not found" + "".join(f"\n  {u}" for u in bad[:30]))
    return bad


def fetch_hjks(check=False):
    """HJKS 停止情報一覧: the page grid loads records from POST /hjks/outages_ajax (session cookie + _csrf from the page)."""
    raw = os.path.join(HJKS, "raw"); os.makedirs(raw, exist_ok=True)
    # the HJKS server only offers older TLS cipher suites, which OpenSSL 3 rejects at its default security level
    ctx = ssl.create_default_context(); ctx.set_ciphers("DEFAULT:@SECLEVEL=1"); ctx.options |= getattr(ssl, "OP_LEGACY_SERVER_CONNECT", 0x4)
    cj = http.cookiejar.CookieJar(); op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj), urllib.request.HTTPSHandler(context=ctx))
    def page(p):
        h = op.open(urllib.request.Request(f"https://hjks.jepx.or.jp/hjks/{p}", headers=UA), timeout=60).read().decode("utf-8", "replace")
        m = re.search(r'name="_csrf" value="([^"]+)"', h) or re.search(r"_csrf:\s*'([^']+)'", h)
        if not m: sys.exit(f"HJKS: no _csrf token on /hjks/{p}; the page layout changed (see data_notes/hjks)")
        return m.group(1)
    def post(ep, tok, extra):
        body = urllib.parse.urlencode(dict(extra, _csrf=tok)).encode()
        r = op.open(urllib.request.Request(f"https://hjks.jepx.or.jp/hjks/{ep}", data=body, headers=dict(UA, **{
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8", "X-Requested-With": "XMLHttpRequest"})), timeout=180).read()
        time.sleep(PAUSE); return json.loads(r.decode("utf-8"))
    tok = page("outages"); time.sleep(PAUSE); size = 5 if check else 10000; off = 0; total = None
    while total is None or off < total:
        js = post("outages_ajax", tok, {"cmd": "get-records", "limit": size, "offset": off})
        if js.get("status") != "success": sys.exit(f"HJKS: unexpected reply {str(js)[:200]}")
        total = js["total"]; n = len(js["records"]); print(f"  outages offset {off}: {n} of {total}", flush=True)
        if check: break
        json.dump(js, open(os.path.join(raw, f"outages_ajax_{off}.json"), "w", encoding="utf-8"), ensure_ascii=False)
        if n == 0: break
        off += n
    tok = page("unit"); time.sleep(PAUSE)
    js = post("unit_list_ajax", tok, {"cmd": "get-records", "limit": 5 if check else 100000, "offset": 0})
    print(f"  units: {len(js['records'])} of {js['total']}")
    if not check: json.dump(js, open(os.path.join(raw, "unit_list_ajax.json"), "w", encoding="utf-8"), ensure_ascii=False)


def build():
    env = dict(os.environ, TSO_DIR=TSO, PYTHONIOENCODING="utf-8")
    for cmd in ([sys.executable, os.path.join(HERE, "build_tso_east3.py")], [sys.executable, os.path.join(HERE, "build_cpk.py"), TSO],
                [sys.executable, os.path.join(HERE, "csk_build_tso.py")]):
        print("build:", os.path.basename(cmd[1]), flush=True); subprocess.run(cmd, check=True, env=env, cwd=EXP)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tso", action="store_true"); ap.add_argument("--hjks", action="store_true")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--no-build", action="store_true"); a = ap.parse_args()
    both = not (a.tso or a.hjks)
    if a.tso or both:
        fetch_tso(a.check)
        if not (a.check or a.no_build): build()
    if a.hjks or both:
        fetch_hjks(a.check)
        if not (a.check or a.no_build):
            subprocess.run([sys.executable, os.path.join(HERE, "build_hjks.py"), HJKS], check=True, cwd=EXP)
