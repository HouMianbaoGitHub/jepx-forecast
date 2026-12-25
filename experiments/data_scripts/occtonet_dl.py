"""Download interconnector CSVs from OCCTO 系統情報サービス 情報ダウンロード (CF01S010C), public, no login.
Usage: python occtonet_dl.py OUTDIR KIND UPD FROM TO STEP_DAYS
  KIND: 05=空容量 翌々日, 06=空容量 翌日, 11=連系線潮流実績, 04=空容量 週間
  UPD : 1=策定 (initial), 2=更新後 (latest update)
"""
import gzip, sys, os, time, json, datetime as dt, urllib.request, urllib.parse, http.cookiejar

out, kind, upd, d0, d1, step = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
os.makedirs(out, exist_ok=True)
BASE = "https://occtonet3.occto.or.jp/public/dfw/RP11/OCCTO/SD/"
cj = http.cookiejar.CookieJar()
op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
op.addheaders = [("User-Agent", "Mozilla/5.0 (research-data-client)")]


def post(path, fields, ajax=False):
    data = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(BASE + path, data=data)
    req.add_header("Content-Type", "application/x-www-form-urlencoded; charset=UTF-8")
    if ajax:
        req.add_header("X-Requested-With", "XMLHttpRequest")
    r = op.open(req, timeout=300)
    return r.read(), r.headers


def session():
    op.open(BASE + "LOGIN_login", timeout=60).read()
    time.sleep(1)
    post("CF01S010C", {"fwExtention.actionType": "reference", "fwExtention.actionSubType": "init",
                       "fwExtention.pathInfo": "CF01S010C", "fwExtention.prgbrh": "0", "fwExtention.formId": "CF01S010P"})
    time.sleep(1)


def fields(sub, a, b, token="", key=""):
    f = [("fwExtention.actionType", "reference"), ("fwExtention.actionSubType", sub),
         ("fwExtention.pagingTargetTable", ""), ("fwExtention.pathInfo", "CF01S010C"),
         ("fwExtention.prgbrh", "0"), ("fwExtention.formId", "CF01S010P"), ("fwExtention.jsonString", ""),
         ("ajaxToken", ""), ("requestToken", token), ("requestTokenBk", ""), ("transitionContextKey", "DEFAULT"),
         ("tabSntk", "0"), ("downloadKey", key), ("rklDataKnd", kind), ("dvlSlashLblUpdaf", upd),
         ("rklNngpFrom", a), ("rklNngpTo", b), ("allTgtRklSectDwld", "Y")]
    f += [(f"rkl{i}", f"{i:02d}") for i in range(1, 16)]
    f += [("areaDataKnd", "22")]
    return f


session()
start = dt.date.fromisoformat(d0); end = dt.date.fromisoformat(d1)
d = start
while d <= end:
    e = min(d + dt.timedelta(days=step - 1), end)
    fn = os.path.join(out, f"rkl_{kind}_{upd}_{d:%Y%m%d}_{e:%Y%m%d}.csv.gz")
    if os.path.exists(fn):
        d = e + dt.timedelta(days=1); continue
    a, b = f"{d:%Y/%m/%d}", f"{e:%Y/%m/%d}"
    for attempt in range(3):
        try:
            txt, _ = post("CF01S010C", fields("ok", a, b), ajax=True)
            j = json.loads(txt)
            if j["root"].get("errMessage"):
                print("ERR", a, b, j["root"]["errMessage"], flush=True); raise SystemExit
            h = j["root"]["bizRoot"]["header"]
            time.sleep(1)
            body, hd = post("CF01S010C", fields("download", a, b, h["requestToken"]["value"], h["downloadKey"]["value"]))
            if b"<html" in body[:500].lower():
                raise RuntimeError("html returned")
            gzip.open(fn, "wb").write(body)
            print(kind, upd, a, b, len(body), flush=True)
            break
        except SystemExit:
            raise
        except Exception as ex:
            print("retry", a, ex, flush=True); time.sleep(10); session()
    time.sleep(2)
    d = e + dt.timedelta(days=1)
