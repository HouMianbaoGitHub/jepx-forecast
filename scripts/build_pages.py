# -*- coding: utf-8 -*-
"""言語別ページを生成する（検索エンジン向け）：site/index.template.html → docs/index.html（日本語）, docs/en/, docs/zh/。
各ページに：言語別の <title>・description・canonical・hreflang・OGP・構造化データ（JSON-LD），
画面の固定文言（T 辞書）と「手法」ページ本文を HTML に直接書き込む（JavaScript を実行しないクローラーでも読める）。
あわせて docs/sitemap.xml を出力する。テンプレートか docs/data/method.json を変えたら実行：python scripts/build_pages.py
（node が必要：テンプレート内の T 辞書を評価するため）"""
import html, json, os, re, subprocess, sys, tempfile
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = os.path.join(ROOT, "docs")
BASE = "https://houmianbaogithub.github.io/jepx-forecast/"
LANGS = {"ja": "", "en": "en/", "zh": "zh/"}
LOCALE = {"ja": "ja_JP", "en": "en_US", "zh": "zh_CN"}
LABEL = {"ja": "JA", "en": "EN", "zh": "中文"}
SEO = {
    "ja": dict(title="JEPX スポット価格予測｜翌日・9 エリア・30 分値を毎朝公開",
               desc="日本卸電力取引所（JEPX）スポット市場（一日前市場）の翌日エリアプライスを、9 エリア × 48 コマで毎朝の入札締切前に予測・公開し、"
                    "約定結果で毎日検証しています。Transformer による予測、高価格アラート、バックテスト、予測データのダウンロード（研究目的）。",
               site="JEPX スポット価格 翌日予測"),
    "en": dict(title="JEPX Day-ahead Electricity Price Forecast for Japan | 9 areas, half-hourly",
               desc="Daily forecasts of Japan's JEPX day-ahead (spot) electricity prices for all 9 areas and 48 half-hour slots, published before "
                    "gate closure and scored against the cleared prices every day. Transformer ensemble, high-price alerts, backtests and downloadable data (research).",
               site="JEPX Day-ahead Price Forecast"),
    "zh": dict(title="日本电力现货价格预测｜JEPX 日前市场 9 个供电区、30 分钟电价每日发布",
               desc="每天在申报截止前预测并公开日本卸电力交易所（JEPX）日前现货市场 9 个供电区、48 个时段的电价，并用出清结果逐日评分。"
                    "包括 Transformer 集成模型、高价预警、回测结果和预测数据下载（研究用途）。",
               site="JEPX 日前现货电价预测"),
}


def strings(tpl):
    """テンプレートの `const T={...};` を node で評価し，文字列の項目だけを返す。"""
    m = re.search(r"\nconst T=\{.*?\n\};\n", tpl, re.S)
    js = m.group(0) + "\nconst o={};for(const l in T){o[l]={};for(const k in T[l])if(typeof T[l][k]==='string')o[l][k]=T[l][k];}" \
                      "\nprocess.stdout.write(JSON.stringify(o));"
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as f:
        f.write(js); fn = f.name
    try:
        return json.loads(subprocess.run(["node", fn], capture_output=True, check=True).stdout.decode("utf-8"))
    finally:
        os.remove(fn)


def head(lang):
    s = SEO[lang]; url = BASE + LANGS[lang]; e = html.escape
    alts = "".join(f'<link rel="alternate" hreflang="{"zh-Hans" if l == "zh" else l}" href="{BASE + p}">\n' for l, p in LANGS.items())
    alts += f'<link rel="alternate" hreflang="x-default" href="{BASE}">\n'
    ld = {"@context": "https://schema.org", "@graph": [
        {"@type": "WebSite", "name": s["site"], "url": url, "inLanguage": lang, "description": s["desc"]},
        {"@type": "Dataset", "name": s["title"], "description": s["desc"], "url": url, "inLanguage": lang, "isAccessibleForFree": True,
         "keywords": ["JEPX", "electricity price forecast", "day-ahead market", "Japan", "spot price", "電力価格予測", "スポット市場", "电价预测"],
         "spatialCoverage": {"@type": "Place", "name": "Japan"}, "temporalCoverage": "2025-12-06/..",
         "variableMeasured": "JEPX day-ahead area price forecast (JPY/kWh, 9 areas x 48 half-hour slots)",
         "distribution": [{"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": BASE + "data/forecast_latest.json"}]}]}
    root = "../" if LANGS[lang] else ""
    return (f'<title>{e(s["title"])}</title>\n<meta name="description" content="{e(s["desc"])}">\n'
            f'<link rel="canonical" href="{url}">\n{alts}'
            f'<meta property="og:type" content="website">\n<meta property="og:site_name" content="{e(s["site"])}">\n'
            f'<meta property="og:title" content="{e(s["title"])}">\n<meta property="og:description" content="{e(s["desc"])}">\n'
            f'<meta property="og:url" content="{url}">\n<meta property="og:image" content="{BASE}og.png">\n'
            f'<meta property="og:locale" content="{LOCALE[lang]}">\n'
            + "".join(f'<meta property="og:locale:alternate" content="{LOCALE[l]}">\n' for l in LANGS if l != lang)
            + f'<meta name="twitter:card" content="summary_large_image">\n<meta name="twitter:title" content="{e(s["title"])}">\n'
            f'<meta name="twitter:description" content="{e(s["desc"])}">\n<meta name="twitter:image" content="{BASE}og.png">\n'
            f'<script type="application/ld+json">{json.dumps(ld, ensure_ascii=False)}</script>\n'
            f'<script>window.PAGE_LANG="{lang}";window.ROOT="{root}";</script>')


def main():
    tpl = open(os.path.join(ROOT, "site", "index.template.html"), encoding="utf-8").read()
    T = strings(tpl)
    method = json.load(open(os.path.join(DOCS, "data", "method.json"), encoding="utf-8"))
    for lang, sub in LANGS.items():
        root = "../" if sub else ""
        links = "".join(f'<a href="{root + LANGS[l] or "./"}" hreflang="{"zh-Hans" if l == "zh" else l}" lang="{l}"'
                        f'{" class=\"on\"" if l == lang else ""}>{LABEL[l]}</a>' for l in LANGS)
        p = tpl.replace("<!--SEO-->", head(lang)).replace("{{LANG}}", "zh-Hans" if lang == "zh" else lang).replace("{{LANGLINKS}}", links).replace("{{HOMEPAGE}}", "https://houmianbaogithub.github.io/" + {"en": "", "zh": "zh/", "ja": "ja/"}[lang])
        # 固定文言を先に書き込む（空の data-i18n 要素だけ）
        p = re.sub(r'(<[a-z0-9]+[^>]*\bdata-i18n="([A-Za-z0-9_]+)"[^>]*>)(</)',
                   lambda m: m.group(1) + html.escape(T[lang].get(m.group(2), "")) + m.group(3), p)
        p = p.replace('<div class="prose" id="method-body"></div>', f'<div class="prose" id="method-body">{method.get(lang, "")}</div>')
        d = os.path.join(DOCS, sub); os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "index.html"), "w", encoding="utf-8", newline="\n").write(p)
        print(f"{lang}: {os.path.relpath(os.path.join(d, 'index.html'), ROOT)} {len(p):,} bytes")
    today = date.today().isoformat()
    alt = "".join(f'    <xhtml:link rel="alternate" hreflang="{"zh-Hans" if l == "zh" else l}" href="{BASE + p}"/>\n' for l, p in LANGS.items())
    urls = "".join(f"  <url>\n    <loc>{BASE + p}</loc>\n    <lastmod>{today}</lastmod>\n    <changefreq>daily</changefreq>\n{alt}  </url>\n" for p in LANGS.values())
    open(os.path.join(DOCS, "sitemap.xml"), "w", encoding="utf-8", newline="\n").write(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        f'xmlns:xhtml="http://www.w3.org/1999/xhtml">\n{urls}</urlset>\n')
    print("sitemap.xml")


if __name__ == "__main__":
    main()
