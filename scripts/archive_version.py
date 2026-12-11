# -*- coding: utf-8 -*-
"""旧版サイトを docs/archive/<tag>/ に保存する（タグ時点の docs/ をそのまま展開）。
各ページに noindex と「アーカイブ版」の帯を入れ、sitemap・検証ファイル・canonical/hreflang は除く。
python scripts/archive_version.py v1.0 [v1.1 ...]   （タグは先に git tag で作っておく）"""
import io, json, os, re, shutil, subprocess, sys, tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://houmianbaogithub.github.io/jepx-forecast/"
DROP = re.compile(r"(^|/)(sitemap\.xml|google[0-9a-f]+\.html|404\.html|CNAME|robots\.txt)$|(^|/)archive/")


def banner(tag, date):
    return (f'<div style="position:sticky;top:0;z-index:999;background:#fff3cd;color:#5c4400;border-bottom:1px solid #e0c36a;'
            f'padding:8px 14px;font:14px/1.5 sans-serif;text-align:center">'
            f'アーカイブ版 {tag}（{date} 時点の保存版・更新されません） · Archived version {tag} ({date}, not updated) · 存档版本 {tag}（{date}，不再更新） — '
            f'<a href="{SITE}" style="color:#0b57d0">最新版 / Latest / 最新版本</a></div>')


def main(tags):
    for tag in tags:
        cl = json.load(open(os.path.join(ROOT, "docs", "data", "changelog.json"), encoding="utf-8"))
        date = next(v["date"] for v in cl["versions"] if v["v"] == tag)  # 公開日（タグのコミット日ではない）
        out = os.path.join(ROOT, "docs", "archive", tag)
        shutil.rmtree(out, ignore_errors=True)
        tar = subprocess.check_output(["git", "archive", "--format=tar", tag, "docs"], cwd=ROOT)
        n = 0
        with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                rel = m.name[len("docs/"):]
                if DROP.search(rel):
                    continue
                dst = os.path.join(out, rel)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                data = tf.extractfile(m).read()
                if rel.endswith(".html"):
                    h = data.decode("utf-8")
                    h = re.sub(r'\s*<link rel="(canonical|alternate)"[^>]*>', "", h)
                    h = re.sub(r"\s*<script[^>]*goatcounter[^>]*></script>", "", h)
                    h = h.replace("<head>", '<head>\n<meta name="robots" content="noindex">', 1)
                    h = re.sub(r'const GC="[^"]*"', 'const GC=""', h)   # アーカイブではアクセスを計測しない
                    h = re.sub(r"(<body[^>]*>)", lambda mm: mm.group(1) + banner(tag, date), h, count=1)
                    data = h.encode("utf-8")
                open(dst, "wb").write(data)
                n += 1
        print(tag, date, n, "files ->", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main(sys.argv[1:])
