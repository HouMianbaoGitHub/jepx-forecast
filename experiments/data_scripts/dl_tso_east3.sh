#!/bin/bash
# usage: dl_tso.sh <outdir> <url>...   polite sequential download
UA="Mozilla/5.0 (research data collection)"
out=$1; shift
for u in "$@"; do
  f="$out/$(basename "${u%%\?*}")"
  case "$u" in *\?*) f="$out/$(echo "$u" | sed 's/.*?//; s/[=&]/_/g').zip";; esac
  if [ -s "$f" ]; then continue; fi
  code=$(curl -sL -A "$UA" -o "$f" -w "%{http_code}" "$u")
  echo "$code $(stat -c %s "$f" 2>/dev/null) $u"
  [ "$code" != "200" ] && mv "$f" "$f.err$code"
  sleep 1.5
done
