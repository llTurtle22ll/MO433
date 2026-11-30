#!/usr/bin/env bash
# Bundle the report skeleton, the generated LaTeX tables and every result figure into a
# self-contained zip that can be uploaded to Overleaf ("New Project > Upload Project").
# Overleaf cannot reach files above the project root, so the figures are copied into
# figures/<dataset>/{main,extras,report}/ and the path macros of main.tex are rewritten.
#
#   bash report/make_overleaf.sh            # -> report/overleaf.zip
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:-report/overleaf.zip}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

cp report/main.tex report/references.bib "$STAGE/"
cp -r report/tables "$STAGE/tables"
cp -r report/numbers "$STAGE/numbers"
for ds in stl10 eurosat; do
    for part in main extras report; do
        case $part in
            main)   src="results/$ds/figures" ;;
            extras) src="results/$ds/extras/figures" ;;
            report) src="results/$ds/report/figures" ;;
        esac
        if [ -d "$src" ]; then
            mkdir -p "$STAGE/figures/$ds/$part"
            cp "$src"/*.png "$STAGE/figures/$ds/$part/"
        fi
    done
done

# point the figure macros at the bundled copies
sed -i \
    -e 's|^\\graphicspath{.*}$|\\graphicspath{{figures/stl10/main/}{figures/eurosat/main/}}|' \
    -e 's|^\\newcommand{\\figstl}\[1\]{.*}$|\\newcommand{\\figstl}[1]{figures/stl10/main/#1}|' \
    -e 's|^\\newcommand{\\figeuro}\[1\]{.*}$|\\newcommand{\\figeuro}[1]{figures/eurosat/main/#1}|' \
    -e 's|^\\newcommand{\\figextra}\[2\]{.*}$|\\newcommand{\\figextra}[2]{figures/#1/extras/#2}|' \
    -e 's|^\\newcommand{\\figrep}\[2\]{.*}$|\\newcommand{\\figrep}[2]{figures/#1/report/#2}|' \
    "$STAGE/main.tex"
if grep -q '\.\./results' "$STAGE/main.tex"; then
    echo "main.tex still references ../results; update the sed rules above" >&2
    exit 1
fi

# every figure main.tex includes must be in the bundle
missing=0
while read -r f; do
    [ -f "$STAGE/$f" ] || { echo "missing figure: $f" >&2; missing=1; }
done < <(python3 - "$STAGE/main.tex" <<'PY'
import re, sys
tex = open(sys.argv[1], encoding="utf-8").read()
macros = {"figstl": "figures/stl10/main/{0}", "figeuro": "figures/eurosat/main/{0}"}
for m in re.finditer(r"\\includegraphics(?:\[[^\]]*\])?\{\\(\w+)((?:\{[^}]*\})+)\}", tex):
    args = re.findall(r"\{([^}]*)\}", m.group(2))
    if m.group(1) in macros:
        print(macros[m.group(1)].format(*args))
    elif m.group(1) == "figextra":
        print(f"figures/{args[0]}/extras/{args[1]}")
    elif m.group(1) == "figrep":
        print(f"figures/{args[0]}/report/{args[1]}")
PY
)
[ "$missing" = 0 ] || exit 1

rm -f "$OUT"
OUT_ABS="$(cd "$(dirname "$OUT")" && pwd)/$(basename "$OUT")"
python3 - "$STAGE" "$OUT_ABS" <<'PY'
import sys, zipfile
from pathlib import Path
stage, out = Path(sys.argv[1]), sys.argv[2]
files = sorted(p for p in stage.rglob("*") if p.is_file())
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in files:
        z.write(p, p.relative_to(stage).as_posix())
print(f"{len(files)} files")
PY
echo "wrote $OUT ($(du -h "$OUT" | cut -f1))"
