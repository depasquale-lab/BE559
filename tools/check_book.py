"""Check the built book for problems that `jb build` does not report.

    jb build .
    python tools/check_book.py                       # check everything
    python tools/check_book.py --clean homework/X.ipynb   # first strip personal metadata from a notebook

Uses only the standard library. Exits with status 1 if there are errors.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE = "https://depasquale-lab.github.io/BE559/"
HTML = ROOT / "_build" / "html"
errors, warnings = [], []


def notebook_text(path):
    return "\n\n".join("".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "markdown")


def clean(path):
    """Colab saves the name and user ID of whoever ran each cell. Remove all per-cell metadata except tags."""
    nb = json.loads(path.read_text())
    for c in nb["cells"]:
        c["metadata"] = {k: v for k, v in c["metadata"].items() if k == "tags"}
    nb["metadata"].pop("widgets", None)
    nb["metadata"]["colab"] = {"provenance": []}
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
    print("cleaned", path)


if "--clean" in sys.argv:
    for name in sys.argv[sys.argv.index("--clean") + 1:]:
        clean(Path(name))

toc = set(re.findall(r"file: (\S+)", (ROOT / "_toc.yml").read_text())) | {"intro"}
pages = [ROOT / "intro.md"] + [p for d in ("appendix", "modules", "lectures", "homework") for p in sorted((ROOT / d).glob("*.*")) if p.suffix in (".md", ".ipynb")]

for page in pages:
    name = page.relative_to(ROOT)
    if str(name.with_suffix("")) not in toc:
        errors.append(f"{name}: not in _toc.yml, but would still be built to a public URL")
    text = page.read_text() if page.suffix == ".md" else notebook_text(page)

    for img in re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text):
        if not img.startswith(("http", "data:", "attachment:")) and not (page.parent / img).exists():
            errors.append(f"{name}: missing image {img}")
    for link in re.findall(re.escape(SITE) + r"[^)\s\"'>]*", text):
        target, _, anchor = link[len(SITE):].partition("#")
        built = HTML / target
        if not built.is_file():
            errors.append(f"{name}: broken link {link}")
        elif anchor and f'id="{anchor}"' not in built.read_text():
            errors.append(f"{name}: no such section {link}")
    if re.search(r"\]\((?!http|#|figures/|attachment:|data:|mailto:)[^)\s]+\.(?:html|md|ipynb)", text):
        errors.append(f"{name}: relative link to another page (use the full {SITE} URL)")

    if page.suffix == ".ipynb":
        nb = json.loads(page.read_text())
        if '"displayName"' in page.read_text():
            warnings.append(f"{name}: has the names/user IDs of people who ran it in Colab (fix with --clean)")
        for i, c in enumerate(nb["cells"]):
            src = "".join(c["source"])
            if c["cell_type"] == "code" and not src.strip():
                errors.append(f"{name} cell {i}: empty code cell (should be '# Your code here')")
            if re.search(r"\b(solution|answer) ?key\b|^\s*#+ *solutions?\b", src, re.I | re.M):
                errors.append(f"{name} cell {i}: looks like it contains a solution")

if not HTML.is_dir():
    errors.append("no _build/html: run `jb build .` first")
else:
    for f in HTML.rglob("*"):
        if re.search(r"archive|_src|CLAUDE|README|exam|quiz|answers|solution", str(f.relative_to(HTML)), re.I) and "_static" not in str(f):
            errors.append(f"_build/html/{f.relative_to(HTML)}: should not be in the public book")

for w in warnings:
    print("warning:", w)
for e in errors:
    print("ERROR:", e)
print(f"{len(pages)} pages checked, {len(errors)} errors, {len(warnings)} warnings")
sys.exit(bool(errors))
