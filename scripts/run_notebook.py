"""Run the notebook (on the Orin) and save it with its outputs (by default into the source notebook itself).

Usage (from the repo root; usually called by `scripts/orin.sh notebook`):
  python scripts/run_notebook.py welch_psd_gpu.ipynb welch_psd_gpu.ipynb
"""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

TIMEOUT_S = 1800                      # per cell; the full measurement cell takes a few minutes
PRIVATE_MARKERS = ("/home/", "home.lan", "192.168.")


def errors_of(nb: nbformat.NotebookNode) -> list[str]:
  "id and error message of every failed cell"
  out = []
  for c in nb.cells:
    for o in c.get("outputs", []):
      if o.get("output_type") == "error":
        out.append(f"{c.id}: {o['ename']}: {o['evalue'][:200]}")
  return out


def private_hits(path: Path) -> list[str]:
  "text in the saved notebook that points to personal data (path, hostname, IP)"
  text = path.read_text(encoding="utf-8")
  return [m for m in PRIVATE_MARKERS if m in text]


def hide_home(nb: nbformat.NotebookNode) -> None:
  "replace the home path with ~ in the text outputs (nsys and Python print it)"
  home = str(Path.home())
  for c in nb.cells:
    for o in c.get("outputs", []):
      if "text" in o:
        o["text"] = o["text"].replace(home, "~")
      if "text/plain" in o.get("data", {}):
        o["data"]["text/plain"] = o["data"]["text/plain"].replace(home, "~")


def run(src: Path, dst: Path) -> int:
  "run src with its own folder as cwd (relative paths such as results/ resolve there), save to dst; 0 = ok"
  if not src.is_file():
    print(f"no such notebook: {src}", file=sys.stderr)
    return 2

  nb = nbformat.read(src, as_version=4)
  client = NotebookClient(nb, timeout=TIMEOUT_S, kernel_name="python3", allow_errors=True,
                          resources={"metadata": {"path": str(src.parent)}})
  client.execute()
  hide_home(nb)
  nbformat.write(nb, dst)
  print(f"written {dst}")

  errs = errors_of(nb)
  for e in errs:
    print(f"error in {e}", file=sys.stderr)
  hits = private_hits(dst)
  if hits:
    print(f"private data in the output: {hits}", file=sys.stderr)
  if errs or hits:
    return 1
  print("0 errors, no private data")
  return 0


def main() -> None:
  if len(sys.argv) != 3:
    print(__doc__, file=sys.stderr)
    sys.exit(2)
  sys.exit(run(Path(sys.argv[1]), Path(sys.argv[2])))


if __name__ == "__main__":
  main()
