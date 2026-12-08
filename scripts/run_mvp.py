"""Thin wrapper around run_pipeline + promote outputs contract."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    py = sys.executable
    pipe = ROOT / "scripts" / "run_pipeline.py"
    subprocess.run([py, str(pipe)], cwd=str(ROOT), check=True)
    for name in ("RESEARCH_MEMO.md", "meta.json"):
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, OUT / name)
    # Prefer pipeline_summary as meta if needed
    if not (OUT / "meta.json").exists() and (OUT / "pipeline_summary.json").exists():
        summary = json.loads((OUT / "pipeline_summary.json").read_text(encoding="utf-8"))
        (OUT / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DA3 client segmentation complete →", OUT)


if __name__ == "__main__":
    main()
