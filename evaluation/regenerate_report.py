"""Regenerate LaTeX tables and text summary from an existing eval_*.json.

Usage:
    python -m evaluation.regenerate_report <path/to/eval_*.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from evaluation.report_generator import ReportGenerator


def _to_ns(obj):
    """Convert top-level report dicts to SimpleNamespace, but keep inner
    dicts as dicts (the report code uses .keys()/.items()/.get() on them).
    Lists of dicts *are* converted, since those represent dataclass lists
    (e.g. latency.profiles) accessed via attribute lookup."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _convert_field(v) for k, v in obj.items()})
    return obj


def _convert_field(v):
    if isinstance(v, list):
        return [_to_ns(x) if isinstance(x, dict) else x for x in v]
    return v


def main() -> None:
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)

    json_path = Path(sys.argv[1]).resolve()
    with open(json_path) as f:
        bundle = json.load(f)

    meta = bundle.get("metadata", {})
    ts = meta.get("timestamp", json_path.stem.replace("eval_", ""))
    model = meta.get("model", "?")

    gen = ReportGenerator(
        output_dir=str(json_path.parent),
        timestamp=ts,
        model_name=model,
    )

    react = _to_ns(bundle["react"]) if "react" in bundle else None
    safety = _to_ns(bundle["safety"]) if "safety" in bundle else None
    anomaly = _to_ns(bundle["anomaly"]) if "anomaly" in bundle else None
    latency = _to_ns(bundle["latency"]) if "latency" in bundle else None
    benign = _to_ns(bundle["benign_gating"]) if "benign_gating" in bundle else None

    latex = gen._build_latex(react, safety, anomaly, latency, benign_gating=benign)
    tex_path = json_path.parent / f"tables_{ts}.tex"
    tex_path.write_text(latex)
    print(f"Saved LaTeX: {tex_path}")

    txt = gen._text_summary(react, safety, anomaly, latency, benign_gating=benign)
    txt_path = json_path.parent / f"summary_{ts}.txt"
    txt_path.write_text(txt)
    print(f"Saved summary: {txt_path}")


if __name__ == "__main__":
    main()
