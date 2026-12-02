# ruff: noqa: E501  (SVG markup reads better on one line)
"""Charts for the defense deck (docs/presentation*.html) from the measured JSON files.

    python scripts/slide_charts.py            # -> docs/charts/*.svg (en + uk)

Inline-ready SVG that uses the deck's CSS variables (--ink, --muted, --accent, ...), so the
charts follow the light/dark theme like the rest of the slides. Paste the <svg> into a slide.
Inputs: data/bench/spark_scaling_*.json (scripts/bench_spark.py) and data/lake/*.json
(python -m svs.spark run / knn).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from svs.config import get_settings

OUT = Path(__file__).parents[1] / "docs" / "charts"

TEXT = {
    "en": {
        "cores": "cores (Spark local mode)",
        "speedup": "× faster than realtime",
        "ideal": "ideal (linear)",
        "mnt_c": "videos on C: (WSL 9P disk)",
        "linux_disk": "videos on the Linux disk",
        "linux_1thread": "Linux disk, 1 decoder thread per task",
        "stages": "Full run: 10,000 videos, stage by stage",
        "s": "s",
        "vectors": "vectors in the index",
        "latency": "ms per query (p50, one query at a time)",
        "exact": "exact (brute force)",
        "hnsw": "HNSW",
        "int8": "HNSW + int8",
        "recall": "recall",
    },
    "uk": {
        "cores": "ядра (Spark, local mode)",
        "speedup": "× швидше за реальний час",
        "ideal": "ідеал (лінійне)",
        "mnt_c": "відео на C: (диск WSL через 9P)",
        "linux_disk": "відео на Linux-диску",
        "linux_1thread": "Linux-диск, 1 потік декодера на задачу",
        "stages": "Повний прогін: 10 000 відео по етапах",
        "s": "с",
        "vectors": "векторів в індексі",
        "latency": "мс на запит (p50, по одному запиту)",
        "exact": "точний (перебір)",
        "hnsw": "HNSW",
        "int8": "HNSW + int8",
        "recall": "recall",
    },
}
SERIES = [("mnt_c", "var(--warn)", "6 5"), ("linux_disk", "var(--accent)", ""),
          ("linux_1thread", "var(--good)", "")]  # fmt: skip

STYLE = """<style>
    .ax { stroke: var(--line-strong); stroke-width: 1.2; }
    .grid { stroke: var(--line); stroke-width: 1; }
    .lbl { fill: var(--muted); font-size: 13px; font-weight: 500; }
    .ttl { fill: var(--ink); font-size: 14px; font-weight: 600; }
    .val { fill: var(--ink); font-size: 13px; font-weight: 600; }
  </style>"""


def scaling_svg(runs: dict[str, list[dict]], lang: str) -> str:
    """Throughput (x realtime) against cores, one line per setup, plus the ideal line from the
    best setup's single core. Absolute throughput, not speedup over each line's own 1-core run:
    a faster baseline would otherwise look like worse scaling."""
    t = TEXT[lang]
    w, h, left, right, top, bottom = 1100, 400, 80, 360, 20, 60
    cores = sorted({r["cores"] for rows in runs.values() for r in rows})
    peak = max(r["x_realtime"] for rows in runs.values() for r in rows)
    ymax = int(math.ceil(peak * 1.25 / 200) * 200)
    xs = {c: left + (w - left - right) * math.log2(c) / math.log2(max(cores)) for c in cores}

    def y(v: float) -> float:
        return top + (h - top - bottom) * (1 - min(v, ymax) / ymax)

    out = [f'<svg class="diagram" viewBox="0 0 {w} {h}" role="img" aria-label="{t["speedup"]}">',
           STYLE]  # fmt: skip
    for v in range(0, ymax + 1, 200):
        out.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        )
        out.append(
            f'<text class="lbl" x="{left - 12}" y="{y(v) + 4:.1f}" text-anchor="end">{v}×</text>'
        )
    for c in cores:
        out.append(
            f'<text class="lbl" x="{xs[c]:.1f}" y="{h - bottom + 22}" text-anchor="middle">{c}</text>'
        )
    out.append(f'<line class="ax" x1="{left}" x2="{w - right}" y1="{y(0)}" y2="{y(0)}"/>')
    out.append(
        f'<text class="lbl" x="{(left + w - right) / 2}" y="{h - 12}" text-anchor="middle">{t["cores"]}</text>'
    )
    out.append(f'<text class="lbl" x="{left}" y="{top - 4}">{t["speedup"]}</text>')

    best = runs.get("linux_1thread") or next(iter(runs.values()))
    base = best[0]["x_realtime"] / best[0]["cores"]
    ideal_pts = [c for c in cores if base * c <= ymax]
    if len(ideal_pts) < len(cores):  # continue to where the line leaves the chart
        ideal_pts.append(ymax / base)
    ideal_xy = [(left + (w - left - right) * math.log2(c) / math.log2(max(cores)), y(base * c))
                for c in ideal_pts]  # fmt: skip
    ideal = " ".join(f"{px:.1f},{py:.1f}" for px, py in ideal_xy)
    out.append(
        f'<polyline points="{ideal}" fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="3 6"/>'
    )

    legend_y = top + 10
    lx = w - right + 70
    out.append(
        f'<line x1="{lx}" x2="{lx + 34}" y1="{legend_y}" y2="{legend_y}" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="3 6"/>'
    )
    out.append(f'<text class="lbl" x="{lx + 44}" y="{legend_y + 4}">{t["ideal"]}</text>')
    for k, (key, color, dash) in enumerate(SERIES):
        rows = runs.get(key)
        if not rows:
            continue
        pts = [(r["cores"], r["x_realtime"]) for r in rows]
        poly = " ".join(f"{xs[c]:.1f},{y(v):.1f}" for c, v in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(
            f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.6"{da}/>'
        )
        for c, v in pts:
            out.append(f'<circle cx="{xs[c]:.1f}" cy="{y(v):.1f}" r="4.5" fill="{color}"/>')
        c, v = pts[-1]
        out.append(f'<text class="val" x="{xs[c] + 10:.1f}" y="{y(v) + 5:.1f}">{v:.0f}×</text>')
        ly = legend_y + 30 * (k + 1)
        out.append(
            f'<line x1="{lx}" x2="{lx + 34}" y1="{ly}" y2="{ly}" stroke="{color}" stroke-width="2.6"{da}/>'
        )
        out.append(f'<text class="lbl" x="{lx + 44}" y="{ly + 4}">{t[key]}</text>')
    out.append("</svg>")
    return "\n".join(out)


def stages_svg(report: dict, lang: str) -> str:
    """Horizontal bars: seconds per pipeline stage of the full run."""
    t = TEXT[lang]
    names = {
        "en": ["1 · decode + frames (CPU)", "2 · CLIP embeddings (GPU)", "3 · upsert to Qdrant"],
        "uk": ["1 · декодування + кадри (CPU)", "2 · вектори CLIP (GPU)", "3 · запис у Qdrant"],
    }[lang]
    vals = [report.get("stage1_segments_s", 0), report.get("stage2_embed_s", 0),
            report.get("stage3_load_s", 0)]  # fmt: skip
    w, left, bar_h, gap = 1100, 300, 34, 22
    h = 40 + len(vals) * (bar_h + gap)
    scale = (w - left - 120) / max(vals)
    out = [f'<svg class="diagram" viewBox="0 0 {w} {h}" role="img" aria-label="{t["stages"]}">',
           STYLE]  # fmt: skip
    colors = ["var(--accent)", "var(--good)", "var(--warn)"]
    for k, (name, v) in enumerate(zip(names, vals, strict=True)):
        yy = 20 + k * (bar_h + gap)
        out.append(f'<text class="ttl" x="0" y="{yy + bar_h / 2 + 5}">{name}</text>')
        out.append(
            f'<rect x="{left}" y="{yy}" width="{max(v * scale, 2):.1f}" height="{bar_h}" rx="8" fill="{colors[k]}" opacity="0.85"/>'
        )
        out.append(
            f'<text class="val" x="{left + v * scale + 12:.1f}" y="{yy + bar_h / 2 + 5}">{v:.0f} {t["s"]}</text>'
        )
    out.append("</svg>")
    return "\n".join(out)


def latency_svg(report: dict, lang: str, ef: int = 128) -> str:
    """p50 search latency against index size: exact grows with the index, HNSW barely moves."""
    t = TEXT[lang]
    sizes = report["sizes"]
    lines = [("exact", "exact", "var(--warn)", "6 5"), (f"hnsw_ef{ef}", "hnsw", "var(--accent)", ""),
             (f"int8_ef{ef}", "int8", "var(--good)", "")]  # fmt: skip
    w, h, left, right, top, bottom = 1100, 400, 80, 360, 24, 60
    peak = max(s["modes"][k]["p50_ms"] for s in sizes for k, *_ in lines)
    step = 10 if peak <= 60 else 20 if peak <= 120 else 50
    ymax = int(math.ceil(peak * 1.15 / step) * step)
    nmax = sizes[-1]["vectors"]  # linear x: exact search is then a straight line
    xs = [left + (w - left - right) * s["vectors"] / nmax for s in sizes]

    def y(v: float) -> float:
        return top + (h - top - bottom) * (1 - v / ymax)

    out = [f'<svg class="diagram" viewBox="0 0 {w} {h}" role="img" aria-label="{t["latency"]}">',
           STYLE]  # fmt: skip
    for v in range(0, ymax + 1, step):
        out.append(
            f'<line class="grid" x1="{left}" x2="{w - right}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>'
        )
        out.append(
            f'<text class="lbl" x="{left - 12}" y="{y(v) + 4:.1f}" text-anchor="end">{v}</text>'
        )
    for x, s in zip(xs, sizes, strict=True):
        label = f"{s['vectors'] / 1000:.0f}{'тис.' if lang == 'uk' else 'k'}"
        out.append(
            f'<text class="lbl" x="{x:.1f}" y="{h - bottom + 22}" text-anchor="middle">{label}</text>'
        )
    out.append(f'<line class="ax" x1="{left}" x2="{w - right}" y1="{y(0)}" y2="{y(0)}"/>')
    out.append(
        f'<text class="lbl" x="{(left + w - right) / 2}" y="{h - 12}" text-anchor="middle">{t["vectors"]}</text>'
    )
    out.append(f'<text class="lbl" x="{left}" y="{top - 8}">{t["latency"]}</text>')
    lx, ly0 = w - right + 70, top + 10
    for k, (key, name, color, dash) in enumerate(lines):
        pts = [(x, s["modes"][key]["p50_ms"]) for x, s in zip(xs, sizes, strict=True)]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        poly = " ".join(f"{x:.1f},{y(v):.1f}" for x, v in pts)
        out.append(
            f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.6"{da}/>'
        )
        for x, v in pts:
            out.append(f'<circle cx="{x:.1f}" cy="{y(v):.1f}" r="4.5" fill="{color}"/>')
        x, v = pts[-1]
        dy = {"exact": -10, "hnsw": -26}.get(name, -8)
        out.append(
            f'<text class="val" x="{x + 10:.1f}" y="{y(v) + dy:.1f}">{v:.1f} ms</text>'.replace(
                " ms<", " мс<" if lang == "uk" else " ms<"
            )
        )
        rec = sizes[-1]["modes"][key]["recall"]
        ly = ly0 + 30 * k
        out.append(
            f'<line x1="{lx}" x2="{lx + 34}" y1="{ly}" y2="{ly}" stroke="{color}" stroke-width="2.6"{da}/>'
        )
        extra = "" if key == "exact" else f" · {t['recall']} {rec * 100:.1f} %"
        out.append(f'<text class="lbl" x="{lx + 44}" y="{ly + 4}">{t[name]}{extra}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main() -> None:
    s = get_settings()
    bench = s.data_dir / "bench"
    runs = {}
    for key, *_ in SERIES:
        f = bench / f"spark_scaling_{key}.json"
        if f.exists():
            runs[key] = json.loads(f.read_text("utf-8"))["runs"]
    report_file = s.data_dir / "lake" / "run_report.json"
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in TEXT:
        if runs:
            (OUT / f"scaling.{lang}.svg").write_text(scaling_svg(runs, lang), encoding="utf-8")
        if report_file.exists():
            report = json.loads(report_file.read_text("utf-8"))
            (OUT / f"stages.{lang}.svg").write_text(stages_svg(report, lang), encoding="utf-8")
    scale_file = s.data_dir / "lake" / "search_scale.json"
    if scale_file.exists():
        scale = json.loads(scale_file.read_text("utf-8"))
        if len(scale.get("sizes", [])) > 1:
            for lang in TEXT:
                (OUT / f"latency.{lang}.svg").write_text(latency_svg(scale, lang), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
