"""The cost-quality frontier as server-rendered SVG: no chart library, no JavaScript.

x is cost per 1,000 cases on a log scale (prices span 100x), y is the share of cases that were
nice on every repetition. Filled markers passed every gate rule; hollow markers did not. Identity
comes from the direct name labels and the marker shape, never from color alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from markupsafe import Markup, escape

from .evaluation import ModelSummary

WIDTH, HEIGHT = 1040, 400
LEFT, RIGHT, TOP, BOTTOM = 72, 32, 28, 58
FONT_PX = 12
CHAR_PX = 6.6  # average glyph width of the UI sans at 12px, used to size labels before placing them


@dataclass
class _Box:
    x: float
    y: float
    w: float
    h: float

    def overlaps(self, other: _Box) -> bool:
        return not (self.x + self.w < other.x or other.x + other.w < self.x or self.y + self.h < other.y or other.y + other.h < self.y)


def _fmt_money(value: float) -> str:
    if value >= 100:
        return f"${value:,.0f}"
    if value >= 1:
        return f"${value:.2f}".rstrip("0").rstrip(".") if value >= 10 else f"${value:.2f}"
    if value >= 0.01:
        return f"${value:.2f}"
    return f"${value:.4f}"


def _tick_label(value: float) -> str:
    if value >= 1:
        return f"${value:,.0f}"
    return f"${value:g}"


def frontier_svg(
    summaries: list[ModelSummary],
    *,
    min_pass_rate: float,
    recommended_id: str | None,
    words: dict[str, str],
) -> Markup:
    points = [s for s in summaries if s.cost_per_1k is not None and s.cost_per_1k > 0]
    if not points:
        return Markup('<p class="muted">No successful calls yet, so there is nothing to plot.</p>')

    costs = [s.cost_per_1k for s in points if s.cost_per_1k]
    lo = math.floor(math.log10(min(costs)))
    hi = math.ceil(math.log10(max(costs)))
    if hi - lo < 2:
        lo, hi = lo - 1, hi + (1 if hi - lo < 1 else 0)
    plot_w = WIDTH - LEFT - RIGHT
    plot_h = HEIGHT - TOP - BOTTOM

    def sx(cost: float) -> float:
        return LEFT + (math.log10(cost) - lo) / (hi - lo) * plot_w

    def sy(rate: float) -> float:
        return TOP + (1 - rate) * plot_h

    parts: list[str] = [
        f'<svg class="frontier" viewBox="0 0 {WIDTH} {HEIGHT}" role="group" '
        f'aria-label="Pass rate against cost per 1,000 cases for {len(points)} models" '
        f'font-size="{FONT_PX}" xmlns="http://www.w3.org/2000/svg">'
    ]

    # Gridlines and axes: solid hairlines, recessive.
    for pct in (0, 0.25, 0.5, 0.75, 1.0):
        y = sy(pct)
        parts.append(f'<line class="grid" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y:.1f}" y2="{y:.1f}"/>')
        parts.append(f'<text class="tick" x="{LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{pct:.0%}</text>')
    for exp in range(lo, hi + 1):
        value = 10.0**exp
        x = sx(value)
        parts.append(f'<line class="grid" x1="{x:.1f}" x2="{x:.1f}" y1="{TOP}" y2="{TOP + plot_h}"/>')
        parts.append(f'<text class="tick" x="{x:.1f}" y="{TOP + plot_h + 18}" text-anchor="middle">{_tick_label(value)}</text>')
    parts.append(f'<line class="axis" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{TOP + plot_h}" y2="{TOP + plot_h}"/>')
    parts.append(
        f'<text class="axis-title" x="{LEFT + plot_w / 2:.1f}" y="{HEIGHT - 12}" text-anchor="middle">'
        "Cost per 1,000 cases (log scale)</text>"
    )
    parts.append(
        f'<text class="axis-title" transform="translate(16 {TOP + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle">'
        f"{escape(words['nice'])} on every repetition</text>"
    )

    # The pass-rate bar: a dashed reference line that names itself.
    bar_y = sy(min_pass_rate)
    parts.append(f'<line class="reference" x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{bar_y:.1f}" y2="{bar_y:.1f}"/>')
    parts.append(
        f'<text class="reference-label" x="{WIDTH - RIGHT}" y="{bar_y - 6:.1f}" text-anchor="end">'
        f"Pass-rate bar {min_pass_rate:.0%}</text>"
    )

    # Markers first, so labels can avoid them.
    placed: list[_Box] = [_Box(WIDTH - RIGHT - 130, bar_y - 20, 130, 16)]
    coords = {s.model_id: (sx(s.cost_per_1k or 1), sy(s.pass_rate)) for s in points}
    for x, y in coords.values():
        placed.append(_Box(x - 7, y - 7, 14, 14))

    marker_parts: list[str] = []
    label_parts: list[str] = []
    for s in sorted(points, key=lambda p: (p.model_id != recommended_id, -p.pass_rate)):
        x, y = coords[s.model_id]
        status = words["on_list"] if s.on_nice_list else words["off_list"]
        consistency = "not measured" if s.consistency is None else f"{s.consistency:.0%}"
        p95 = "n/a" if s.p95_ms is None else f"{s.p95_ms / 1000:.1f}s"
        description = (
            f"{s.label}: {s.pass_rate:.0%} {words['nice'].lower()} on every repetition, "
            f"{_fmt_money(s.cost_per_1k or 0)} per 1,000 cases, consistency {consistency}, p95 {p95}. {status}."
        )
        recommended = s.model_id == recommended_id
        cls = "point passed" if s.on_nice_list else "point failed"
        if recommended:
            cls += " recommended"
        radius = 7 if recommended else 5.5
        marker_parts.append(
            f'<g class="{cls}" tabindex="0" role="img" aria-label="{escape(description)}">'
            f"<title>{escape(description)}</title>"
            f'<circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="14"/>'
            f'<circle class="ring" cx="{x:.1f}" cy="{y:.1f}" r="{radius + 2}"/>'
            f'<circle class="mark" cx="{x:.1f}" cy="{y:.1f}" r="{radius}"/>'
            "</g>"
        )

        lines = [s.label]
        if recommended:
            lines.append(words["recommended"])
        width = max(len(line) for line in lines) * CHAR_PX
        height = 15 * len(lines)
        candidates = [
            (x + 12, y - height / 2 + 4, "start"),
            (x - 12 - width, y - height / 2 + 4, "start"),
            (x - width / 2, y - 14 - height, "start"),
            (x - width / 2, y + 14, "start"),
            (x + 12, y + 8, "start"),
            (x + 12, y - height - 6, "start"),
        ]
        chosen = None
        # First try to keep the label off the dashed line as well; accept crossing it only if nothing else fits.
        for avoid_line in (True, False):
            for lx, ly, anchor in candidates:
                box = _Box(lx, ly, width, height)
                inside = lx >= LEFT - 4 and lx + width <= WIDTH - 4 and ly >= 4 and ly + height <= TOP + plot_h - 2
                crosses_line = ly < bar_y + 2 and ly + height > bar_y - 2
                if inside and not (avoid_line and crosses_line) and not any(box.overlaps(other) for other in placed):
                    chosen = (box, anchor)
                    break
            if chosen is not None:
                break
        if chosen is None:  # crowded: fall back to the right side and let the table view carry it
            lx = min(x + 12, WIDTH - 4 - width)
            chosen = (_Box(lx, y - height / 2 + 4, width, height), "start")
        box, anchor = chosen
        placed.append(box)
        tspans = "".join(
            f'<tspan x="{box.x:.1f}" dy="{0 if i == 0 else 15}" class="{"label-sub" if i else "label-name"}">{escape(line)}</tspan>'
            for i, line in enumerate(lines)
        )
        label_parts.append(f'<text class="point-label" x="{box.x:.1f}" y="{box.y + 11:.1f}" text-anchor="{anchor}" aria-hidden="true">{tspans}</text>')

    parts.extend(marker_parts)
    parts.extend(label_parts)
    parts.append("</svg>")
    return Markup("".join(parts))
