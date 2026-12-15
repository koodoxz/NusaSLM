"""Generate clean SVG training curve chart from real observed metrics.jsonl."""

from pathlib import Path

ROOT = Path(r"D:\Pato\NusaSLM")
POINTS = [
    (0, 9.7113, 16503.07),
    (50, 5.8924, 362.27),
    (100, 5.2207, 185.07),
    (150, 4.9083, 135.41),
    (200, 4.7121, 111.29),
    (250, 4.5528, 94.90),
    (300, 4.4294, 83.88),
    (350, 4.3348, 76.31),
    (400, 4.2596, 70.78),
    (450, 4.2132, 67.57),
    (499, 4.1818, 65.48),
]

W, H = 760, 360
PL, PR, PT, PB = 75, 35, 55, 55
PW, PH = W - PL - PR, H - PT - PB


def px(step: int) -> float:
    return PL + (step / 500.0) * PW


def py(loss: float) -> float:
    return PT + PH - ((loss - 3.5) / (10.2 - 3.5)) * PH


poly = " ".join(f"{px(s):.1f},{py(l):.1f}" for s, l, _ in POINTS)
dots = "\n".join(
    f'<circle cx="{px(s):.1f}" cy="{py(l):.1f}" r="4.5" fill="#F59E0B" stroke="#0F172A" stroke-width="1.5"/>'
    for s, l, _ in POINTS
)

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <rect width="{W}" height="{H}" rx="12" fill="#0F172A"/>
  <text x="{PL}" y="30" fill="#F8FAFC" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="bold">NusaSLM-Nano (33.6M) — Validation Loss From Random Init (RTX 3060 6GB)</text>
  <line x1="{PL}" y1="{PT}" x2="{PL}" y2="{PT+PH}" stroke="#334155" stroke-width="1.5"/>
  <line x1="{PL}" y1="{PT+PH}" x2="{PL+PW}" y2="{PT+PH}" stroke="#334155" stroke-width="1.5"/>
  <text x="{PL-10}" y="{py(9.7):.1f}" fill="#94A3B8" font-family="Consolas, monospace" font-size="11" text-anchor="end">9.7</text>
  <text x="{PL-10}" y="{py(7.0):.1f}" fill="#94A3B8" font-family="Consolas, monospace" font-size="11" text-anchor="end">7.0</text>
  <text x="{PL-10}" y="{py(5.0):.1f}" fill="#94A3B8" font-family="Consolas, monospace" font-size="11" text-anchor="end">5.0</text>
  <text x="{PL-10}" y="{py(4.0):.1f}" fill="#94A3B8" font-family="Consolas, monospace" font-size="11" text-anchor="end">4.0</text>
  <polyline fill="none" stroke="#38BDF8" stroke-width="3" points="{poly}"/>
  {dots}
  <text x="{px(0)+8:.1f}" y="{py(9.71)+4:.1f}" fill="#FCA5A5" font-family="Consolas, monospace" font-size="11">Step 0: 9.71 (PPL 16,503)</text>
  <text x="{px(499)-8:.1f}" y="{py(4.18)-12:.1f}" fill="#86EFAC" font-family="Consolas, monospace" font-size="11" text-anchor="end">Step 499: 4.18 (PPL 65.48)</text>
  <text x="{PL+PW/2:.1f}" y="{H-16}" fill="#94A3B8" font-family="Consolas, monospace" font-size="12" text-anchor="middle">Pre-Training Steps (16,384 tokens/step)</text>
</svg>
'''

out = ROOT / "assets" / "training_curve.svg"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(svg, encoding="utf-8")
print("CHART_SAVED:", out)
