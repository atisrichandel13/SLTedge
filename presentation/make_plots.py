#!/usr/bin/env python3
"""Plots for the final presentation, from the board JSONs only:
  tradeoff.png  BLEU-4 (931 clips, board) vs P99 RTF (two sessions on lpcv-04, range as bars)
  tail.png      per-sentence RTF vs clip duration, 24 fps run after recording vs pose during signing"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
C = json.load(open(f"{R}/fr/sessions_combined.json"))
bleu = lambda f: json.load(open(f))["bleu"]["bleu4"]
B = {"baseline": bleu(f"{R}/m2/acc/eval_n931_baseline.json")}
for a in ["lf_s1", "lf_f24", "ft42_f24", "lf_f16", "lf_f12", "lf_f8", "lf_f24_b2", "lf_f24_b1", "lf_f24_len512"]:
    B[a] = bleu(f"{R}/fr/acc/eval_n931_{a}.json")
B["lf_f24_paced"] = B["lf_f24"]          # identical texts to lf_f24 in both sessions
FLOOR = B["baseline"] - 1.00

from matplotlib import font_manager
FD = "/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts"
for f in ("Aptos.ttf", "Aptos-Bold.ttf"):
    if os.path.exists(f"{FD}/{f}"):
        font_manager.fontManager.addfont(f"{FD}/{f}")
# matplotlib defaults (tab10 colours), Aptos to match the slides
INK, MUTED, GRID, ACC, ACC2, OK = "black", "tab:gray", "#DDDDDD", "tab:blue", "tab:orange", "#E5F2E5"
plt.rcParams.update({"font.family": ["Aptos", "DejaVu Sans"], "font.size": 16})

def x(a, k="rtf_p99"):
    if a == "lf_f24_paced":
        k = "paced_rtf_p99"
    v = C[a][k]
    return v["mean"], min(v["s1"], v["s2"]), max(v["s1"], v["s2"])

fig, ax = plt.subplots(figsize=(8.4, 5.3), dpi=200)
ax.add_patch(plt.Rectangle((0.6, FLOOR), 0.4, 23.4 - FLOOR, color=OK, zorder=0, lw=0))
ax.text(0.62, 23.25, "target region", color="tab:green", fontsize=14, va="top")
ax.axvline(1.0, color="tab:green", lw=1.6, ls="--", zorder=1)
ax.axhline(FLOOR, color="tab:green", lw=1.6, ls="--", zorder=1)
ax.text(2.33, FLOOR - 0.12, f"floor {FLOOR:.2f}", color="tab:green", fontsize=14, ha="right", va="top")
ax.text(1.02, 17.2, "RTF 1.00x", color="tab:green", fontsize=14, va="bottom")
abl = {"lf_f16": "16 fps", "lf_f12": "12 fps", "lf_f8": "8 fps", "lf_f24_b2": "beam 2", "lf_f24_b1": "beam 1",
       "lf_f24_len512": "512 frames"}
off = {"lf_f16": (-22, -24), "lf_f12": (8, -4), "lf_f8": (-48, 6), "lf_f24_b2": (4, -22), "lf_f24_b1": (-8, -22),
       "lf_f24_len512": (-100, -8)}
for a, lab in abl.items():
    m, lo, hi = x(a)
    ax.errorbar(m, B[a], xerr=[[m - lo], [hi - m]], fmt="o", ms=8, color=MUTED, ecolor=MUTED, capsize=3, zorder=3)
    ax.annotate(lab, (m, B[a]), xytext=off[a], textcoords="offset points", fontsize=14, color=MUTED)
path = [("baseline", "Baseline"), ("lf_s1", "+S1 vocab"), ("lf_f24", "+S3 24 fps"), ("lf_f24_paced", "+pose during\nsigning")]
pts = [(x(a)[0], B[a]) for a, _ in path]
for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=ACC, lw=1.6, shrinkA=7, shrinkB=7), zorder=2)
poff = {"baseline": (-30, 10), "lf_s1": (-34, -24), "lf_f24": (6, 8), "lf_f24_paced": (-62, 12)}
for a, lab in path:
    m, lo, hi = x(a)
    ax.errorbar(m, B[a], xerr=[[m - lo], [hi - m]], fmt="o", ms=10, color=ACC, ecolor=ACC, capsize=3, zorder=4)
    ax.annotate(lab, (m, B[a]), xytext=poff[a], textcoords="offset points", fontsize=14, color=INK, weight="bold")
m, lo, hi = x("ft42_f24")
ax.errorbar(m, B["ft42_f24"], xerr=[[m - lo], [hi - m]], fmt="D", ms=9, color=ACC2, ecolor=ACC2, capsize=3, zorder=4)
ax.annotate("24 fps + fine-tuned\nencoder (recorded)", (m, B["ft42_f24"]), xytext=(8, 2), textcoords="offset points",
            fontsize=14, color=ACC2)
ax.set_xlim(0.6, 2.4); ax.set_ylim(15.8, 23.4)
ax.set_xlabel("P99 real-time factor: wait after signing ends / signing duration (x)")
ax.set_ylabel("BLEU-4 (931 test clips)")
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tradeoff.png"))

# per-sentence RTF vs duration, both sessions pooled
def runs(a):
    out = []
    for s in (1, 2):
        out += json.load(open(f"{R}/fr/session{s}/e2e_{a}.json"))["runs"]
    return out
off_r, pac_r = runs("lf_f24"), runs("lf_f24_paced")
fig, ax = plt.subplots(figsize=(7.6, 4.9), dpi=200)
d0 = np.array([r["duration_s"] for r in off_r]); y0 = np.array([r["rtf"] for r in off_r])
d1 = np.array([r["duration_s"] for r in pac_r]); y1 = np.array([r["paced"]["rtf_after_end"] for r in pac_r])
ax.axhline(1.0, color="tab:green", lw=1.6, ls="--")
ax.scatter(d0, y0, s=26, color=MUTED, alpha=0.75, lw=0, label="24 fps, clip already recorded")
ax.scatter(d1, y1, s=26, color=ACC, alpha=0.85, lw=0, label="24 fps, pose runs during signing")
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 5, 10, 30]); ax.set_xticklabels(["0.5", "1", "2", "5", "10", "30"])
ax.set_xlabel("Clip duration (s, log scale)"); ax.set_ylabel("Real-time factor per sentence (x)")
ax.text(32, 1.03, "RTF 1.00x", color="tab:green", fontsize=14, ha="right", va="bottom")
ax.set_ylim(0, 2.0)
ax.legend(loc="upper right", frameon=False, fontsize=14)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tail.png"))
print("floor", round(FLOOR, 2), {k: round(v, 2) for k, v in B.items()})
print("offline >1:", (y0 > 1).sum(), "/", len(y0), " paced >1:", (y1 > 1).sum(), "/", len(y1))
