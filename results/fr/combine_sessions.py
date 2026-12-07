#!/usr/bin/env python3
"""Two-session latency/energy table for the final report: results/fr/session{1,2}/e2e_<arm>.json ->
results/fr/sessions_combined.{json,md}. Each cell is the two-session mean with both sessions shown;
the order-effect block compares S2 - S1 against each arm's position (S1 forward, S2 reverse)."""
import json, os
ORDER = ["baseline", "lf_s1", "lf_f24", "lf_f24_paced", "lf_f24_cap", "ft42_f24", "lf_f16", "lf_f12",
         "lf_f8", "lf_f24_b2", "lf_f24_b1", "lf_f24_len512", "fp32pose_f24"]
D = os.path.dirname(os.path.abspath(__file__))

def row(s, arm):
    d = json.load(open(f"{D}/session{s}/e2e_{arm}.json"))
    x, c = d["summary"]["distribution"], d["course_power"]
    r = {"p50_ms": x["sentence_total_ms"]["p50"], "p99_ms": x["sentence_total_ms"]["p99"],
         "rtf_p50": x["rtf"]["p50"], "rtf_p99": x["rtf"]["p99"], "rtf_le1": x["rtf"]["frac_le_1"],
         "lm_p50_ms": x["lm_total_ms"]["p50"], "pose_ms_per_frame": x["pose_ms_per_frame"]["p50"],
         "J_gross": c["J_per_sentence_gross"], "J_idle_sub": c["J_per_sentence_idle_subtracted"],
         "idle_mW": c["idle"]["mean_mW"]}
    if "paced_rtf_after_end" in x:
        p = x["paced_rtf_after_end"]
        r.update(paced_rtf_p50=p["p50"], paced_rtf_p99=p["p99"], paced_le1=p["frac_le_1"],
                 paced_after_end_p50_ms=x["paced_after_end_ms"]["p50"])
    r["texts"] = [u.get("text") for u in d["runs"]] if isinstance(d["runs"], list) else None
    return r

out, md = {}, []
for arm in ORDER:
    a, b = row(1, arm), row(2, arm)
    ta, tb = a.pop("texts"), b.pop("texts")
    out[arm] = {k: {"s1": a[k], "s2": b[k], "mean": (a[k] + b[k]) / 2} for k in a}
    out[arm]["texts_identical_s1_s2"] = (ta == tb) if ta and tb else None
    out[arm]["pos_s1"], out[arm]["pos_s2"] = ORDER.index(arm) + 1, len(ORDER) - ORDER.index(arm)
json.dump(out, open(f"{D}/sessions_combined.json", "w"), indent=1)

f = lambda v, n=0: f"{v:.{n}f}"
cols = [("p50_ms", "P50 ms", 0), ("p99_ms", "P99 ms", 0), ("rtf_p50", "RTF P50", 3), ("rtf_p99", "RTF P99", 3),
        ("rtf_le1", "RTF<=1", 3), ("lm_p50_ms", "LM P50 ms", 0), ("J_gross", "J gross", 1), ("J_idle_sub", "J idle-sub", 1)]
md.append("| arm | " + " | ".join(c[1] for c in cols) + " |")
md.append("|---" * (len(cols) + 1) + "|")
for arm in ORDER:
    md.append(f"| {arm} | " + " | ".join(
        f"{f(out[arm][k]['mean'], n)} ({f(out[arm][k]['s1'], n)} / {f(out[arm][k]['s2'], n)})" for k, _, n in cols) + " |")
md.append("\nPaced capture (RTF after the signing ends): " + ", ".join(
    f"{k} {f(out['lf_f24_paced'][k]['mean'], 3)} ({f(out['lf_f24_paced'][k]['s1'], 3)} / {f(out['lf_f24_paced'][k]['s2'], 3)})"
    for k in ("paced_rtf_p50", "paced_rtf_p99", "paced_le1")))
md.append("\n## Order effect: S2 - S1 (S1 ran forward, S2 reversed)\n")
md.append("| arm | pos S1 | pos S2 | dP50 % | dP99 % | dLM P50 % | dpose ms/frame % | dJ gross % | texts S1==S2 |")
md.append("|---|---|---|---|---|---|---|---|---|")
pct = lambda arm, k: 100 * (out[arm][k]["s2"] - out[arm][k]["s1"]) / out[arm][k]["s1"]
for arm in ORDER:
    md.append(f"| {arm} | {out[arm]['pos_s1']} | {out[arm]['pos_s2']} | {pct(arm,'p50_ms'):+.1f} | {pct(arm,'p99_ms'):+.1f} | "
              f"{pct(arm,'lm_p50_ms'):+.1f} | {pct(arm,'pose_ms_per_frame'):+.1f} | {pct(arm,'J_gross'):+.1f} | {out[arm]['texts_identical_s1_s2']} |")
open(f"{D}/sessions_combined.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
