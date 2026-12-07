#!/usr/bin/env python3
"""Sessions 3/4 (redeploy on lpcv-04, 2026-12-06/07): same table as combine_sessions.py for the
final-report arms. lf_f24 anchors sessions 3/4 to sessions 1/2 -> results/fr/sessions34_combined.{json,md}."""
import json, os
from combine_sessions import row, D
ORDER = ["lf_f24", "lf_f30", "lf_f24_pf", "final", "final_paced"]
out, md = {}, []
for arm in ORDER:
    a, b = row(3, arm), row(4, arm)
    ta, tb = a.pop("texts"), b.pop("texts")
    out[arm] = {k: {"s3": a[k], "s4": b[k], "mean": (a[k] + b[k]) / 2} for k in a}
    out[arm]["texts_identical_s3_s4"] = (ta == tb) if ta and tb else None
anchor = {}
for s in (1, 2):
    r = row(s, "lf_f24"); anchor[f"s{s}_texts"] = r.pop("texts"); anchor[f"s{s}"] = r
out["anchor_lf_f24_s12"] = {k: (anchor["s1"][k] + anchor["s2"][k]) / 2 for k in anchor["s1"]}
out["anchor_texts_identical_s1_s3"] = anchor["s1_texts"] == [u.get("text") for u in json.load(open(f"{D}/session3/e2e_lf_f24.json"))["runs"]]
json.dump(out, open(f"{D}/sessions34_combined.json", "w"), indent=1)
cols = [("p50_ms", "P50 ms", 0), ("p99_ms", "P99 ms", 0), ("rtf_p50", "RTF P50", 3), ("rtf_p99", "RTF P99", 3),
        ("rtf_le1", "RTF<=1", 3), ("lm_p50_ms", "LM P50 ms", 0), ("pose_ms_per_frame", "pose ms/frame", 2),
        ("J_gross", "J gross", 1), ("J_idle_sub", "J idle-sub", 1)]
md.append("| arm | " + " | ".join(c[1] for c in cols) + " | paced RTF P99 | paced <=1 | wait P50 ms | texts S3=S4 |")
md.append("|---" * (len(cols) + 5) + "|")
for arm in ORDER:
    o = out[arm]
    cells = [f"{o[k]['mean']:.{n}f} ({o[k]['s3']:.{n}f}/{o[k]['s4']:.{n}f})" for k, _, n in cols]
    pc = [f"{o['paced_rtf_p99']['mean']:.3f} ({o['paced_rtf_p99']['s3']:.3f}/{o['paced_rtf_p99']['s4']:.3f})",
          f"{o['paced_le1']['mean']:.3f}", f"{o['paced_after_end_p50_ms']['mean']:.0f}"] if "paced_rtf_p99" in o else ["", "", ""]
    md.append(f"| {arm} | " + " | ".join(cells + pc) + f" | {o['texts_identical_s3_s4']} |")
a = out["anchor_lf_f24_s12"]
md.append(f"\nAnchor lf_f24, sessions 1/2 mean: P50 {a['p50_ms']:.0f} ms, P99 {a['p99_ms']:.0f} ms, RTF P99 {a['rtf_p99']:.3f}, "
          f"J {a['J_gross']:.1f}; texts S1 = S3: {out['anchor_texts_identical_s1_s3']}")
open(f"{D}/sessions34_combined.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
