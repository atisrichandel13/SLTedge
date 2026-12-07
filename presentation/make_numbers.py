#!/usr/bin/env python3
"""Every number on the slides, from the result files -> presentation/numbers.json."""
import json, os
D = os.path.dirname(os.path.abspath(__file__)); R = f"{D}/../results"
C = json.load(open(f"{R}/fr/sessions_combined.json"))
ci = lambda a: json.load(open(f"{R}/fr/acc/ci_{a}_vs_baseline.json"))["bleu4"]
bl = lambda f: json.load(open(f))["bleu"]["bleu4"]
def r(v, q):
    return int(round(v / q) * q)
def cell(a, k, q=None, nd=2):
    v = C[a][k]; lo, hi = sorted([v["s1"], v["s2"]])
    if q: return f"{r(v['mean'], q):,} [{r(lo, q):,}–{r(hi, q):,}]"
    return f"{v['mean']:.{nd}f} [{lo:.{nd}f}–{hi:.{nd}f}]"
def pace(k, q):
    vs = [json.load(open(f"{R}/fr/session{s}/e2e_lf_f24_paced.json"))["summary"]["distribution"]["paced_after_end_ms"][k] for s in (1, 2)]
    lo, hi = sorted(vs)
    return f"{r(sum(vs)/2, q):,} [{r(lo, q):,}–{r(hi, q):,}]"
def acc(a):
    if a == "baseline": return f"{bl(f'{R}/m2/acc/eval_n931_baseline.json'):.2f}"
    c = ci(a); return f"{c['b']:.2f} ({c['delta']:+.2f} [{c['ci'][0]:+.2f}, {c['ci'][1]:+.2f}])"
def en(a):
    g = C[a]["J_gross"]; lo, hi = sorted([g["s1"], g["s2"]])
    return f"{g['mean']:.1f} [{lo:.1f}–{hi:.1f}] / {C[a]['J_idle_sub']['mean']:.1f}"
rows = []
for a, name in [("baseline", "Baseline"), ("lf_s1", "+ S1 vocabulary pruning"), ("lf_f24", "+ S3 24 fps")]:
    rows.append([name, acc(a), cell(a, "p50_ms", 10), cell(a, "p99_ms", 100), cell(a, "rtf_p99"), en(a)])
v = C["lf_f24_paced"]["paced_rtf_p99"]; lo, hi = sorted([v["s1"], v["s2"]])
rows.append(["+ pose during signing (new)", acc("lf_f24").split(" ")[0] + " (same texts)", pace("p50", 10) + " †",
             pace("p99", 100) + " †", f"{v['mean']:.2f} [{lo:.3f}–{hi:.3f}]", en("lf_f24_paced")])
ft = ["24 fps + fine-tuned encoder (new)", acc("ft42_f24"), cell("ft42_f24", "p50_ms", 10),
      cell("ft42_f24", "p99_ms", 100), cell("ft42_f24", "rtf_p99"), en("ft42_f24")]
full = []
names = {"baseline": "Baseline", "lf_s1": "S1 vocab", "lf_f24": "S1+S3 24 fps", "lf_f24_paced": "24 fps, pose during signing",
         "lf_f24_cap": "24 fps, 256 frames picked before pose", "ft42_f24": "24 fps, fine-tuned encoder", "lf_f16": "16 fps",
         "lf_f12": "12 fps", "lf_f8": "8 fps", "lf_f24_b2": "24 fps, beam 2", "lf_f24_b1": "24 fps, beam 1",
         "lf_f24_len512": "24 fps, 512 frames", "fp32pose_f24": "24 fps, FP32 pose engine"}
accf = {"baseline": f"{R}/m2/acc/eval_n931_baseline.json", "lf_f24_paced": f"{R}/fr/acc/eval_n931_lf_f24.json",
        "lf_f24_cap": f"{R}/fr/acc/eval_n931_lf_f24.json"}
pd = lambda k: sum(json.load(open(f"{R}/fr/session{s}/e2e_lf_f24_paced.json"))["summary"]["distribution"]["paced_after_end_ms"][k] for s in (1, 2)) / 2
for a, n in names.items():
    f = accf.get(a, f"{R}/fr/acc/eval_n931_{a}.json")
    b = f"{bl(f):.2f}" if os.path.exists(f) else "—"
    p99r = "paced_rtf_p99" if a == "lf_f24_paced" else "rtf_p99"
    pac = a == "lf_f24_paced"
    full.append([n, b, f"{r(pd('p50'),10):,} †" if pac else f"{r(C[a]['p50_ms']['mean'],10):,}",
                 f"{r(pd('p99'),100):,} †" if pac else f"{r(C[a]['p99_ms']['mean'],100):,}",
                 f"{C[a]['paced_rtf_p50' if pac else 'rtf_p50']['mean']:.2f}" + (" †" if pac else ""), f"{C[a][p99r]['mean']:.2f}" + (" †" if pac else ""), f"{C[a]['rtf_le1']['mean']*100:.0f}" if a != "lf_f24_paced" else f"{C[a]['paced_le1']['mean']*100:.1f}",
                 f"{C[a]['J_gross']['mean']:.1f}", f"{C[a]['J_idle_sub']['mean']:.1f}"])
out = {"main": rows, "ft": ft, "full": full,
       "cap_p99_ms": [r(C["lf_f24"]["p99_ms"]["mean"], 100), r(C["lf_f24_cap"]["p99_ms"]["mean"], 100)],
       "lm_p50": [round(C["baseline"]["lm_p50_ms"]["mean"]), round(C["lf_s1"]["lm_p50_ms"]["mean"])],
       "fp32_p50": [round(C["lf_f24"]["p50_ms"]["mean"]), round(C["fp32pose_f24"]["p50_ms"]["mean"])]}
cis = []
for f, n in [("lf_s1_vs_baseline", "S1 vocab vs baseline"), ("lf_f24_vs_baseline", "S1+S3 24 fps vs baseline"),
             ("ft42_f24_vs_baseline", "fine-tuned s42 vs baseline"), ("ft42_f24_vs_lf_f24", "fine-tuned s42 vs 24 fps"),
             ("ft43_f24_vs_lf_f24", "fine-tuned s43 vs 24 fps"), ("ft44_f24_vs_lf_f24", "fine-tuned s44 vs 24 fps"),
             ("lf_f16_vs_lf_f24", "16 fps vs 24 fps"), ("lf_f12_vs_lf_f24", "12 fps vs 24 fps"), ("lf_f8_vs_lf_f24", "8 fps vs 24 fps"),
             ("lf_f24_b2_vs_lf_f24", "beam 2 vs beam 4"), ("lf_f24_b1_vs_lf_f24", "beam 1 vs beam 4"),
             ("lf_f24_len512_vs_lf_f24", "512 vs 256 frames"), ("lf_f24_notf32_vs_lf_f24", "TF32 off vs on")]:
    d = json.load(open(f"{R}/fr/acc/ci_{f}.json"))
    fmt = lambda m: f"{d[m]['delta']:+.2f} [{d[m]['ci'][0]:+.2f}, {d[m]['ci'][1]:+.2f}]"
    cis.append([n, fmt("bleu4"), fmt("rouge_l"), "no" if d["bleu4"]["straddles_zero"] else "yes"])
out["cis"] = cis
json.dump(out, open(f"{D}/numbers.json", "w"), indent=1, ensure_ascii=False)
for x in rows + [ft]: print(" | ".join(x))
print(out["cap_p99_ms"], out["lm_p50"], out["fp32_p50"])
for x in full: print(" | ".join(x))
