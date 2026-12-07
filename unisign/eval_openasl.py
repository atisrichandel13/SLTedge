#!/usr/bin/env python3
"""Score a checkpoint on the OpenASL test split with the standalone model (interface C7).

    python -m unisign.eval_openasl --ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base \
        --poses data/openasl_test_pose --labels data/openasl_labels/labels.test \
        --num-beams 4 --max-new-tokens 100 --out results/eval_test_released.json

Mirrors Uni-Sign's `fine_tuning.py --eval` for the pose-only path: batch of clips, frames capped at
--max-length (deterministic uniform subsample here; theirs is random), beam 4, max_new_tokens 100,
sacrebleu 13a + rouge-l via their SLRT_metrics.translation_performance (vendored copy).
Writes refs/preds and the metric dict. --limit N scores the first N clips for a quick check.
"""
import argparse
import gzip
import json
import os
import pickle
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.pose_to_unisign import collate, fps_ratio_for_clip, load_pkl, to_model_inputs  # noqa: E402
from unisign.model import load_model  # noqa: E402
from unisign.metrics import translation_performance  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mt5", required=True)
    ap.add_argument("--poses", required=True, help="dir of <clip>.pkl")
    ap.add_argument("--labels", required=True, help="Uni-Sign labels.test (gzip pickle)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--w8-runtime", default="dequant", choices=["dequant", "int8"], help="for W8 checkpoints (unisign.quant)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--fps", type=float, default=None, help="emulate this camera rate on every clip (source --src-fps)")
    ap.add_argument("--src-fps", type=float, default=30.0,
                    help="fallback source rate for clips whose name has no timestamps; per-clip rate is used otherwise")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--manifest", default=None,
                    help="file of expected clip names, one per line, compared as a SET against what "
                         "was actually scored. --expect-n catches a SHORT set; this catches a "
                         "DIFFERENT set of the same size, which is the failure --expect-n cannot see. "
                         "Bare names or .mp4 both work -- the suffix is normalised off both sides, "
                         "because the eval JSONs carry .mp4 (they are label keys) while the pose "
                         "manifests are written bare.")
    ap.add_argument("--expect-n", type=int, default=None,
                    help="fail unless exactly this many clips get scored. The pose directory IS the "
                         "clip selection here (the n=400 runs request all 976 names and score the "
                         "400 that have pkls), so a missing-fraction threshold cannot tell an "
                         "intentional subset from a wrong --poses path. This can: pass the n you "
                         "are pairing against and a changed or mistyped directory fails early "
                         "instead of writing a result JSON that looks real.")
    ap.add_argument("--tf32", default="as-is", choices=["as-is", "off"],
                    help="off: FP32 matmuls and convolutions in full FP32. The course image sets "
                         "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1, which forces cuBLAS TF32 whatever the "
                         "flags say, so also run with that variable set to 0 (checked below)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.tf32 == "off":
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0") not in ("", "0"):
            raise SystemExit("[eval] --tf32 off needs TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 in the "
                             "environment; the override would keep cuBLAS on TF32")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    args.tf32_effective = {"cuda_matmul": torch.backends.cuda.matmul.allow_tf32,
                           "cudnn": torch.backends.cudnn.allow_tf32,
                           "cublas_override_env": os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")}

    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    model = load_model(args.ckpt, args.mt5, device=args.device, dtype=dtype, w8_runtime=args.w8_runtime)
    labels = pickle.load(gzip.open(args.labels, "rb"))
    names = list(labels)[: args.limit] if args.limit else list(labels)
    refs, preds, missing, kept = [], [], [], []
    t0 = time.perf_counter()
    for b in range(0, len(names), args.batch_size):
        batch, batch_names = [], []
        for n in names[b:b + args.batch_size]:
            p = os.path.join(args.poses, n.replace(".mp4", ".pkl"))
            if not os.path.exists(p):
                missing.append(n)
                continue
            kps, scs, _ = load_pkl(p)
            ratio = fps_ratio_for_clip(n, len(scs), args.fps, args.src_fps)
            inputs, _ = to_model_inputs(kps, scs, args.max_length, fps_ratio=ratio)
            batch.append(inputs); batch_names.append(n)
        if not batch:
            continue
        src = collate(batch, batch_names)
        with torch.no_grad():
            dev = next(model.parameters()).device
            src = {k: (v.to(dev).float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in src.items()}
            inputs_embeds, attention_mask = model.build_encoder_inputs(src)
            out = model.mt5_model.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                           max_new_tokens=args.max_new_tokens, num_beams=args.num_beams)
        texts = model.mt5_tokenizer.batch_decode(out, skip_special_tokens=True)
        for n, t in zip(batch_names, texts):
            refs.append(labels[n]["text"]); preds.append(t); kept.append(n)
        done = len(preds)
        if (b // args.batch_size) % 10 == 0:
            el = time.perf_counter() - t0
            print(f"[eval] {done}/{len(names)}  {el/ done:.2f} s/clip  eta {(len(names)-done)*el/done/60:.1f} min", flush=True)
    # A wrong --poses path makes every clip "missing" and still writes a result JSON, so a broken run
    # looks like a small one. Same silent-zero class as a split name that matches nothing. Fail
    # before scoring, and name the path, which is the thing that is wrong.
    if not preds:
        raise SystemExit(
            f"[eval] ABORT: none of the {len(names)} requested clips have a .pkl under "
            f"{args.poses!r}. Nothing was scored and no output was written.")
    if args.expect_n is not None and len(preds) != args.expect_n:
        raise SystemExit(
            f"[eval] ABORT: scored {len(preds)} clips, expected {args.expect_n}. "
            f"{len(missing)} of {len(names)} requested names have no .pkl under {args.poses!r}. "
            f"Either the directory is not the one that produced the set you are pairing against, "
            f"or its contents changed.")

    # Compared as SETS, never as sorted sequences. Collation differs between BSD and GNU on these
    # names -- they carry colons and mixed case -- and a sorted-sequence diff reports a mismatch when
    # nothing is missing. A FALSE mismatch is the expensive direction: it gets waved off, and then the
    # real one does too. Shape shared with train_adapt.py's guard.
    if args.manifest:
        bare = lambda n: n[:-4] if n.endswith(".mp4") else n
        with open(args.manifest) as fh:
            want = {bare(ln.strip()) for ln in fh if ln.strip()}
        have = {bare(n) for n in kept}
        extra_n, missing_n = sorted(have - want), sorted(want - have)
        if extra_n or missing_n:
            raise SystemExit(
                f"[eval] ABORT: the scored set does not match {args.manifest!r}.\n"
                f"  manifest {len(want)} names, scored {len(have)}\n"
                f"  {len(missing_n)} in the manifest, not scored: {missing_n[:5]}\n"
                f"  {len(extra_n)} scored, not in the manifest: {extra_n[:5]}\n"
                f"  Same count with different members is what --expect-n cannot catch, and it would "
                f"pair two arms on different clips -- the RESULTS.md 2.5c error.")

    bleu, rouge = translation_performance(refs, preds)
    res = {"n": len(preds), "missing": len(missing), "bleu": bleu, "rouge_l": rouge,
           "wall_s": time.perf_counter() - t0, "config": vars(args)}
    print(json.dumps({k: v for k, v in res.items() if k != "config"}, indent=2))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({**res, "names": kept, "refs": refs, "preds": preds}, open(args.out, "w"), indent=1)
    print("[eval] wrote", args.out)


if __name__ == "__main__":
    main()
