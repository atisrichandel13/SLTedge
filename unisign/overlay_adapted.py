#!/usr/bin/env python3
"""Swap a Block 6 run's trained pose-stack tensors into the DEPLOYED pruned checkpoint.

    python3 -m unisign.overlay_adapted --base weights/openasl_pose_only_slt_pruned.pth \
        --last weights/block6/fps24_s42/last.pt --out weights/block6/pruned_adapt24_s42.pth

Why not unisign.rebuild_adapted. That script rebuilds the run's own lineage -- the leak-free
26,025-token traindev base, 570 MB, on the LM-track Mac only -- and refuses any other base by name.
The board ships the 26,078-token keep set (DECISIONS-2026-10-22 §3.5, the leaky census) as a 70 MB
file whose mT5 weights live in weights/mt5-base-openasl-pruned. A test score of "the adapted model in
our pipeline" needs the deployed checkpoint with ONLY the adapted tensors changed, so its paired
contrast against the shipped number has one axis: adaptation.

Why that is sound. last.pt's trainable set (train_adapt.TRAINABLE_PREFIXES: proj_linear,
gcn_modules, fusion_gcn_modules, part_para, pose_proj) holds no vocabulary-shaped tensor. The
embedding, LM head and keep_ids stay the deployed file's own, so tokenizer and ids cannot disagree.
This script checks that rather than assuming it: the trainable key set must equal the base's keys
under those prefixes, with equal shapes, none under mt5_model; every other tensor and every
non-tensor entry is written back bit-identical, and the output is re-read to confirm both.

What it does not remove. The pose stack was trained against the 26,025-row LM head and here runs
against 26,078 rows. The 53 extra rows are test-only tokens; the un-adapted lineage offset across
exactly this change was 0.002 BLEU-4 (RESULTS.md §L26). Small, measured, but a second axis -- quote
it with any number made from this file.
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unisign.train_adapt import TRAINABLE_PREFIXES  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="the deployed pruned checkpoint")
    ap.add_argument("--last", required=True, help="a Block 6 run's last.pt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(args.last, map_location="cpu", weights_only=False)
    if not ck.get("epoch_done", True):
        raise SystemExit(f"{args.last} is a mid-epoch checkpoint; the run did not finish")
    tr = ck["trainable"]
    a = ck.get("args", {})

    base = torch.load(args.base, map_location="cpu", weights_only=False)
    sd = base.get("model", base)

    wrong_prefix = [k for k in tr if not k.startswith(TRAINABLE_PREFIXES) or k.startswith("mt5_model.")]
    base_tr = {k for k in sd if k.startswith(TRAINABLE_PREFIXES)}
    only_last, only_base = sorted(set(tr) - base_tr), sorted(base_tr - set(tr))
    shape = [k for k in tr if k in sd and tuple(sd[k].shape) != tuple(tr[k].shape)]
    if wrong_prefix or only_last or only_base or shape:
        raise SystemExit(f"trainable set does not match the base: wrong_prefix={wrong_prefix[:3]} "
                         f"only_in_last={only_last[:3]} only_in_base={only_base[:3]} shape={shape[:3]}")
    nonfinite = [k for k, v in tr.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if nonfinite:
        raise SystemExit(f"non-finite adapted tensors {nonfinite[:3]}; refusing to write")

    new_sd, changed, max_d, n_par = dict(sd), 0, 0.0, 0
    for k, v in tr.items():
        nv = v.detach().to(sd[k].dtype).contiguous()
        if not torch.equal(nv, sd[k]):
            changed += 1
            max_d = max(max_d, (nv.double() - sd[k].double()).abs().max().item())
        n_par += nv.numel()
        new_sd[k] = nv
    out = dict(base) if "model" in base else {}
    out["model"] = new_sd
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)

    # re-read: trainable keys = last.pt (cast), everything else bit-identical to the base
    back = torch.load(args.out, map_location="cpu", weights_only=False)
    bsd = back["model"]
    assert set(bsd) == set(sd), "key set changed"
    assert all(torch.equal(bsd[k], new_sd[k]) for k in tr), "adapted tensors did not round-trip"
    assert all(torch.equal(bsd[k], sd[k]) for k in sd if k not in tr), "a non-trainable tensor changed"
    assert {k: v for k, v in back.items() if k != "model"} == {k: v for k, v in base.items() if k != "model"}, \
        "a non-model entry (keep_ids?) changed"
    kid = base.get("keep_ids")
    print(f"[overlay] {len(tr)} tensors / {n_par / 1e6:.2f} M params from {args.last} "
          f"(trained from {os.path.basename(str(a.get('ckpt', '?')))}, fps {a.get('fps') or 'source'}, "
          f"seed {a.get('seed')}, epoch_done {ck.get('epoch_done')})")
    print(f"[overlay] {changed}/{len(tr)} differ from the base, max |delta| {max_d:.4g}; "
          f"{len(sd) - len(tr)} other tensors + keep_ids ({len(kid) if kid is not None else 'none'}) bit-identical")
    print(f"[overlay] wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB) sha256 {sha256(args.out)}")


if __name__ == "__main__":
    main()
