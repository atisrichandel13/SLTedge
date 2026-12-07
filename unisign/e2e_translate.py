#!/usr/bin/env python3
"""Frames -> English in ONE process on the board: the C6 / M1 end-to-end baseline.

    python -m unisign.e2e_translate \
        --engine models/rtmw/rtmw-l-m_256x192_fp16.engine \
        --frames data/clips/<vid>/frames --meta data/clips/<vid>/meta.json \
        --ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base \
        --square-norm --repeat 3 --power-json results/m1_e2e.json

Why this exists separately from `unisign_infer.py`. That script starts from a keypoints JSON someone
else produced; every latency and energy number in the project so far is per-stage, measured with the
board otherwise idle and one model resident. This runs the pose engine and the language model in the
same process so the two stages share the 15 W cap and the 8 GB, which is the only configuration that
answers "does the pipeline hold together on the device".

It exists to be compared against the sum of the separate measurements. §2.2b of RESULTS.md found that
CPU-side stages slow by x1.281 when the GPU takes more of the 15 W budget, so the prediction is that
end-to-end is WORSE than pose-alone plus LM-alone. Reporting the sum without checking would overstate
the system.

Stage timing (all per sentence unless marked per frame):
  load_pose_s / load_lm_s   outside the power window, reported separately
  imread / preprocess / trt / postprocess    per frame, same meaning as 03_infer_frames.py
  convert_ms                keypoints -> Uni-Sign part tensors (common/pose_to_unisign.py)
  gcn / encoder / decoder   from model.translate, the LM's own breakdown
  pose_total_ms             sum over frames of the four per-frame stages
  sentence_total_ms         pose_total + convert + LM, i.e. frames in -> text out

--square-norm applies the coordinate-frame correction from RESULTS.md 2.5d. The frozen encoder consumes
the 9 body joints in absolute normalised coordinates, and our bbox crop makes them ~1.68x larger than
the square frame the checkpoint was trained on. Without this the deployed pipeline reproduces the
mismatch the offline results corrected; with it, the pose->text path matches what 2.5c measured. It
needs --meta for the clip's bbox and source resolution. Defaults ON for that reason; --no-square-norm
measures the uncorrected path for comparison.
"""
import argparse
import json
import os
import re
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "task1_rtmpose"))

from common.envinfo import collect  # noqa: E402
from common.power_logger import add_power_args, run_with_power  # noqa: E402
from common.pose_to_unisign import collate, to_model_inputs  # noqa: E402
from common.trt_runner import TrtRunner  # noqa: E402
from unisign.model import load_model  # noqa: E402

import cv2  # noqa: E402
from rtmpose_utils import load_preproc, postprocess, preprocess  # noqa: E402

from common.subsample_pkl import keep_idx  # noqa: E402

EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def list_frames(d, limit=None, keep_fps=None, meta_path=None, src_fps=None):
    """Frames on disk, optionally thinned to simulate a lower capture rate.

    The source rate comes from the clip's own meta.json as frames / duration, NOT from a constant.
    OpenASL is not one frame rate (76.5 % ~30, 22.2 % ~24, a few 59.94), and assuming 29.97 for
    everything is what invalidated the first accuracy-vs-rate curve on both tracks -- a 24 fps clip
    labelled "16 fps" was really thinned to 12.8. See RESULTS.md 2.9B.

    Selection is delegated to common.subsample_pkl.keep_idx so the energy path here and the accuracy
    path there cannot drift apart: a rate means the same set of frames in both.
    """
    fs = sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(EXTS))
    if not fs:
        raise SystemExit(f"no frames under {d}")
    if limit:
        fs = fs[:limit]
    info = {"keep_fps": None, "src_fps": None, "frames_in": len(fs), "frames_kept": len(fs),
            "orig_idx": list(range(len(fs)))}
    if meta_path and src_fps is None:
        m = json.load(open(meta_path))
        if m.get("duration_s"):
            info["src_fps"] = round(m["n_frames"] / m["duration_s"], 3)   # for --paced-capture
    if not keep_fps:
        return fs, info
    src = src_fps
    if src is None:
        if not meta_path:
            raise SystemExit("--keep-fps needs --meta (or an explicit --src-fps) to read the clip's "
                             "own frame rate; a hardcoded rate is the bug this flag exists to avoid")
        m = json.load(open(meta_path))
        src = (m["n_frames"] / m["duration_s"]) if m.get("duration_s") else float(m["fps"])
    idx = keep_idx(len(fs), keep_fps, src)
    fs = [fs[i] for i in idx]
    info.update(keep_fps=float(keep_fps), src_fps=round(float(src), 3), frames_kept=len(fs),
                orig_idx=[int(i) for i in idx])
    return fs, info


def square_norm_fn(meta_path):
    """-> f(kpts_px) mapping source-crop pixels into the authors' square frame, or None."""
    from openasl_fetch import openasl_square_crop
    m = json.load(open(meta_path))
    if m.get("crop_style", "native") != "native":
        raise SystemExit(f"--square-norm expects a native-crop clip; {meta_path} says "
                         f"crop_style={m.get('crop_style')}")
    W, H = m["source_wh"]
    cx, cy, cw, ch = m["crop_xywh"]
    _, g = openasl_square_crop(m["bbox_norm"], W, H)
    sx, sy, side = g["square_xywh"][0], g["square_xywh"][1], g["square_xywh"][2]

    def f(k):  # k: (133,2) in crop pixels
        out = np.empty_like(k, dtype=np.float32)
        out[..., 0] = (cx + k[..., 0] - sx) / side
        out[..., 1] = (cy + k[..., 1] - sy) / side
        return out
    return f, {"crop_xywh": [cx, cy, cw, ch], "square_xywh": [sx, sy, side],
               "scale_vs_crop": cw / side}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--frames", default=None, help="one clip's frames dir (or use --clip-list)")
    ap.add_argument("--meta", default=None, help="clip meta.json; required for --square-norm")
    ap.add_argument("--clip-list", default=None,
                    help="file of clip names under --clips-dir: every clip runs --repeat timed "
                         "sentences in ONE process, so the LM loads once and the summary reports the "
                         "distribution across clips (ASK-LATENCY-CLIP-COUNT-2026-11-04)")
    ap.add_argument("--clips-dir", default="data/clips")
    ap.add_argument("--det-engine", default=None,
                    help="YOLOX TRT engine cut before NMS (task1_rtmpose/person_det.py): the authors' "
                         "recipe -- their 224 square rebuilt from our crop, pose on the largest box")
    ap.add_argument("--det-size", type=int, default=416)
    ap.add_argument("--preproc", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mt5", required=True)
    ap.add_argument("--square-norm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--crop-wh", type=int, nargs=2, default=None,
                    help="with --no-square-norm: divide pixels by this (default: the frame size)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"])
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--paced-capture", action="store_true",
                    help="emulate a live camera: frame k becomes readable only at its capture time "
                         "(source index / source rate after the first), pose runs as frames arrive, "
                         "and the record adds the latency from the end of the signing to the text")
    ap.add_argument("--cap-before-pose", action="store_true",
                    help="pick the max_length frames the translator keeps BEFORE pose extraction, "
                         "so long clips skip pose work on frames the translator never reads")
    ap.add_argument("--prefetch", type=int, default=0,
                    help="N worker threads read and preprocess the next frames while the engine runs "
                         "the current one (0 = serial, as before). Same ops on the same pixels, so the "
                         "keypoints are bit-identical; only the overlap changes")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--num-beams", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repeat", type=int, default=1, help="timed sentences after one warm-up")
    ap.add_argument("--keep-fps", type=float, default=None,
                    help="thin frames to this capture rate; the source rate is read per clip from "
                         "--meta as frames/duration, never assumed")
    ap.add_argument("--src-fps", type=float, default=None,
                    help="override the clip's own rate; normally leave unset")
    ap.add_argument("--out", default=None)
    add_power_args(ap)
    ap.add_argument("--course-power-log", default=None,
                    help="also measure with the course's unmodified jetson/power_window.py over this "
                         "log (in the container: /course-power.log); Milestone 2 requires it")
    ap.add_argument("--course-idle-seconds", type=float, default=10.0)
    args = ap.parse_args()
    if args.prefetch and args.det_engine:
        ap.error("--prefetch is serial-equivalent only without --det-engine (the box and the 224 emulation depend on each frame's detection)")

    if args.clip_list:
        names = [ln.strip() for ln in open(args.clip_list) if ln.strip()]
        specs = [(os.path.join(args.clips_dir, n, "frames"), os.path.join(args.clips_dir, n, "meta.json"),
                  n) for n in names]
    elif args.frames:
        specs = [(args.frames, args.meta,
                  os.path.basename(os.path.dirname(os.path.abspath(args.frames))))]
    else:
        raise SystemExit("give --frames (one clip) or --clip-list")
    if (args.square_norm or args.det_engine) and not all(m for _, m, _ in specs):
        raise SystemExit("--square-norm / --det-engine need each clip's meta (bbox and source "
                         "resolution)")
    multi = len(specs) > 1

    pp = load_preproc(args.preproc or os.path.join(os.path.dirname(os.path.abspath(args.engine)),
                                                   "preproc.json"))
    clips = []
    for fdir, meta, name in specs:
        frames, fps_info = list_frames(fdir, args.limit, keep_fps=args.keep_fps,
                                       meta_path=meta, src_fps=args.src_fps)
        if args.cap_before_pose and len(frames) > args.max_length:
            # the translator's max_length thinning (common.pose_to_unisign.subsample, same
            # round(linspace) indices over the same list), moved ahead of the pose engine: identical
            # keypoints reach the translator, and the pose work on frames it would drop is skipped
            ci = np.round(np.linspace(0, len(frames) - 1, args.max_length)).astype(int).tolist()
            frames = [frames[i] for i in ci]
            fps_info["orig_idx"] = [fps_info["orig_idx"][i] for i in ci]
            fps_info["frames_capped"] = len(frames)
        sqf, geom = (square_norm_fn(meta) if args.square_norm else (None, None))
        m = json.load(open(meta)) if meta else {}
        emu = None
        if args.det_engine:
            from person_det import authors_224
            emu = authors_224(m["bbox_norm"], m["source_wh"][0], m["source_wh"][1], m["crop_xywh"][:2])
        clips.append({"name": name, "frames": frames, "fps_info": fps_info, "sqf": sqf, "geom": geom,
                      "emu": emu, "duration_s": m.get("duration_s")})

    def meminfo():
        out = {}
        try:
            for line in open("/proc/meminfo"):
                k = line.split(":")[0]
                if k in ("MemFree", "MemAvailable", "MemTotal"):
                    out[k] = int(line.split()[1]) // 1024
        except OSError:
            pass
        return out

    # Both models are loaded BEFORE the power window: this is the deployed configuration (pose engine
    # and LM resident together, sharing the 15 W cap), and load cost is a startup number, not a
    # per-sentence one.
    mem = {"start": meminfo()}
    t0 = time.perf_counter()
    runner = TrtRunner(args.engine)
    load_pose_s = time.perf_counter() - t0
    in_name = runner.inputs[0]
    mem["after_pose"] = meminfo()

    det = None
    if args.det_engine:
        from person_det import YoloxPersonDet
        det = YoloxPersonDet(args.det_engine, size=args.det_size)
        z = np.zeros((args.det_size, args.det_size, 3), dtype=np.uint8)
        for _ in range(args.warmup):
            det(z)
        mem["after_det"] = meminfo()

    t0 = time.perf_counter()
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    model = load_model(args.ckpt, args.mt5, device=args.device, dtype=dtype)
    load_lm_s = time.perf_counter() - t0
    mem["after_lm"] = meminfo()
    print(f"[m1] pose engine {load_pose_s:.1f}s, LM {load_lm_s:.1f}s, {len(clips)} clip(s), "
          f"{sum(len(c['frames']) for c in clips)} frames, square_norm={args.square_norm}, "
          f"detector={'yes' if det else 'no'}")
    if args.keep_fps and not multi:
        fi = clips[0]["fps_info"]
        print(f"[m1] rate {fi['src_fps']} -> {fi['keep_fps']} fps: "
              f"{fi['frames_in']} -> {fi['frames_kept']} frames")

    x0, _, _ = preprocess(cv2.imread(clips[0]["frames"][0]), None, pp)
    for _ in range(args.warmup):
        runner.infer({in_name: x0})

    def one_sentence(clip, pl=None, tag=None):
        """pl/tag are the per-stage power windows. Marks are named <tag>_<stage>_{0,1} and are
        carved out of the same sample stream afterwards, so a stage's joules are integrated from
        its own samples rather than apportioned from the sentence total by latency share -- the
        stages draw different power, so the apportionment would be wrong."""
        def mk(name):
            if pl is not None and tag is not None:
                pl.mark(f"{tag}_{name}")
        frames, sqf, emu = clip["frames"], clip["sqf"], clip["emu"]
        lat = {"imread_ms": [], "square_ms": [], "det_ms": [], "preprocess_ms": [], "trt_ms": [],
               "postprocess_ms": []}
        kps, scs = [], []
        nobox = 0
        mk("pose_0")
        t_pose0 = time.perf_counter()
        waited = 0.0
        paced = args.paced_capture
        if paced:
            fi = clip["fps_info"]
            arrive = [i / fi["src_fps"] for i in fi["orig_idx"]]
        def arrive_wait(fj):
            # the camera has not delivered this frame yet: wait (sleep, then spin the last ms)
            due = t_pose0 + arrive[fj]
            tw = time.perf_counter()
            while due - time.perf_counter() > 0.002:
                time.sleep(due - time.perf_counter() - 0.001)
            while time.perf_counter() < due:
                pass
            return time.perf_counter() - tw

        def load(fj):
            # worker side of --prefetch: the camera wait, imread and preprocess for frame fj
            w = arrive_wait(fj) if paced else 0.0
            a = time.perf_counter()
            im = cv2.imread(frames[fj])
            b = time.perf_counter()
            xx, cc, ss = preprocess(im, None, pp)
            return im.shape, xx, cc, ss, w, (b - a) * 1e3, (time.perf_counter() - b) * 1e3

        pool, futs, depth = None, {}, 0
        if args.prefetch:
            from concurrent.futures import ThreadPoolExecutor
            pool, depth = ThreadPoolExecutor(args.prefetch), 2 * args.prefetch + 2
            lat["frame_wait_ms"] = []
            for q in range(min(depth, len(frames))):
                futs[q] = pool.submit(load, q)
        for fj, path in enumerate(frames):
            if pool is not None:
                tb = time.perf_counter()
                shp, x, center, scale, w, ims, pms = futs.pop(fj).result()
                t2 = time.perf_counter()
                if fj + depth < len(frames):
                    futs[fj + depth] = pool.submit(load, fj + depth)
                lat["frame_wait_ms"].append((t2 - tb) * 1e3)
                waited += (t2 - tb) if paced else 0.0   # blocked on the camera or on the workers
                lat["imread_ms"].append(ims)
                lat["preprocess_ms"].append(pms)
                outs = runner.infer({in_name: x})
                t3 = time.perf_counter()
                k, s = postprocess(outs["simcc_x"].cpu().numpy(), outs["simcc_y"].cpu().numpy(),
                                   center, scale, pp)
                t4 = time.perf_counter()
                lat["trt_ms"].append((t3 - t2) * 1e3)
                lat["postprocess_ms"].append((t4 - t3) * 1e3)
                kn = sqf(k) if sqf is not None else (k / np.asarray(
                    args.crop_wh or [shp[1], shp[0]], dtype=np.float32)[None]).astype(np.float32)
                kps.append(kn.reshape(1, 133, 2))
                scs.append(np.asarray(s, dtype=np.float32).reshape(1, 133))
                continue
            if paced:
                waited += arrive_wait(fj)
            tr0 = time.perf_counter()
            img = cv2.imread(path)
            t1 = time.perf_counter()
            lat["imread_ms"].append((t1 - tr0) * 1e3)
            box, pimg = None, img
            if det is not None:
                pimg = emu[0](img)
                ts = time.perf_counter()
                box = det(pimg)
                nobox += box is None
                td = time.perf_counter()
                lat["square_ms"].append((ts - t1) * 1e3)
                lat["det_ms"].append((td - ts) * 1e3)
                t1 = td
            x, center, scale = preprocess(pimg, box, pp)
            t2 = time.perf_counter()
            outs = runner.infer({in_name: x})
            t3 = time.perf_counter()
            sx = outs["simcc_x"].cpu().numpy()
            sy = outs["simcc_y"].cpu().numpy()
            k, s = postprocess(sx, sy, center, scale, pp)
            if emu is not None:
                k = emu[1](k)
            t4 = time.perf_counter()
            lat["preprocess_ms"].append((t2 - t1) * 1e3)
            lat["trt_ms"].append((t3 - t2) * 1e3)
            lat["postprocess_ms"].append((t4 - t3) * 1e3)
            if sqf is not None:
                kn = sqf(k)
            else:
                wh = np.asarray(args.crop_wh or [img.shape[1], img.shape[0]], dtype=np.float32)
                kn = (k / wh[None]).astype(np.float32)
            kps.append(kn.reshape(1, 133, 2))
            scs.append(np.asarray(s, dtype=np.float32).reshape(1, 133))
        t_pose1 = time.perf_counter()
        if pool is not None:
            pool.shutdown()
        # compute only, camera waits excluded (with --prefetch and pacing, also stalls on the workers)
        pose_total_ms = (t_pose1 - t_pose0 - waited) * 1e3
        mk("pose_1")

        mk("convert_0")
        t_c0 = time.perf_counter()
        inputs, idx = to_model_inputs(kps, scs, args.max_length)
        src = collate([inputs], ["clip"])
        convert_ms = (time.perf_counter() - t_c0) * 1e3
        mk("convert_1")

        mk("lm_0")
        r = model.translate(src, max_new_tokens=args.max_new_tokens, num_beams=args.num_beams)
        t_done = time.perf_counter()
        mk("lm_1")
        total = pose_total_ms + convert_ms + r["timing_ms"]["total"]
        imread_total = sum(lat["imread_ms"])
        out = {"clip": clip["name"], "text": r["text"], "lm_ms": r["timing_ms"], "convert_ms": convert_ms,
               "pose_total_ms": pose_total_ms, "frames_in": len(frames), "frames_used": len(idx),
               "sentence_total_ms": total,
               # imread is a dataset artefact (JPEG off disk); a camera pipeline would not pay it
               "imread_total_ms": imread_total, "sentence_excl_imread_ms": total - imread_total,
               "duration_s": clip["duration_s"],
               "rtf": (total / 1e3 / clip["duration_s"]) if clip["duration_s"] else None,
               "no_person_box": nobox if det is not None else None}
        if paced:
            # the signing ends one frame period after the last source frame's capture time
            fi = clip["fps_info"]
            t_end = t_pose0 + fi["frames_in"] / fi["src_fps"]
            out["paced"] = {"wall_ms": (t_done - t_pose0) * 1e3, "camera_wait_ms": waited * 1e3,
                            "pose_lag_ms": max(0.0, t_pose1 - t_end) * 1e3,
                            "after_end_ms": (t_done - t_end) * 1e3,
                            "rtf_after_end": ((t_done - t_end) / clip["duration_s"])
                            if clip["duration_s"] else None}
        for k, v in lat.items():
            if v:
                out[k] = {"mean": round(statistics.mean(v), 3), "p95": round(float(np.percentile(v, 95)), 3)}
        # Every per-frame network time, not just the clip's mean/p95: the milestone-2 protocol wants
        # P50 and P99 over >= 1,000 synchronized inferences, and pooling per-clip percentiles does not
        # give a percentile of the pool. runner.infer synchronizes its stream before returning.
        out["trt_ms_all"] = [round(x, 3) for x in lat["trt_ms"]]
        return out

    print("[m1] warm-up sentence ...")
    # a mid-length clip in a multi-clip run, so the warm-up exercises a typical sequence length
    w = one_sentence(clips[len(clips) // 2])
    print(f"[m1] warm-up {w['sentence_total_ms']:.0f} ms -> {w['text']!r}")

    plbox = {}

    def job(pl):
        plbox["pl"] = pl          # the logger outlives the with-block; its samples/marks persist
        runs, tags = [], []
        for j, clip in enumerate(clips):
            for i in range(args.repeat):
                tag = f"c{j}r{i}" if multi else f"r{i}"
                r = one_sentence(clip, pl, tag)
                r["tag"] = tag
                runs.append(r)
                tags.append(tag)
                print(f"[m1] {clip['name'][:24]} run {i+1}: pose {r['pose_total_ms']:.0f} + convert "
                      f"{r['convert_ms']:.1f} + LM {r['lm_ms']['total']:.0f} = "
                      f"{r['sentence_total_ms']:.0f} ms ({r['frames_in']} frames, "
                      f"{r['lm_ms'].get('decoded_tokens')} tokens)", flush=True)
        return {"runs": runs, "tags": tags, "n_frames_total": sum(r["frames_in"] for r in runs),
                "n_sentences": len(runs)}

    course = None
    if args.course_power_log:
        # The course helper, unmodified, alongside our own logger: an idle window before the timed
        # loop, then one window around exactly the timed sentences (models loaded, warm-up done).
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "jetson"))
        from power_window import PowerWindow
        raw = (os.path.splitext(args.out)[0] + "_course_power.log") if args.out else None
        with PowerWindow(log_path=args.course_power_log) as idle_w:
            time.sleep(args.course_idle_seconds)
        inner = job

        def job(pl):
            with PowerWindow(log_path=args.course_power_log) as busy_w:
                r = inner(pl)
            course_box["busy"] = busy_w
            return r
        course_box = {"idle": idle_w}

    res, power = run_with_power(args, job, lambda s: s["n_frames_total"], pass_logger=True)
    if args.course_power_log:
        iw, bw = course_box["idle"], course_box["busy"]
        n = res["n_sentences"]
        # GPU clock while busy, from the same telemetry lines: "GR3D_FREQ <util>%@[<MHz>]"
        busy_mhz = [int(m.group(2)) for m in (re.search(r"GR3D_FREQ (\d+)%@\[(\d+)", l) for l in bw.samples)
                    if m and int(m.group(1)) > 0]
        course = {
            "tool": "jetson/power_window.py (course-supplied, unmodified)", "log": args.course_power_log,
            "idle": {"mean_mW": round(iw.mean_mw, 1), "n_samples": iw.n_samples, "duration_s": round(iw.duration_s, 3)},
            "busy": {"mean_mW": round(bw.mean_mw, 1), "n_samples": bw.n_samples, "duration_s": round(bw.duration_s, 3)},
            "n_sentences": n,
            "J_per_sentence_gross": round(bw.mean_mw / 1e3 * bw.duration_s / n, 3),
            "J_per_sentence_idle_subtracted": round((bw.mean_mw - iw.mean_mw) / 1e3 * bw.duration_s / n, 3),
            "gpu_MHz_when_busy": ({"mean": round(statistics.mean(busy_mhz), 1), "max": max(busy_mhz),
                                   "n_samples": len(busy_mhz)} if busy_mhz else None),
        }
        if raw:
            iw.append_to(raw, "idle"); bw.append_to(raw, "busy (timed sentences)")
        print(f"[course-power] idle {course['idle']['mean_mW']:.0f} mW, busy {course['busy']['mean_mW']:.0f} mW "
              f"over {course['busy']['duration_s']:.0f} s -> {course['J_per_sentence_gross']:.2f} J/sentence "
              f"gross, {course['J_per_sentence_idle_subtracted']:.2f} net; GPU {course['gpu_MHz_when_busy']}")
    runs = res["runs"]
    tot = [r["sentence_total_ms"] for r in runs]
    # energy per SENTENCE is what the accuracy-energy frontier needs; mJ_per_frame from the logger is
    # the pose-stage basis and the two must not be mixed
    j_per_sentence = power["energy_mJ"] / 1e3 / res["n_sentences"]
    dyn_j_per_sentence = power["dynamic_energy_mJ"] / 1e3 / res["n_sentences"]

    # --- per-stage energy (LM track ask, ASK-E2E-KNEE 2026-10-03) ---------------------------
    # The composition the frontier uses is pose_J_per_s * seconds + LM_J, so checking it needs the
    # two terms separately, not one per-sentence total. These windows are integrated from the
    # stage's own samples. Dividing the sentence total by latency share would be wrong: the pose
    # stage is TRT/GPU-bound and the decoder host-bound, so their average power differs.
    #
    # Read `n_samples` before trusting a stage: at a 100 ms interval a 1.4 s LM stage gets ~14
    # samples and the window can miss up to one interval at each edge, so run with a smaller
    # --power-interval-ms when the per-stage split is the point of the run.
    pl = plbox.get("pl")
    stage_power = None
    if pl is not None:
        base = ("idle_start", "idle_end") if args.idle_seconds > 0 else None
        stage_power = {}
        for st in ("pose", "convert", "lm"):
            per = []
            for tag in res["tags"]:
                w = (f"{tag}_{st}_0", f"{tag}_{st}_1")
                if w[0] in pl.marks and w[1] in pl.marks:
                    per.append(pl.summarize(window=w, baseline=base))
            ok = [x for x in per if "error" not in x]
            if not ok:
                continue
            stage_power[st] = {
                "n_windows": len(ok),
                "J_per_sentence": round(statistics.mean(x["energy_mJ"] for x in ok) / 1e3, 3),
                "dyn_J_per_sentence": round(statistics.mean(
                    x.get("dynamic_energy_mJ", float("nan")) for x in ok) / 1e3, 3),
                "avg_watts": round(statistics.mean(x["avg_watts"] for x in ok), 3),
                "duration_s": round(statistics.mean(x["duration_s"] for x in ok), 3),
                "n_samples_per_window": round(statistics.mean(x["n_samples"] for x in ok), 1),
            }
        # Auditable arithmetic: the three stages should reconstruct the sentence total. They will
        # not match exactly -- each window loses up to one sample interval at each edge, and the
        # gaps between stages belong to neither -- so the residual is reported, not hidden.
        if stage_power:
            ssum = sum(v["J_per_sentence"] for v in stage_power.values())
            stage_power["_check"] = {
                "stage_sum_J_per_sentence": round(ssum, 3),
                "window_J_per_sentence": round(j_per_sentence, 3),
                "residual_J": round(j_per_sentence - ssum, 3),
                "residual_pct": round(100.0 * (j_per_sentence - ssum) / j_per_sentence, 2),
                "note": ("residual is edge quantisation plus the inter-stage gaps; compare it "
                         "against n_samples_per_window before reading anything into a stage"),
            }

    summary = {
        "text": runs[-1]["text"],
        "n_sentences": res["n_sentences"], "frames_in": runs[-1]["frames_in"],
        "frames_used": runs[-1]["frames_used"],
        "sentence_total_ms": {"mean": round(statistics.mean(tot), 1),
                              "std": round(statistics.pstdev(tot), 1) if len(tot) > 1 else 0.0,
                              "runs": [round(x, 1) for x in tot]},
        "pose_total_ms": round(statistics.mean([r["pose_total_ms"] for r in runs]), 1),
        "convert_ms": round(statistics.mean([r["convert_ms"] for r in runs]), 2),
        "lm_total_ms": round(statistics.mean([r["lm_ms"]["total"] for r in runs]), 1),
        "per_frame_ms": {k: runs[-1][k] for k in
                         ("imread_ms", "preprocess_ms", "trt_ms", "postprocess_ms")},
        "J_per_sentence": round(j_per_sentence, 2),
        "dyn_J_per_sentence": round(dyn_j_per_sentence, 2),
        "square_norm": args.square_norm, "square_geom": clips[0]["geom"],
        "fps": clips[0]["fps_info"], "num_beams": args.num_beams,
        "load_pose_s": round(load_pose_s, 2), "load_lm_s": round(load_lm_s, 2),
        "detector": args.det_engine, "meminfo_mb": mem,
    }
    if args.device == "cuda":
        summary["peak_gpu_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

    # Per-sentence energy from the sentence's own window, then the distribution ACROSS CLIPS. Three
    # repeats of one clip measure run-to-run jitter only; the decoder scales with output tokens and the
    # pose stage with frames, so the variance that governs RTF is across sentences
    # (ASK-LATENCY-CLIP-COUNT-2026-11-04).
    if pl is not None:
        base = ("idle_start", "idle_end") if args.idle_seconds > 0 else None
        for r in runs:
            s = pl.summarize(window=(f"{r['tag']}_pose_0", f"{r['tag']}_lm_1"), baseline=base)
            if "error" not in s:
                r["J"] = round(s["energy_mJ"] / 1e3, 3)
                r["dyn_J"] = round(s.get("dynamic_energy_mJ", float("nan")) / 1e3, 3)
    if multi:
        def dist(v):
            v = [x for x in v if x is not None]
            if not v:
                return None
            return {"p50": round(float(np.percentile(v, 50)), 3), "p95": round(float(np.percentile(v, 95)), 3),
                    "p99": round(float(np.percentile(v, 99)), 3),
                    "max": round(float(max(v)), 3), "mean": round(float(np.mean(v)), 3), "n": len(v)}
        rtf = [r["rtf"] for r in runs if r["rtf"] is not None]
        summary["distribution"] = {
            "n_clips": len(clips), "n_sentences": len(runs), "repeats_per_clip": args.repeat,
            "sentence_total_ms": dist([r["sentence_total_ms"] for r in runs]),
            "sentence_excl_imread_ms": dist([r["sentence_excl_imread_ms"] for r in runs]),
            "pose_total_ms": dist([r["pose_total_ms"] for r in runs]),
            "pose_ms_per_frame": dist([r["pose_total_ms"] / r["frames_in"] for r in runs]),
            # network only, pooled over every timed frame of every sentence (the >= 1,000-inference row)
            "trt_ms_per_inference": dist([x for r in runs for x in r.get("trt_ms_all", [])]),
            "lm_total_ms": dist([r["lm_ms"]["total"] for r in runs]),
            "decoded_tokens": dist([r["lm_ms"].get("decoded_tokens") for r in runs]),
            "rtf": dict(dist(rtf), frac_le_1=round(sum(x <= 1.0 for x in rtf) / len(rtf), 3)),
            "rtf_excl_imread": dist([r["sentence_excl_imread_ms"] / 1e3 / r["duration_s"]
                                     for r in runs if r["duration_s"]]),
            "J_per_sentence": dist([r.get("J") for r in runs]),
            **({"paced_after_end_ms": dist([r["paced"]["after_end_ms"] for r in runs]),
                "paced_pose_lag_ms": dist([r["paced"]["pose_lag_ms"] for r in runs]),
                "paced_rtf_after_end": dict(
                    dist([r["paced"]["rtf_after_end"] for r in runs if r["paced"]["rtf_after_end"] is not None]),
                    frac_le_1=round(sum(r["paced"]["rtf_after_end"] <= 1.0 for r in runs
                                        if r["paced"]["rtf_after_end"] is not None) / len(runs), 3))}
               if args.paced_capture else {}),
            "dyn_J_per_sentence": dist([r.get("dyn_J") for r in runs]),
            "clip_duration_s": dist([c["duration_s"] for c in clips]),
        }
    print("\n[m1] " + json.dumps({k: v for k, v in summary.items() if k != "square_geom"}, indent=2))
    print(f"[m1] text: {summary['text']!r}")
    if stage_power:
        ck = stage_power.get("_check", {})
        for st in ("pose", "convert", "lm"):
            v = stage_power.get(st)
            if v:
                print(f"[stage] {st:8s} {v['J_per_sentence']:7.3f} J/sentence  "
                      f"{v['avg_watts']:5.3f} W  {v['duration_s']:6.3f} s  "
                      f"n={v['n_samples_per_window']:.0f} samples/window")
        if ck:
            print(f"[stage] sum {ck['stage_sum_J_per_sentence']:.3f} J vs window "
                  f"{ck['window_J_per_sentence']:.3f} J  "
                  f"residual {ck['residual_J']:+.3f} J ({ck['residual_pct']:+.2f}%)")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump({"env": collect(), "summary": summary, "runs": runs, "power": power,
                   "stage_power": stage_power, "course_power": course,
                   "config": vars(args)}, open(args.out, "w"), indent=2)
        print("[m1] wrote", args.out)


if __name__ == "__main__":
    main()
