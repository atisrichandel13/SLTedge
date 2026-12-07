#!/usr/bin/env python3
"""Final presentation deck on PowerPoint's default Office Theme (Aptos, 16:9, standard layouts).
Every number comes from numbers.json (make_numbers.py) or the plots (make_plots.py).
  python presentation/build_deck.py      (needs python-pptx)"""
import copy, json, os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.oxml.ns import qn

D = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(D, "..")
N = json.load(open(os.path.join(D, "numbers.json")))

# office_theme.pptx: a blank presentation saved by PowerPoint itself (File > New), no slides
prs = Presentation(os.path.join(D, "office_theme.pptx"))
M = prs.slide_masters[0]
L = {l.name: l for l in M.slide_layouts}


def number(s):
    """slide number, bottom right, as a real slidenum field"""
    tb = s.shapes.add_textbox(Inches(12.2), Inches(6.95), Inches(0.9), Inches(0.4))
    p = tb.text_frame.paragraphs[0]
    p.alignment = 3  # right
    r = p._p.makeelement(qn("a:fld"), {"id": "{B6F15528-21DE-4FAA-801E-634DDDAF4B2B}", "type": "slidenum"})
    rpr = r.makeelement(qn("a:rPr"), {"lang": "en-US", "sz": "1400"})
    r.append(rpr)
    t = r.makeelement(qn("a:t"), {}); t.text = "‹#›"; r.append(t)
    p._p.append(r)


def bullets(tf, items, size=20, first_clear=True):
    """items: str or (str, level) or list of runs [(text, bold)]"""
    tf.word_wrap = True
    for i, it in enumerate(items):
        lvl = 0
        if isinstance(it, tuple) and isinstance(it[1], int):
            it, lvl = it
        p = tf.paragraphs[0] if (i == 0 and first_clear) else tf.add_paragraph()
        p.level = lvl
        runs = it if isinstance(it, list) else [(it, False)]
        for txt, b in runs:
            r = p.add_run(); r.text = txt; r.font.size = Pt(size if lvl == 0 else size - 2); r.font.bold = b
        p.space_after = Pt(6)


def slide(layout, title, title_size=36):
    s = prs.slides.add_slide(L[layout])
    if s.shapes.title is not None:
        s.shapes.title.text = title
        for p in s.shapes.title.text_frame.paragraphs:
            for r in p.runs:
                r.font.size = Pt(title_size)
    number(s)
    return s


def body(s, idx=1):
    return [ph for ph in s.placeholders if ph.placeholder_format.idx == idx][0]


def text(s, x, y, w, h, items, size=18):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.text_frame.word_wrap = True
    for i, it in enumerate(items):
        p = tb.text_frame.paragraphs[0] if i == 0 else tb.text_frame.add_paragraph()
        runs = it if isinstance(it, list) else [(it, False)]
        for txt, b in runs:
            r = p.add_run(); r.text = txt; r.font.size = Pt(size); r.font.bold = b
        p.space_after = Pt(4)
    return tb


def table(s, rows, x, y, w, colw, size=14, rowh=0.45, bold_first_col=True):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(rowh * len(rows))).table
    for j, cw in enumerate(colw):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, c in enumerate(row):
            cell = t.cell(i, j)
            cell.text = c
            for p in cell.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(size)
                    if j == 0 and i > 0 and bold_first_col:
                        r.font.bold = True
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
    return t


NOTES_SP = (
    '<p:sp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
    '<p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr>'
    '<p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
    '<p:spPr><a:xfrm><a:off x="685800" y="4400550"/><a:ext cx="5486400" cy="3600450"/></a:xfrm></p:spPr>'
    '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')


def notes(s, txt):
    # the template's notes master has no placeholders, so give each notes page a body placeholder
    ns = s.notes_slide
    if ns.notes_text_frame is None:
        from lxml import etree
        ns.shapes._spTree.append(etree.fromstring(NOTES_SP))
    ns.notes_text_frame.text = txt


def remove_body(s):
    for ph in list(s.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)


# 1 ------------------------------------------------------------------ title
s = prs.slides.add_slide(L["Title Slide"])
s.shapes.title.text = "Real-Time Sign Language Translation on a 15 W Jetson Orin Nano"
st = body(s)
st.text_frame.text = "Fnu Atisri and Tushar Goyal · The University of Texas at Dallas"
for line in ["Hardware: NVIDIA Jetson Orin Nano 8 GB, 15 W mode (board jetson-lpcv-04)",
             "CS 6301 Low-Power Computer Vision · Final Presentation · December 2026"]:
    p = st.text_frame.add_paragraph(); p.text = line
for p in st.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(20)
number(s)
notes(s, "Speaker: Tushar. One sentence: we put a sign-language-to-English translator on the Orin Nano at 15 W.")

# 2 ------------------------------------------------------------------ problem
s = slide("Title and Content", "I. Problem and Constraint")
bullets(body(s).text_frame, [
    [("Scenario: ", True), ("a desk or counter device watches a Deaf signer and shows the English sentence when they finish.", False)],
    [("Why on the device: ", True), ("the video shows a person's face and hands, so it never leaves the board, and the device works without a network.", False)],
    [("Binding constraint: P99 real-time factor ≤ 1.00x at 15 W. ", True), ("The wait for the text after the signing ends is no longer than the signing itself, so the device keeps up with a conversation.", False)],
    [("Accuracy floor: BLEU-4 ≥ 21.02 ", True), ("(baseline 22.02 − 1.00). Pass if the 95% CI lower bound of the loss is above −1.00.", False)],
    [("Changed since the proposal: ", True), ("P99 instead of one clip, because the tail is what a user waits for; 931 test clips, the ones with board-extracted poses.", False)],
], size=20)
notes(s, "Speaker: Tushar (~1 min).\n- Scenario first; on-device because it's video of a person and must work offline.\n- RTF = how long you wait for the text after you finish signing, divided by how long you signed. Target 1.00x at P99, 15 W.\n- Floor: at most 1 BLEU-4 point below 22.02, judged by the CI lower bound. The 1.00 point is a declared proxy (the 0.6 spread that framework/precision/subsampling produce on the same checkpoint, rounded up).\n- Changes since proposal: P99 not one clip; 931 clips.")

# 3 ------------------------------------------------------------------ baseline
s = slide("Title and Content", "II. Baseline")
remove_body(s)
text(s, 0.6, 1.55, 12.1, 0.9, [[("Uni-Sign pose-only [1], authors' released weights: ", True),
     ("RTMW-l-m [3] pose at 256×192 as a TensorRT FP16 engine, then ST-GCN + mT5-base [4] translator in PyTorch FP32, beam 4. 32.2 M + 587.7 M parameters.", False)]], size=20)
b = N["main"][0]
sp = lambda c: c.split(" ")[0]
table(s, [["", "BLEU-4", "P50 latency (ms)", "P99 latency (ms)", "P99 RTF (x)", "Energy (J/sentence)"],
          ["Baseline (measured)", b[1], b[2], b[3], b[4], b[5].split(" / ")[0] + " (" + b[5].split(" / ")[1] + " above idle)"],
          ["Target", "≥ 21.02", "—", "—", "≤ 1.00", "—"]],
      0.6, 2.65, 12.1, [2.3, 1.3, 2.2, 2.4, 1.8, 2.1], size=16, rowh=0.5)
text(s, 0.6, 4.3, 12.1, 0.7, ["jetson-lpcv-04, 15 W · 100 test clips (0.4–32 s) × 3 repeats = 300 sentences per session, 2 sessions, mean [range] · energy from the course power_window.py · new measurement (Dec 5–6), same protocol as Milestone 2."], size=14)
text(s, 0.6, 5.05, 12.1, 1.8, [[("Why not a smaller model, lower resolution or a cascade? ", True),
     ("The translator alone already takes 0.84x at P99, so on a recorded clip pose would have to fit in the rest, about 4x faster than RTMW at 24 fps. Smaller pose models already fail the floor (RTMPose-l −1.04 [−1.73, −0.35], RTMPose-m −1.95 [−2.73, −1.16] BLEU-4). Lower resolution and a detector cascade: not measured.", False)]], size=18)
notes(s, "Speaker: Tushar (~1 min).\n- Name it: Uni-Sign pose-only, released checkpoint; RTMW-l-m 256x192 TensorRT FP16 (what we'd deploy without the project); translator ST-GCN + mT5-base, PyTorch FP32 (TF32 math), beam 4.\n- The gap: P99 RTF 2.16x against 1.00x.\n- Smaller model: the translator alone is 0.84x at P99 (measured: translator time / clip length), so pose would need ~4x speed-up on recorded clips. RTMPose-l/m fail the floor (Mac CPU FP32, 931 clips, paired bootstrap). We did not measure lower resolution or a cascade - say so if asked.")

# 4 ------------------------------------------------------------------ pipeline
s = slide("Title and Content", "III. Compression Pipeline")
remove_body(s)
boxes = [(0.5, 1.9, "Camera frames\n24–60 fps"),
         (2.95, 2.1, "S3: keep 24 fps\nround(24n/r) frames,\nevenly spaced"),
         (5.6, 2.25, "RTMW-l-m 256×192\nTensorRT FP16\n133 keypoints/frame"),
         (8.4, 2.35, "ST-GCN + mT5-base\n≤ 256 frames, beam 4\nS1: vocab 250,112 → 26,025"),
         (11.3, 1.5, "English\nsentence")]
prev = None
for x, w, t in boxes:
    sh = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(1.75), Inches(w), Inches(1.45))
    sh.text_frame.text = t
    sh.text_frame.word_wrap = True
    for p in sh.text_frame.paragraphs:
        for r in p.runs:
            r.font.size = Pt(15)
    if prev is not None:
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, prev, Inches(2.475), Inches(x), Inches(2.475))
        c.line.width = Pt(2)
        ln = c.line._get_or_add_ln()
        ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    prev = Inches(x + w)
nb = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(5.6), Inches(3.45), Inches(2.25), Inches(0.75))
nb.fill.background(); nb.line.dash_style = 4
nb.text_frame.text = "S2 FP16 pose: not built\n(FP16 is the baseline)"
for p in nb.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(14); r.font.color.rgb = __import__("pptx").dml.color.RGBColor(0x40, 0x40, 0x40)
text(s, 0.5, 3.45, 5.0, 0.8, ["Measured (M): every pose inference, every sentence end to end, energy over the 300 sentences."], size=14)
text(s, 8.4, 3.45, 4.4, 0.8, ["Pose engine checked: 221 of 224 layers run in FP16 (the other 3 are input/output casts)."], size=14)
bullets_box = s.shapes.add_textbox(Inches(0.5), Inches(4.4), Inches(12.3), Inches(2.5)).text_frame
bullets_box.word_wrap = True
for i, (h, t) in enumerate([
        ("S1 vocabulary pruning: ", "delete the rows of the token embedding and output projection for ids never seen in train + dev sentences. Dense, no sparsity; peak GPU memory 2.69 → 1.11 GB."),
        ("S3 frame rate: ", "frames not kept are never decoded or sent to pose."),
        ("New since M2: ", "pose runs during the signing (frames processed as the camera delivers them), and a pose encoder fine-tuned at 24 fps (5.35 M params, 3 seeds)."),
        ("Deviations: ", "M2 built S1 from train + dev + test sentences; rebuilt without test, 0 of 931 predictions changed. The 30 fps point of the proposed sweep is not run yet (the source-rate rows, median 30 fps, stand in).")]):
    p = bullets_box.paragraphs[0] if i == 0 else bullets_box.add_paragraph()
    for txt, bd in ((h, True), (t, False)):
        r = p.add_run(); r.text = txt; r.font.size = Pt(18); r.font.bold = bd
    p.space_after = Pt(6)
notes(s, "Speaker: Tushar (~1.5 min), hand over to Atisri at the end.\n- Left to right: frames -> S3 keeps 24 fps (round(24n/r), evenly spaced, the rest never decoded) -> RTMW FP16 engine (221 of 224 layers FP16) -> translator with S1 -> text.\n- S2 dashed: not built, because FP16 is the deploy precision and belongs in the baseline.\n- New since M2: pose during the signing (a scheduling change, not compression) and the 24 fps fine-tuned encoder.\n- Deviation: S1 vocabulary used test sentences in M2; rebuilt from train+dev only, no prediction changed.")

# 5 ------------------------------------------------------------------ comparison
s = slide("Title and Content", "IV. Results: Comparison")
remove_body(s)
hdr = ["Configuration", "BLEU-4 (Δ [95% CI])", "P50 latency (ms)", "P99 latency (ms)", "P99 RTF (x)", "Energy (J/sentence) gross [range] / above idle"]
table(s, [hdr] + N["main"] + [N["ft"]], 0.4, 1.6, 12.5, [2.2, 2.45, 1.9, 2.1, 1.75, 2.1], size=14, rowh=0.55)
text(s, 0.5, 5.3, 12.3, 1.6, [
    "Rows 1–4 are the pipeline in order. The last row is an alternative on recorded clips, not yet combined with row 4.",
    "Mean of 2 sessions [range], 300 sentences each, jetson-lpcv-04, 15 W; one inference = one sentence. BLEU-4 on 931 clips, paired bootstrap, 2,000 resamples. † Wait after the signing ends; row 4's gross energy includes idling between camera frames. All latency and energy numbers are new (Dec 5–6), same protocol as Milestone 2."], size=14)
notes(s, "Speaker: Atisri (~1 min).\n- S1: translator 19% faster (P50 2,105 -> 1,699 ms), energy 43.2 -> 39.6 J; BLEU -0.36, CI includes 0.\n- + 24 fps: P99 RTF 2.05 -> 1.41x, energy 35.6 J (-18% vs baseline). Still outside.\n- + pose during signing: the wait after you stop signing is 1.7 s at P50 and 3.9 s at P99; P99 RTF 0.84x; same texts as 24 fps.\n- Last row: fine-tuned encoder +0.67 BLEU over baseline (CI excludes 0), same latency as 24 fps; not yet measured with pose during signing.\n- Spread: two sessions, second in reverse order; P50 and energy within 4%, P99 within 8%.")

# 6 ------------------------------------------------------------------ tradeoff
s = slide("Two Content", "IV. Results: Tradeoff and Decision Rule")
for ph in list(s.placeholders):
    if ph.placeholder_format.idx in (1, 2):
        ph._element.getparent().remove(ph._element)
s.shapes.add_picture(os.path.join(D, "tradeoff.png"), Inches(0.4), Inches(1.6), width=Inches(7.9))
text(s, 8.5, 1.7, 4.4, 5.1, [
    [("Milestone 1 decision rule: ", True), ("“The project succeeds if the compressed pipeline reaches a real-time factor of at most 1.00x at 15 W and the BLEU-4 loss against baseline has a 95% confidence interval whose lower bound is above −1.00 point.”", False)],
    "",
    [("Where we stand: inside the target. ", True), ("24 fps + pose during signing: P99 RTF 0.84x; BLEU-4 loss −0.29, CI lower bound −0.84.", False)],
    "",
    "On recorded clips every configuration is outside at P99; 8 fps is under 1.00x but 4.75 below the floor."], size=18)
notes(s, "Speaker: Atisri (~1 min). Say the rule out loud, then: inside the target.\n- On recorded clips nothing is inside at P99; the frame-rate sweep shows the tradeoff (16 fps 1.17x, 12 fps 1.02x at 19.18, 8 fps 0.93x at 16.27). Beam width moves along the same line.\n- The orange diamond (fine-tuned encoder) is the most accurate point; not yet measured with pose during signing.")

# 7 ------------------------------------------------------------------ tail
s = slide("Two Content", "V. Analysis: Where the Tail Comes From")
for ph in list(s.placeholders):
    if ph.placeholder_format.idx in (1, 2):
        ph._element.getparent().remove(ph._element)
s.shapes.add_picture(os.path.join(D, "tail.png"), Inches(0.4), Inches(1.6), width=Inches(7.5))
tb = s.shapes.add_textbox(Inches(8.2), Inches(1.7), Inches(4.7), Inches(5.1)).text_frame
tb.word_wrap = True
for i, t in enumerate([
        "The P99 tail is the shortest clips: every sentence over 1.00x at 24 fps is from a clip shorter than 6 s.",
        "Pose costs ≈ 0.6 s per second of video; the translator adds a fixed 0.35–0.9 s per sentence, longer than a 0.5 s clip.",
        "Running pose while the person signs takes pose out of the wait: 121 → 2 of 600 sentences over 1.00x.",
        "S3 helps because 66 of the 100 clips were recorded above 24 fps (up to 60)."]):
    p = tb.paragraphs[0] if i == 0 else tb.add_paragraph()
    r = p.add_run(); r.text = "• " + t; r.font.size = Pt(18)
    p.space_after = Pt(10)
notes(s, "Speaker: Atisri (~45 s). Attribution.\n- Grey: the clip is already recorded, so you wait for pose plus translator. Blue: pose ran while you signed, so you wait only for the translator.\n- Long clips were never the problem at 24 fps. The tail is short clips where the translator's fixed cost is longer than the clip.\n- That's why compression alone stopped at 1.41x.")

# 8 ------------------------------------------------------------------ lessons
s = slide("Title and Content", "V. Analysis: Lessons")
bullets(body(s).text_frame, [
    [("MACs vs time: ", True), ("S1 cut decoder MACs per token 2.4x (291 → 119 M) but decoder time only 1.26x (93 → 74 ms per token): the output projection was 66% of the MACs but about 20% of the time on the board.", False)],
    [("Surprise: ", True), (f"24 fps did not lower P99 latency in ms, because long clips still ran pose on every frame though the translator reads only 256. Picking the 256 first: {N['cap_p99_ms'][0]:,} → {N['cap_p99_ms'][1]:,} ms, same texts.", False)],
    [("Did not work: ", True), ("beam 2 and 1 are faster but −0.52 and −1.73 BLEU-4; reading 512 frames gives no gain; the FP32 pose engine is 1.48x slower and no more accurate (FP16 − FP32: +0.15 [−0.15, +0.42] BLEU-4, October run).", False)],
    [("Threats ruled out: ", True), ("second session in reverse order (P50 and energy within 4%, same texts); vocabulary leak fixed with 0 predictions changed; clean-board gate on every arm.", False)],
    [("Judgment: ", True), ("compression was necessary but not sufficient. Scheduling alone could not save the baseline: its translator by itself is 1.25x at P99 (S1 alone 1.01x, S1 + S3 0.84x). Overlapping pose with capture then closed the gap.", False)],
], size=18)
notes(s, "Speaker: Atisri (~1 min). If short on time, say only MACs vs time, Surprise and Judgment.\n- MACs: S1 removed 90% of the output projection's MACs and saved 19 ms per token; the other 74 ms are the 12 decoder layers S1 doesn't touch.\n- Judgment: translator-only RTF = translator time / clip length, measured in the same runs; it is a lower bound on any schedule.\n- Surprise: P99 in ms is set by the 32 s clip (773 frames at 24 fps, translator reads 256).\n- Threats: board 15 W, 612 MHz, other users <= 5.5% of one core, logged per arm.")

# 9 ------------------------------------------------------------------ summary
s = slide("Title and Content", "Summary")
bullets(body(s).text_frame, [
    [("Result: inside the target. ", True), ("P99 RTF 0.84x at 15 W (target ≤ 1.00x), BLEU-4 21.73 vs 22.02 (CI lower bound −0.84, floor −1.00).", False)],
    [("How: ", True), ("S1 vocabulary pruning + S3 24 fps took P99 RTF from 2.16x to 1.41x and cut energy 18% (43.2 → 35.6 J per sentence); running pose during the signing took it to 0.84x.", False)],
    [("Accuracy upside: ", True), ("the encoder fine-tuned at 24 fps is +0.67 BLEU-4 over the baseline, CI [+0.08, +1.30] (recorded clips).", False)],
    [("Lesson: ", True), ("compression was necessary but not sufficient; scheduling closed the gap.", False)],
    [("Next, for the final report: ", True), ("fine-tuned encoder + 256 frames before pose + pose during signing measured together; the 30 fps point.", False)],
], size=20)
notes(s, "Speaker: Atisri. Read the result line.\nLikely questions:\n- Is pose-during-signing fair? Same 300 sentences and the same RTF definition (wait after the signing ends / signing length); for recorded clips that wait is the whole processing time. Frames are released at their capture times.\n- Precision: 221 of 224 layers FP16 (trtexec layer info, rebuilt engine, same ONNX and flags).\n- Spread: two sessions, reverse order; 0.84x is 0.838-0.845.\n- Would scheduling alone have worked? No: even with pose fully hidden, the baseline translator alone is 1.25x at P99 (measured translator time / clip length; S1 alone 1.01x). We did not run the baseline with pose during signing; this is a lower bound on it.\n- 30 fps: not run yet; the source-rate rows (median 30 fps) stand in.")

# 10 ----------------------------------------------------------------- thank you
s = prs.slides.add_slide(L["Title Slide"])
s.shapes.title.text = "Thank You! Questions?"
st = body(s)
st.text_frame.text = "Inside the target: P99 RTF 0.84x at 15 W, BLEU-4 21.73 vs 22.02 (CI lower bound −0.84)"
for p in st.text_frame.paragraphs:
    for r in p.runs:
        r.font.size = Pt(22)
number(s)
notes(s, "Leave this slide up during questions. It restates the result so it is not only a 'Thank you' slide (the handout penalises ending on one).")

# 11 ----------------------------------------------------------------- references
s = slide("Title and Content", "References")
remove_body(s)
text(s, 0.5, 1.5, 12.3, 3.6, [
    "[1] Z. Li et al., “Uni-Sign: Toward unified sign language understanding at scale,” ICLR 2025. Code: github.com/ZechengLi19/Uni-Sign; weights: huggingface.co/ZechengLi19/Uni-Sign",
    "[2] D. Shi et al., “Open-domain sign language translation learned from online video” (OpenASL dataset), EMNLP 2022",
    "[3] T. Jiang et al., “RTMW: Real-time multi-person 2D and 3D whole-body pose estimation,” arXiv:2407.08634, 2024",
    "[4] L. Xue et al., “mT5: A massively multilingual pre-trained text-to-text transformer,” NAACL 2021. Weights: huggingface.co/google/mt5-base",
    "[5] MMPose Contributors, “OpenMMLab pose estimation toolbox and benchmark,” github.com/open-mmlab/mmpose, 2020",
    "[6] NVIDIA Corporation, “NVIDIA TensorRT documentation,” May 23, 2026, docs.nvidia.com/deeplearning/tensorrt/10.x.x/index.html",
    "[7] A. Abdaoui et al., “Load what you need: Smaller versions of multilingual BERT,” SustaiNLP, EMNLP 2020",
    "[8] M. Post, “A call for clarity in reporting BLEU scores,” WMT 2018 · [9] P. Koehn, “Statistical significance tests for machine translation evaluation,” EMNLP 2004",
    "[10] T. Wolf et al., “Transformers,” EMNLP Demos 2020 · [11] F. Atisri and T. Goyal, “SLTedge: code and raw measurements,” github.com/atisrichandel13/SLTedge"], size=14)
text(s, 0.5, 5.15, 12.3, 1.75, [
    [("Contributions: ", True), ("Fnu Atisri: translator side: vocabulary pruning and its leak-free rebuild, accuracy evaluation and paired bootstrap, 24 fps fine-tuning, measurement driver and energy path, board runs, pose during signing. Tushar Goyal: pose side: RTMW TensorRT engine, 931-clip keypoints and measurement frames, clean-board gate and course power-log mount, board evaluation of the fine-tuned pose stack. Both contributed equally.", False)],
    [("AI use: ", True), ("we used Anthropic's Claude (Claude Code) to write the pipeline and measurement code, run the board measurements, make the plots, and draft the slide text and speaker notes; every number comes from our own runs.", False)]], size=14)

# backups ------------------------------------------------------------
s = slide("Title and Content", "Backup: All 13 Board Configurations", 32)
remove_body(s)
table(s, [["Configuration", "BLEU-4", "P50 (ms)", "P99 (ms)", "RTF P50 (x)", "RTF P99 (x)", "RTF ≤ 1 (%)", "J gross", "J above idle"]] + N["full"],
      0.5, 1.3, 12.3, [3.6, 1.0, 1.1, 1.1, 1.05, 1.05, 1.15, 1.0, 1.25], size=14, rowh=0.36)
text(s, 0.5, 6.85, 11.5, 0.4, ["Mean of 2 sessions, 300 sentences each, lpcv-04, 15 W. † wait after the signing ends. FP32 pose: not scored on the board."], size=14)

s = slide("Title and Content", "Backup: Accuracy (931 clips, paired bootstrap)", 32)
remove_body(s)
table(s, [["Comparison", "BLEU-4 Δ [95% CI]", "ROUGE-L Δ [95% CI]", "BLEU-4 sign established"]] + N["cis"],
      0.5, 1.45, 12.3, [3.9, 3.0, 3.0, 2.4], size=14, rowh=0.37)

s = slide("Title and Content", "Backup: Protocol and Precision", 32)
bullets(body(s).text_frame, [
    "Latency: 100 test clips at duration quantile midpoints (0.4–32.2 s), 3 repeats, batch 1, warm-up 200 pose inferences + 1 sentence; end to end from the first JPEG read to the text.",
    "Pose during signing: frame k is released at its capture time (source index / source fps); the record adds the wait after the last frame's capture.",
    "Energy: course power_window.py over the board's power log; 10 s idle window before each arm; busy window = the 300 timed sentences.",
    "Clean-board gate before every arm: 15 W, GPU max 612 MHz, no other user over 1% CPU, GPU idle, die under 60 °C; logged.",
    "Precision: engine rebuilt with detailed profiling from the same ONNX and flags (same speed): 221 of 224 layers FP16, all 96 convolutions included.",
    "Sparsity: none; S1 deletes whole rows, so the board runs smaller dense matrix multiplies. Translator: FP32 with TF32 math; TF32 off changes 5 of 931 sentences.",
], size=18)

out = os.path.join(ROOT, "atisri_goyal_presentation.pptx")
prs.save(out)
print("wrote", out, len(prs.slides._sldIdLst), "slides")
