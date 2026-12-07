// Glue between the UI and the pipeline pieces. AppModel is main-actor state for the view; FramePump
// is the camera-queue side (detector, recorder) and never touches the UI except to post a box.
import Foundation
import SwiftUI
import CoreMedia
import AVFoundation

/// Timestamped log, to stdout (devicectl --console) and to the screen, so the app's state is
/// visible from the Mac and from the phone without guessing.
final class LogStore: ObservableObject {
    static let shared = LogStore()
    @Published var lines: [String] = []
    private let t0 = CFAbsoluteTimeGetCurrent()
    func add(_ s: String) {
        let line = String(format: "%7.1fs  %@", CFAbsoluteTimeGetCurrent() - t0, s)
        print("[sltedge] \(line)")
        DispatchQueue.main.async { self.lines.append(line); if self.lines.count > 40 { self.lines.removeFirst() } }
    }
}
func log(_ s: String) { LogStore.shared.add(s) }

/// Runs on the camera queue. Warping a frame on the main actor at 30 fps would stall the UI and
/// drop frames, so the recorder is fed here and only the detector's box is posted back.
final class FramePump {
    let recorder = SentenceRecorder()
    private let detector = PersonBox()
    let pp: Preproc
    private var counter = 0
    var onBox: (([Float]?) -> Void)?

    init(pp: Preproc) { self.pp = pp }

    func handle(_ pb: CVPixelBuffer, _ t: CMTime) {
        if recorder.isRecording {
            recorder.ingest(pb, at: t, pp: pp)
            return
        }
        counter += 1
        if counter % 6 == 0 {     // ~5 Hz detector while idle; frozen at the press
            let box = detector.detect(pb)
            onBox?(box)
        }
    }
}

@MainActor
final class AppModel: ObservableObject {
    @Published var status = "starting"
    @Published var translation = ""
    @Published var lastOutcome: SentenceOutcome?
    @Published var liveBox: [Float]? = nil          // normalised, top-left origin
    @Published var isRecording = false
    @Published var busy = false
    @Published var compute: Compute = .cpuNE { didSet { if !applyingArgs { reloadPose() } } }
    @Published var variant: PoseVariant = .fp32 { didSet { if !applyingArgs { reloadPose() } } }
    @Published var beams = 4
    private var applyingArgs = false
    /// Launch arguments, so a measurement can be started from the Mac with devicectl and read from the
    /// console without anyone tapping: -autoParity  -poseVariant fp32|fp16head  -compute ALL|CPUAndGPU|...
    private let autoParity = ProcessInfo.processInfo.arguments.contains("-autoParity")
    @Published var translatorState = "translator: not loaded"
    @Published var keepFPS: Double = 24
    @Published var parity: ParitySummary?
    @Published var parityProgress = ""
    /// First kept frame of the last saved video, box drawn on it; shown instead of the camera preview.
    /// The video being shown (and translated) in place of the camera; nil = live camera.
    @Published var videoURL: URL?
    private var videoIsTemporary = false
    /// What went wrong, in words for the person holding the phone; the detail goes to status/log.
    @Published var errorText = ""
    /// The original Uni-Sign model's sentence for this clip (released checkpoint + full mT5, beam 4),
    /// from <name>.baseline.txt next to a sample; empty when there is none (e.g. a Photos video).
    @Published var baselineText = ""
    /// Pose during playback (VideoClip `paced`); off = all frames as fast as they decode.
    @Published var pacedVideo = true
    /// Both models loaded: nothing can be started before this, so no run goes without the translator.
    var ready: Bool { pose != nil && translatorLoaded }
    @Published private var translatorLoaded = false
    /// Videos pushed into Documents/videos with devicectl (the Mac cannot write to Photos), each with
    /// an optional <name>.txt holding its reference sentence (logged with the run, not shown).
    @Published var samples: [URL] = []

    static var samplesDir: URL {
        FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0].appendingPathComponent("videos")
    }
    func refreshSamples() {
        let fm = FileManager.default
        samples = ((try? fm.contentsOfDirectory(at: Self.samplesDir, includingPropertiesForKeys: nil)) ?? [])
            .filter { ["mp4", "mov", "m4v"].contains($0.pathExtension.lowercased()) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    let camera = CameraController()
    private var pump: FramePump!
    private var pose: RTMWPose?
    private var translator: Translator?
    private let work = DispatchQueue(label: "sltedge.work", qos: .userInitiated)

    init() {
        let pp: Preproc
        do {
            pp = try Preproc.loadFromBundle()
            try camera.configure()
        } catch { status = "setup failed: \(error.localizedDescription)"; log("setup FAILED: \(error)"); return }
        log("setup: preproc \(pp.width)x\(pp.height), camera configured (\(CameraController.position == .back ? "back" : "front"))")
        applyingArgs = true
        let args = ProcessInfo.processInfo.arguments
        if let i = args.firstIndex(of: "-poseVariant"), i + 1 < args.count {
            variant = PoseVariant.allCases.first { $0.short == args[i + 1] } ?? .fp32 }
        if let i = args.firstIndex(of: "-compute"), i + 1 < args.count {
            compute = Compute(rawValue: args[i + 1]) ?? .cpuNE }
        applyingArgs = false
        pump = FramePump(pp: pp)
        pump.onBox = { [weak self] box in DispatchQueue.main.async { self?.liveBox = box } }
        let pump = self.pump!
        camera.onFrame = { pb, t in pump.handle(pb, t) }
        reloadPose()
        AVCaptureDevice.requestAccess(for: .video) { ok in
            DispatchQueue.main.async {
                if ok { self.camera.start() } else { self.status = "camera permission denied" }
            }
        }
    }

    /// ORT's CoreML provider compiles the pose graph into tmp/onnxruntime-*.mlmodelc (~80 MB) on every
    /// session creation and never deletes it: 41 launches had left 3.3 GB and filled the phone
    /// ("No space left on device" in the next compile). Only one session exists at a time, so every
    /// earlier copy is stale when a new one is about to be made.
    private static func removeStaleCoreMLCompiles() {
        let fm = FileManager.default, tmp = fm.temporaryDirectory
        let old = ((try? fm.contentsOfDirectory(atPath: tmp.path)) ?? []).filter { $0.hasPrefix("onnxruntime-") }
        for n in old { try? fm.removeItem(at: tmp.appendingPathComponent(n)) }
        if !old.isEmpty { log("cleanup: removed \(old.count) stale CoreML compiles from tmp") }
    }

    private func reloadPose() {
        guard let pump = pump else { return }
        pose = nil
        Self.removeStaleCoreMLCompiles()
        let c = compute, v = variant, pp = pump.pp
        busy = true; status = "loading pose model (\(v.label), \(c.rawValue))"
        log("pose: loading \(v.rawValue) via CoreML EP, compute=\(c.rawValue); first time includes the CoreML compile")
        work.async {
            do {
                let p = try RTMWPose(compute: c, variant: v, pp: pp)
                log(String(format: "pose: session created in %.1fs; warming up", p.loadSeconds))
                let blank = PreparedFrame(chw: [UInt8](repeating: 0, count: 3 * pp.width * pp.height),
                                          center: .zero, scale: SIMD2<Float>(1, 1), crop: Crop(x: 0, y: 0, w: 2, h: 2))
                var ms: [Double] = []
                for _ in 0..<5 { ms.append(try p.infer(blank).1) }
                log("pose: warm-up run ms " + ms.map { String(format: "%.1f", $0) }.joined(separator: " "))
                DispatchQueue.main.async {
                    self.pose = p; self.busy = false
                    self.status = String(format: "ready (%@, %@, load %.1fs)", v.label, c.rawValue, p.loadSeconds)
                    self.loadTranslatorIfPresent()
                }
            } catch {
                log("pose: LOAD FAILED: \(error)")
                DispatchQueue.main.async {
                    self.busy = false; self.status = "pose load failed: \(error.localizedDescription)"
                    self.errorText = "The pose model failed to load."
                }
            }
        }
    }

    /// The translator graphs are pushed to Documents/models by devicectl; load them once if present.
    func loadTranslatorIfPresent() {
        guard translator == nil else { if autoParity { runParity() }; return }
        guard Translator.available else {
            translatorState = "translator: graphs not in Documents/models -- push them with devicectl"
            errorText = "The translator model is not on this phone yet."
            log(translatorState); return
        }
        translatorState = "translator: loading 1.46 GB of graphs..."
        log("translator: loading front/encoder/decoder_init/decoder_step from Documents/models")
        work.async {
            do {
                let t = try Translator()
                log(String(format: "translator: loaded in %.1fs", t.loadSeconds))
                DispatchQueue.main.async {
                    self.translator = t; self.translatorLoaded = true; self.translatorState = String(format: "translator: ready (%.1fs load)", t.loadSeconds)
                    if self.autoParity { self.runParity() }
                    self.startAutoVideo()
                }
            } catch {
                log("translator: LOAD FAILED: \(error)")
                DispatchQueue.main.async {
                    self.translatorState = "translator: load failed: \(error.localizedDescription)"
                    self.errorText = "The translator failed to load."
                }
            }
        }
    }

    func pressBegan() {
        guard !busy, pose != nil, !isRecording, let pump = pump else { return }
        guard ready else { return }
        guard let box = liveBox else { status = "no person box -- stand in frame"; errorText = "Step into the frame so your shoulders are visible."; return }
        let (w, h) = camera.frameSize
        do {
            try pump.recorder.start(bboxNorm: box, frameW: w, frameH: h, pp: pump.pp)
            isRecording = true; status = "recording"; translation = ""; errorText = ""; baselineText = ""
        } catch { status = "box: \(error.localizedDescription)" }
    }

    func pressEnded() {
        guard isRecording, let pose = pose, let pump = pump else { return }
        isRecording = false; busy = true; status = "pose on phone..."
        let tr = translator
        if tr == nil { log("sentence: the translator is not loaded; nothing will translate") }
        let keep = keepFPS, comp = "\(variant.short)/\(compute.rawValue)", nb = beams
        work.async {
            let o = pump.recorder.finish(pose: pose, keepFPS: keep, translator: tr, beams: nb, pp: pump.pp)
            Metrics.record(o, compute: comp)
            DispatchQueue.main.async {
                self.lastOutcome = o; self.busy = false
                self.translation = o.text ?? ""
                if let e = o.error { self.status = e; self.errorText = "Could not translate: \(e)"; log("sentence: \(e)") }
                else { self.status = Self.summary(o); log("sentence: \(self.status) -> \(o.text ?? "")") }
            }
        }
    }

    static func summary(_ o: SentenceOutcome) -> String {
        let p50 = o.poseRunMs.sorted()[o.poseRunMs.count / 2]
        var s = String(format: "%d/%d frames, pose %.0f ms (%.1f ms/frame p50)", o.framesAfterThinning, o.framesCaptured, o.poseStageMs, p50)
        if let lm = o.lmTimingMs {
            s += String(format: ", LM %.0f ms (front %.0f, enc %.0f, dec %.0f / %.0f tok)", lm["total"] ?? 0, lm["front"] ?? 0, lm["encoder"] ?? 0, lm["decoder"] ?? 0, lm["decoder_steps"] ?? 0)
        }
        return s + ", \(o.thermal)"
    }

    /// A saved video through the same pose + translator as a live sentence. The video plays (muted,
    /// looping) in the camera's frame while it is translated; the camera itself is stopped, as in the
    /// parity test, so it does not compete with the pose model.
    /// `temporary`: a picker copy in tmp, deleted when the user goes back to the camera; a sample in
    /// Documents/videos is kept.
    func translateVideo(_ url: URL, name: String, temporary: Bool = true) {
        guard let pump = pump else { log("video: setup failed earlier"); return }
        guard ready, !busy, !isRecording, let pose = pose, let tr = translator else {
            log("video: picked before the models were ready or while busy -- ignored")
            if temporary { try? FileManager.default.removeItem(at: url) }
            return
        }
        let keep = keepFPS, nb = beams, pp = pump.pp, comp = "\(variant.short)/\(compute.rawValue)"
        removeTemporaryVideo()
        videoURL = url; videoIsTemporary = temporary
        busy = true; translation = ""; errorText = ""; status = "reading \(name)..."
        baselineText = temporary ? "" : ((try? String(contentsOf: url.deletingPathExtension()
            .appendingPathExtension("baseline.txt"), encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
        let start = CFAbsoluteTimeGetCurrent(), paced = pacedVideo
        let refURL = url.deletingPathExtension().appendingPathExtension("txt")
        let reference = temporary ? "" : ((try? String(contentsOf: refURL, encoding: .utf8))?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "")
        camera.stop()
        log("video: \(name)")
        Task {
            do {
                let asset = AVURLAsset(url: url)
                guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw VideoError.noVideoTrack }
                let tf = try await track.load(.preferredTransform)
                let r: VideoRun = try await withCheckedThrowingContinuation { c in
                    work.async {
                        c.resume(with: Result {
                            try VideoClip.run(asset: asset, track: track, transform: tf, start: start, paced: paced,
                                              pose: pose, translator: tr, beams: nb, keepFPS: keep, pp: pp) { s in
                                DispatchQueue.main.async { self.status = s } }
                        })
                    }
                }
                let o = r.outcome
                Metrics.record(o, compute: comp, extra: ["video_name": name, "reference": reference, "video_seconds": r.seconds,
                                                         "paced": r.paced, "total_ms": r.totalMs, "after_end_ms": r.afterEndMs,
                                                         "rtf": r.rtf, "truncated": r.truncated])
                lastOutcome = o; translation = o.text ?? ""
                if let e = o.error { status = "video: \(e)"; errorText = "Could not translate this video: \(e)"; log("video: \(e)") }
                else {
                    status = String(format: "video %.1f s, %@: RTF %.2fx (wait after the end %.0f ms; total %.0f ms). ",
                                    r.seconds, r.paced ? "pose during playback" : "after the whole video", r.rtf,
                                    r.afterEndMs, r.totalMs) + Self.summary(o)
                    log("video: \(status) -> \(o.text ?? "")")
                }
            } catch {
                status = "video: \(error.localizedDescription)"; log("video: FAILED: \(error.localizedDescription)")
                errorText = "Could not translate this video: \(error.localizedDescription)"
            }
            busy = false
        }
    }

    /// -autoVideo <file in Documents/videos> [-unpaced]: start that sample as soon as both models are
    /// loaded, so a measurement can be run from the Mac with devicectl without anyone tapping.
    private func startAutoVideo() {
        let a = ProcessInfo.processInfo.arguments
        guard let i = a.firstIndex(of: "-autoVideo"), i + 1 < a.count else { return }
        if a.contains("-unpaced") { pacedVideo = false }
        refreshSamples()
        let u = Self.samplesDir.appendingPathComponent(a[i + 1])
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { self.translateVideo(u, name: u.lastPathComponent, temporary: false) }
    }

    /// Back to the live camera view after a video.
    func clearVideo() {
        guard !busy else { return }
        removeTemporaryVideo()
        videoURL = nil; translation = ""; errorText = ""; baselineText = ""
        camera.start()
    }

    private func removeTemporaryVideo() {
        if videoIsTemporary, let u = videoURL { try? FileManager.default.removeItem(at: u) }
        videoIsTemporary = false
    }

    func runParity() {
        guard let pump = pump else { log("parity: tapped but setup failed earlier"); return }
        guard !busy else { log("parity: tapped while busy (\(status)) -- ignored"); return }
        guard let pose = pose else { log("parity: tapped but no pose model is loaded"); return }
        busy = true; parity = nil; status = "parity test running"
        log("parity: starting 299 frames on \(pose.compute.rawValue)")
        let pp = pump.pp, tr = translator
        // The camera and the person detector compete with the pose model for the same silicon; a
        // latency number is only clean with them stopped.
        camera.stop()
        log("parity: camera stopped for the measurement")
        work.async {
            var s = ParityTest.run(pose: pose, pp: pp) { i, n in
                if i % 50 == 0 || i == n { log("parity: \(i)/\(n)") }
                DispatchQueue.main.async { self.parityProgress = "\(i)/\(n)" }
            }
            if s.error == nil, let tr = tr, let (text, tm, T) = ParityTest.translateClip(results: s.results, translator: tr) {
                let ok = text == ParityTest.expectedBeam4
                log(String(format: "parity translate: T=%d, front %.0f ms, encoder %.0f ms, decoder %.0f ms (%.0f steps) -> %@", T, tm["front"] ?? 0, tm["encoder"] ?? 0, tm["decoder"] ?? 0, tm["decoder_steps"] ?? 0, text))
                log("parity translate: \(ok ? "MATCHES the Mac ONNX/PyTorch beam-4 sentence" : "DIFFERS from the Mac ONNX/PyTorch beam-4 sentence")")
                s.error = nil
            }
            s.results = []
            DispatchQueue.main.async {
                self.parity = s; self.busy = false
                self.camera.start()
                if let e = s.error { self.status = "parity: \(e)"; log("parity: FAILED: \(e)") }
                else {
                    let a = s.runMs.sorted()
                    self.status = String(format: "parity done: %d frames, run p50 %.1f ms, nonfinite %d -> %@",
                                         s.nFrames, a[a.count / 2], s.nNonFinite, (s.outputPath as NSString).lastPathComponent)
                    log(self.status)
                }
            }
        }
    }
}
