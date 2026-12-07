// Hold-to-record. The button press is the sentence boundary (WORKSPLIT P12 was dropped for exactly
// this), the box is frozen at the press so one box serves the whole clip as on the board, frames are
// warped on arrival and kept as uint8 (147 KB each), and on release the clip is thinned to the
// operating rate from the camera's OWN timestamps, run through the pose model, guarded, converted
// and translated -- everything on the phone, nothing leaves it.
//
// Order of operations on release mirrors demo_server.Pipeline.translate: thin -> pose per frame ->
// drop non-finite -> square-norm + load_part_kp -> translator.
import Foundation
import CoreMedia
import CoreVideo
import UIKit

struct SentenceOutcome {
    var text: String?
    var framesCaptured = 0
    var framesAfterThinning = 0
    var framesDroppedNonFinite = 0
    var srcFPS: Double = 0
    var keepFPS: Double = 0
    var poseRunMs: [Double] = []      // session.run per kept frame
    var poseStageMs: Double = 0       // whole pose loop incl. normalise + decode
    var lmTimingMs: [String: Double]?   // translator stages: front, encoder, decoder, total
    var tokens: [Int] = []
    var thermal: String = ""
    var batteryBefore: Float = -1, batteryAfter: Float = -1
    var error: String?
    var crop: Crop?
    var bboxNorm: [Float] = []
    var source = "camera"             // or "video": a saved clip through VideoClip
}

/// common/subsample_pkl.py:keep_idx. Python's round() and np.round are half-to-even.
func keepIdx(n: Int, keepFPS: Double, srcFPS: Double) -> [Int] {
    if keepFPS >= srcFPS { return Array(0..<n) }
    let m = max(1, Int((Double(n) * keepFPS / srcFPS).rounded(.toNearestOrEven)))
    var set = Set<Int>()
    for i in 0..<m {
        let v = m == 1 ? 0.0 : Double(n - 1) * Double(i) / Double(m - 1)
        set.insert(Int(v.rounded(.toNearestOrEven)))
    }
    return set.sorted()
}

final class SentenceRecorder {
    private(set) var isRecording = false
    private var frames: [PreparedFrame] = []
    private var stamps: [Double] = []
    private var crop: Crop?
    private var bboxNorm: [Float] = []
    private var sourceWH: (Int, Int) = (0, 0)
    private let lock = NSLock()
    let maxFrames = 900   // ~37 s at 24 fps, demo_server's own cap

    func start(bboxNorm: [Float], frameW: Int, frameH: Int, pp: Preproc) throws {
        let c = try cropXYWH(bboxNorm: bboxNorm, W: frameW, H: frameH)
        lock.lock(); defer { lock.unlock() }
        frames.removeAll(keepingCapacity: true); stamps.removeAll(keepingCapacity: true)
        crop = c; self.bboxNorm = bboxNorm; sourceWH = (frameW, frameH)
        isRecording = true
    }

    /// Called on the camera queue for every frame while recording.
    func ingest(_ pb: CVPixelBuffer, at t: CMTime, pp: Preproc) {
        lock.lock(); defer { lock.unlock() }
        guard isRecording, let c = crop, frames.count < maxFrames else { return }
        frames.append(prepare(pixelBuffer: pb, crop: c, pp: pp))
        stamps.append(CMTimeGetSeconds(t))
    }

    /// Stops, thins, runs pose and the translator, and returns the text plus the phone's own
    /// measurements. Runs on the caller's queue; the pose loop is sequential.
    func finish(pose: RTMWPose, keepFPS: Double, translator: Translator?, beams: Int, pp: Preproc) -> SentenceOutcome {
        lock.lock()
        isRecording = false
        let fr = frames, ts = stamps, c = crop, bb = bboxNorm, wh = sourceWH
        frames = []; stamps = []
        lock.unlock()

        var o = SentenceOutcome()
        o.crop = c; o.bboxNorm = bb; o.keepFPS = keepFPS
        o.framesCaptured = fr.count
        guard fr.count >= 2, let crop = c else { o.error = "too few frames (\(fr.count))"; return o }

        // The clip's own rate, from its timestamps -- never an assumed 29.97 (RESULTS.md 2.9B).
        let src = Double(fr.count - 1) / (ts.last! - ts.first!)
        let idx = keepIdx(n: fr.count, keepFPS: keepFPS, srcFPS: src)
        return Self.run(kept: idx.map { fr[$0] }, framesCaptured: fr.count, srcFPS: src, keepFPS: keepFPS,
                        crop: crop, bboxNorm: bb, sourceWH: wh, pose: pose, translator: translator, beams: beams)
    }

    /// Pose on every kept frame, the finite guard, and the translator. Shared by the camera path and
    /// VideoClip so a saved video is translated by exactly the same code as a live sentence.
    static func run(kept: [PreparedFrame], framesCaptured: Int, srcFPS: Double, keepFPS: Double, crop: Crop,
                    bboxNorm bb: [Float], sourceWH wh: (Int, Int), pose: RTMWPose, translator: Translator?,
                    beams: Int) -> SentenceOutcome {
        var o = SentenceOutcome()
        o.crop = crop; o.bboxNorm = bb; o.keepFPS = keepFPS
        o.framesCaptured = framesCaptured; o.srcFPS = srcFPS
        o.framesAfterThinning = kept.count
        o.thermal = thermalName()
        UIDevice.current.isBatteryMonitoringEnabled = true
        o.batteryBefore = UIDevice.current.batteryLevel

        var kps: [[SIMD2<Float>]] = [], scs: [[Float]] = []
        let t0 = CFAbsoluteTimeGetCurrent()
        for f in kept {
            do {
                // per-frame pool: ORT's ObjC bindings return autoreleased tensors
                let (r, ms) = try autoreleasepool { try pose.infer(f) }
                o.poseRunMs.append(ms)
                if !r.isFinite { o.framesDroppedNonFinite += 1; continue }   // L28: never translate these
                kps.append(r.keypoints); scs.append(r.scores)
            } catch { o.error = "pose: \(error.localizedDescription)"; return o }
        }
        o.poseStageMs = (CFAbsoluteTimeGetCurrent() - t0) * 1e3
        translate(&o, kps: kps, scs: scs, crop: crop, bboxNorm: bb, sourceWH: wh, translator: translator, beams: beams)
        return o
    }

    /// The translator half: keypoints that passed the finite guard -> Uni-Sign inputs -> sentence.
    /// Separate so VideoClip can run pose frame by frame during playback and then call this.
    static func translate(_ o: inout SentenceOutcome, kps: [[SIMD2<Float>]], scs: [[Float]], crop: Crop,
                          bboxNorm bb: [Float], sourceWH wh: (Int, Int), translator: Translator?, beams: Int) {
        if kps.isEmpty { o.error = "every frame failed the finite check -- no person in the box?"; return }
        guard let tr = translator else { o.error = "translator not loaded"; return }
        do {
            let tens = try UniSign.build(kpts: kps, scores: scs, bboxNorm: bb, crop: crop, sourceWH: wh)
            let r = try tr.translate(tens, beams: beams)
            o.text = r.text; o.tokens = r.tokens; o.lmTimingMs = r.timingMs
        } catch { o.error = "translator: \(error.localizedDescription)" }
        o.batteryAfter = UIDevice.current.batteryLevel
    }

    static func thermalName() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"; case .fair: return "fair"
        case .serious: return "serious"; case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }
}
