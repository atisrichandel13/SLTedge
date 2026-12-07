// Translate a saved video: the same pipeline as hold-to-record, fed from a file instead of the camera.
//
// The clip's own presentation timestamps set the source rate (never the container's nominal rate),
// keep_idx thins to the operating rate BEFORE anything is decoded into the warp, and the person box is
// found on the first kept frames and then frozen for the whole clip, as at the press in live mode.
// Frames are turned upright with the track's preferredTransform (a phone video is stored landscape
// with a 90-degree flag) and scaled so the long side is at most 1280, the camera path's 1280x720.
// Nothing is mirrored: a front-camera recording keeps whatever handedness the file has.
import AVFoundation
import CoreImage
import CoreTransferable
import UniformTypeIdentifiers
import UIKit

/// A video from the Photos picker, copied to tmp so it outlives the picker's sandbox grant.
struct PickedMovie: Transferable {
    let url: URL
    var name = ""             // the file's own name in Photos, e.g. IMG_1234.MOV
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { SentTransferredFile($0.url) } importing: { r in
            let dst = FileManager.default.temporaryDirectory
                .appendingPathComponent(UUID().uuidString).appendingPathExtension(r.file.pathExtension)
            try FileManager.default.copyItem(at: r.file, to: dst)
            return PickedMovie(url: dst, name: r.file.lastPathComponent)
        }
    }
}

enum VideoError: LocalizedError {
    case noVideoTrack, tooShort(Int), reader(String), noPerson(Int)
    var errorDescription: String? {
        switch self {
        case .noVideoTrack: return "the file has no video track"
        case .tooShort(let n): return "too few frames (\(n))"
        case .reader(let s): return "reading the video failed: \(s)"
        case .noPerson(let n): return "no signer's shoulders found in the first \(n) kept frames"
        }
    }
}

struct VideoRun {
    var outcome: SentenceOutcome
    var seconds: Double          // first to last frame, from the clip's own timestamps
    var paced: Bool              // frames released at their playback times (pose during playback)
    var totalMs: Double          // opening the file to the sentence
    var afterEndMs: Double       // the video's last frame to the sentence: the wait the viewer sees
    var truncated: Bool
    /// The Jetson's RTF definitions: paced -> wait after the end / length (as final_paced);
    /// not paced -> all processing / length (as on recorded clips).
    var rtf: Double { (paced ? afterEndMs : totalMs) / 1e3 / seconds }
}

enum VideoClip {
    static let maxKept = 900          // SentenceRecorder.maxFrames: ~37 s at 24 fps
    static let boxSearchFrames = 48   // ~2 s at 24 fps to find the signer before giving up
    static let maxLongSide: CGFloat = 1280

    /// One decode pass; pose runs on each kept frame as soon as it is decoded. With `paced`, kept
    /// frame i is not touched before `start + (t_i - t_0)`, i.e. the moment it appears in the video
    /// that starts playing on screen at `start` -- the phone version of the Jetson's
    /// --paced-capture (pose during the signing). Without it, frames are taken as fast as they decode.
    static func run(asset: AVAsset, track: AVAssetTrack, transform: CGAffineTransform, start: CFAbsoluteTime,
                    paced: Bool, pose: RTMWPose, translator: Translator?, beams: Int, keepFPS: Double,
                    pp: Preproc, progress: @escaping (String) -> Void) throws -> VideoRun {
        let ts = try timestamps(asset: asset, track: track)
        guard ts.count >= 2, ts.last! > ts.first! else { throw VideoError.tooShort(ts.count) }
        let seconds = ts.last! - ts.first!
        let srcFPS = Double(ts.count - 1) / seconds
        var idx = keepIdx(n: ts.count, keepFPS: keepFPS, srcFPS: srcFPS)
        let truncated = idx.count > maxKept
        if truncated { idx = Array(idx.prefix(maxKept)) }
        let want = Set(idx)
        log(String(format: "video: %d frames, %.2f s, %.2f fps -> keep %d at %.0f fps%@%@", ts.count, seconds,
                   srcFPS, idx.count, keepFPS, truncated ? " (truncated)" : "", paced ? ", pose during playback" : ""))

        var o = SentenceOutcome()
        o.source = "video"; o.keepFPS = keepFPS; o.srcFPS = srcFPS
        o.framesCaptured = ts.count; o.framesAfterThinning = idx.count
        o.thermal = SentenceRecorder.thermalName()
        UIDevice.current.isBatteryMonitoringEnabled = true
        o.batteryBefore = UIDevice.current.batteryLevel

        let (r, out) = try decoder(asset: asset, track: track)
        let ori = orientation(transform)
        let ctx = CIContext(options: [.workingColorSpace: NSNull(), .outputColorSpace: NSNull()])
        let detector = PersonBox()
        var box: [Float]?, crop: Crop?, wh = (0, 0)
        var pending: [CVPixelBuffer] = []       // upright kept frames seen before the box was found
        var kps: [[SIMD2<Float>]] = [], scs: [[Float]] = []
        var poseMs = 0.0

        func runPose(_ pb: CVPixelBuffer) throws {
            let t = CFAbsoluteTimeGetCurrent()
            let (res, ms) = try pose.infer(prepare(pixelBuffer: pb, crop: crop!, pp: pp))
            o.poseRunMs.append(ms)
            if res.isFinite { kps.append(res.keypoints); scs.append(res.scores) }   // L28 guard
            else { o.framesDroppedNonFinite += 1 }
            poseMs += (CFAbsoluteTimeGetCurrent() - t) * 1e3
        }

        var i = -1, done = false
        // One autorelease pool per frame: Core Image and the reader hand back autoreleased buffers
        // (~3.7 MB each at 720p), and on a GCD queue nothing drains them until the loop ends --
        // 300 frames of them on top of the 1.46 GB translator got the app killed by jetsam.
        while !done {
            try autoreleasepool {
                guard let sb = out.copyNextSampleBuffer() else { done = true; return }
                guard let raw = CMSampleBufferGetImageBuffer(sb) else { return }
                i += 1
                guard want.contains(i) else { return }
                if paced {
                    let wait = start + (ts[i] - ts[0]) - CFAbsoluteTimeGetCurrent()
                    if wait > 0 { Thread.sleep(forTimeInterval: wait) }
                }
                let pb = upright(raw, ori, ctx: ctx)
                if crop == nil {
                    pending.append(pb)
                    if wh.0 == 0 { wh = (CVPixelBufferGetWidth(pb), CVPixelBufferGetHeight(pb)) }
                    guard let b = detector.detect(pb) else {
                        if pending.count >= boxSearchFrames { r.cancelReading(); throw VideoError.noPerson(pending.count) }
                        return
                    }
                    box = b
                    crop = try cropXYWH(bboxNorm: b, W: wh.0, H: wh.1)
                    for f in pending { try autoreleasepool { try runPose(f) } }
                    pending = []
                } else {
                    try runPose(pb)
                }
                if o.poseRunMs.count % 48 == 0 { progress("pose \(o.poseRunMs.count)/\(idx.count)") }
            }
        }
        if r.status == .failed { throw VideoError.reader(r.error?.localizedDescription ?? "failed") }
        guard let c = crop, let b = box else { throw VideoError.noPerson(pending.count) }
        o.crop = c; o.bboxNorm = b; o.poseStageMs = poseMs
        let poseDone = CFAbsoluteTimeGetCurrent()
        log(String(format: "video: pose on %d frames (%dx%d upright) done %.0f ms after the video's end, box %@",
                   o.poseRunMs.count, wh.0, wh.1, (poseDone - start - seconds) * 1e3,
                   b.map { String(format: "%.2f", $0) }.joined(separator: ",")))

        progress("translating...")
        SentenceRecorder.translate(&o, kps: kps, scs: scs, crop: c, bboxNorm: b, sourceWH: wh,
                                   translator: translator, beams: beams)
        let end = CFAbsoluteTimeGetCurrent()
        return VideoRun(outcome: o, seconds: seconds, paced: paced, totalMs: (end - start) * 1e3,
                        afterEndMs: (end - start - seconds) * 1e3, truncated: truncated)
    }

    /// Presentation timestamps of every DISPLAYED frame, from a decode pass. The compressed samples
    /// are not enough: an edit list or non-displayed samples (bitcoin.mp4 has 302 samples for 299
    /// frames) give timestamps the decoder never outputs, so indices would not line up with pass 2.
    static func timestamps(asset: AVAsset, track: AVAssetTrack) throws -> [Double] {
        let (r, out) = try decoder(asset: asset, track: track)
        var ts: [Double] = [], done = false
        while !done {
            autoreleasepool {
                guard let sb = out.copyNextSampleBuffer() else { done = true; return }
                if CMSampleBufferGetImageBuffer(sb) != nil {
                    ts.append(CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)))
                }
            }
        }
        if r.status == .failed { throw VideoError.reader(r.error?.localizedDescription ?? "failed") }
        return ts
    }

    static func decoder(asset: AVAsset, track: AVAssetTrack) throws -> (AVAssetReader, AVAssetReaderTrackOutput) {
        let r = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings:
            [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        out.alwaysCopiesSampleData = false
        r.add(out)
        guard r.startReading() else { throw VideoError.reader(r.error?.localizedDescription ?? "startReading") }
        return (r, out)
    }

    static func orientation(_ t: CGAffineTransform) -> CGImagePropertyOrientation {
        switch (t.a, t.b, t.c, t.d) {
        case (0, 1, -1, 0): return .right     // portrait, home button down: the usual phone video
        case (0, -1, 1, 0): return .left
        case (-1, 0, 0, -1): return .down
        default: return .up
        }
    }

    /// Upright BGRA, long side at most 1280. Colour spaces are switched off so pixels are not
    /// re-matched on the way through. Always a fresh buffer: holding the reader's own pooled buffers
    /// while the box is searched for would stall the decoder.
    static func upright(_ pb: CVPixelBuffer, _ o: CGImagePropertyOrientation, ctx: CIContext) -> CVPixelBuffer {
        var img = CIImage(cvPixelBuffer: pb).oriented(o)
        let s = min(1, maxLongSide / max(img.extent.width, img.extent.height))
        img = img.transformed(by: CGAffineTransform(scaleX: s, y: s))
        img = img.transformed(by: CGAffineTransform(translationX: -img.extent.minX, y: -img.extent.minY))
        let w = Int(img.extent.width.rounded(.down)), h = Int(img.extent.height.rounded(.down))
        var dst: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_32BGRA,
                            [kCVPixelBufferIOSurfacePropertiesKey as String: [:]] as CFDictionary, &dst)
        ctx.render(img, to: dst!, bounds: CGRect(x: 0, y: 0, width: w, height: h), colorSpace: nil)
        return dst!
    }
}
