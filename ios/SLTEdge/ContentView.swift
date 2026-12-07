import SwiftUI
import AVFoundation
import AVKit
import PhotosUI

/// The user-facing screen: the camera (or the chosen video, playing on a loop) in the same frame,
/// the translated sentence under it, and three controls. Timings, the log and the pose/compute
/// switches live in the developer sheet; every measurement still goes to metrics.jsonl and the
/// console.
struct ContentView: View {
    @EnvironmentObject var m: AppModel
    @State private var pickedVideo: PhotosPickerItem?
    @State private var showDev = false

    var body: some View {
        VStack(spacing: 16) {
            header
            media
            translationCard
            Spacer(minLength: 0)
            controls
        }
        .padding(.horizontal, 20)
        .padding(.vertical, 12)
        .background(Color(.systemGroupedBackground).ignoresSafeArea())
        .onAppear { m.refreshSamples() }
        .sheet(isPresented: $showDev) { DeveloperSheet().environmentObject(m) }
        .onChange(of: pickedVideo) { _, item in
            guard let item else { return }
            pickedVideo = nil
            Task {
                do {
                    guard let mv = try await item.loadTransferable(type: PickedMovie.self) else {
                        log("video: the picker returned nothing"); return
                    }
                    m.translateVideo(mv.url, name: mv.name)
                } catch { log("video: could not load the picked item: \(error.localizedDescription)") }
            }
        }
    }

    private var header: some View {
        HStack {
            VStack(alignment: .leading, spacing: 2) {
                Text("SLTEdge").font(.title2.weight(.bold))
                Text("Sign language to English, on this phone").font(.subheadline).foregroundStyle(.secondary)
            }
            Spacer()
            Button { showDev = true } label: {
                Image(systemName: "slider.horizontal.3").font(.title3)
            }
            .accessibilityLabel("Developer settings")
        }
    }

    // MARK: camera or video, same frame

    private var media: some View {
        ZStack {
            if let url = m.videoURL {
                LoopingVideo(url: url).id(url)
            } else {
                CameraPreview(session: m.camera.session)
                personBox
            }
            if m.busy && m.ready {
                VStack(spacing: 8) {
                    ProgressView().tint(.white)
                    Text(m.isRecording ? "Signing…" : "Translating…").font(.footnote.weight(.semibold))
                }
                .foregroundStyle(.white)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(.ultraThinMaterial.opacity(0.9), in: Capsule())
                .environment(\.colorScheme, .dark)
                .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 14)
            }
            if m.isRecording {
                Label("REC", systemImage: "circle.fill")
                    .font(.caption.weight(.bold)).foregroundStyle(.white)
                    .padding(.horizontal, 10).padding(.vertical, 5)
                    .background(Color.red, in: Capsule())
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading).padding(12)
            }
        }
        .background(Color.black)
        .aspectRatio(3 / 4, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(alignment: .topTrailing) {
            if m.videoURL != nil {
                Button { m.clearVideo() } label: {
                    Label("Camera", systemImage: "camera.fill")
                        .font(.footnote.weight(.semibold))
                        .padding(.horizontal, 10).padding(.vertical, 6)
                        .background(.ultraThinMaterial, in: Capsule())
                }
                .disabled(m.busy).padding(12)
            }
        }
    }

    private var personBox: some View {
        GeometryReader { g in
            if let b = m.liveBox {
                // Buffer coordinates; the preview mirrors only the front camera.
                let mirrored = CameraController.position == .front
                let x0 = CGFloat(mirrored ? 1 - b[2] : b[0]), x1 = CGFloat(mirrored ? 1 - b[0] : b[2])
                RoundedRectangle(cornerRadius: 8)
                    .stroke(m.isRecording ? Color.red : Color.white.opacity(0.8), lineWidth: 2)
                    .frame(width: (x1 - x0) * g.size.width, height: CGFloat(b[3] - b[1]) * g.size.height)
                    .position(x: (x0 + x1) / 2 * g.size.width, y: CGFloat(b[1] + b[3]) / 2 * g.size.height)
            }
        }
    }

    // MARK: the sentence

    private var translationCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !m.translation.isEmpty {
                Text(m.translation)
                    .font(.title3.weight(.semibold))
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                Label("Translated by Uni-Sign · SLTEdge, on this phone", systemImage: "hand.raised.fingers.spread")
                    .font(.caption).foregroundStyle(.secondary)
                if !m.baselineText.isEmpty {
                    Divider().padding(.vertical, 2)
                    Text(m.baselineText)
                        .font(.body).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Label("Original Uni-Sign model (full mT5), for comparison", systemImage: "square.stack.3d.up")
                        .font(.caption).foregroundStyle(.tertiary)
                }
            } else {
                Text(placeholder)
                    .font(.body).foregroundStyle(m.errorText.isEmpty ? .secondary : Color.red)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 90, alignment: .leading)
        .padding(16)
        .background(Color(.secondarySystemGroupedBackground), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    private var placeholder: String {
        if !m.errorText.isEmpty { return m.errorText }
        if !m.ready { return "Loading the models…" }
        if m.busy { return "Translating…" }
        return m.videoURL == nil ? "Hold the button and sign, or choose a video." : " "
    }

    // MARK: controls

    private var controls: some View {
        HStack(alignment: .center) {
            PhotosPicker(selection: $pickedVideo, matching: .videos, preferredItemEncoding: .current) {
                sideButton("photo.on.rectangle", "Photos")
            }
            .disabled(!m.ready || m.busy)

            Spacer()

            Circle()
                .fill(m.isRecording ? Color.red : Color.accentColor)
                .frame(width: 78, height: 78)
                .overlay(Circle().stroke(Color.white, lineWidth: 4).padding(4))
                .overlay(Image(systemName: m.isRecording ? "stop.fill" : "hand.raised.fill")
                    .font(.title2).foregroundStyle(.white))
                .opacity(!m.ready || (m.busy && !m.isRecording) || m.videoURL != nil ? 0.35 : 1)
                .gesture(DragGesture(minimumDistance: 0)
                    .onChanged { _ in if !m.isRecording && m.ready && m.videoURL == nil { m.pressBegan() } }
                    .onEnded { _ in m.pressEnded() })
                .accessibilityLabel("Hold to sign")

            Spacer()

            Menu {
                ForEach(m.samples, id: \.self) { u in
                    Button(u.deletingPathExtension().lastPathComponent.replacingOccurrences(of: "_", with: " ").capitalized) {
                        m.translateVideo(u, name: u.lastPathComponent, temporary: false)
                    }
                }
                if m.samples.isEmpty { Text("No samples in Documents/videos") }
            } label: { sideButton("play.rectangle.on.rectangle", "Samples") }
            .disabled(!m.ready || m.busy)
            .simultaneousGesture(TapGesture().onEnded { m.refreshSamples() })
        }
        .padding(.horizontal, 12)
    }

    private func sideButton(_ icon: String, _ title: String) -> some View {
        VStack(spacing: 4) {
            Image(systemName: icon).font(.title2)
            Text(title).font(.caption)
        }
        .frame(width: 72, height: 60)
    }
}

/// The old on-screen status, log and switches, for measurement sessions.
struct DeveloperSheet: View {
    @EnvironmentObject var m: AppModel
    @ObservedObject var logStore = LogStore.shared
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                Section("Last run") {
                    Text(m.status).font(.footnote)
                    Text(m.translatorState).font(.footnote).foregroundStyle(.secondary)
                }
                Section("Model") {
                    Picker("Pose", selection: $m.variant) {
                        ForEach(PoseVariant.allCases) { Text($0.label).tag($0) }
                    }
                    Picker("Compute", selection: $m.compute) {
                        ForEach(Compute.allCases) { Text($0.rawValue).tag($0) }
                    }
                    Picker("Decoding", selection: $m.beams) {
                        Text("Beam 4").tag(4); Text("Greedy").tag(1)
                    }
                    Toggle("Pose during video playback", isOn: $m.pacedVideo)
                }
                .disabled(m.busy)
                Section {
                    Button("Reload translator") { m.loadTranslatorIfPresent() }.disabled(m.busy)
                    Button(m.parityProgress.isEmpty || m.parity != nil ? "Run parity test" : "Parity \(m.parityProgress)") {
                        m.runParity()
                    }.disabled(m.busy)
                }
                Section("Log") {
                    ForEach(Array(logStore.lines.suffix(30).enumerated()), id: \.offset) { _, l in
                        Text(l).font(.system(size: 10, design: .monospaced))
                    }
                }
            }
            .navigationTitle("Developer")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}

/// The chosen video, muted and looping, filling the camera's frame.
struct LoopingVideo: UIViewRepresentable {
    let url: URL
    func makeUIView(context: Context) -> PlayerView {
        let v = PlayerView()
        let item = AVPlayerItem(url: url)
        let p = AVQueuePlayer()
        p.isMuted = true
        context.coordinator.looper = AVPlayerLooper(player: p, templateItem: item)
        v.playerLayer.player = p
        v.playerLayer.videoGravity = .resizeAspect
        p.play()
        return v
    }
    func updateUIView(_ uiView: PlayerView, context: Context) {}
    static func dismantleUIView(_ uiView: PlayerView, coordinator: Coordinator) {
        uiView.playerLayer.player?.pause(); coordinator.looper = nil
    }
    func makeCoordinator() -> Coordinator { Coordinator() }
    final class Coordinator { var looper: AVPlayerLooper? }

    final class PlayerView: UIView {
        override class var layerClass: AnyClass { AVPlayerLayer.self }
        var playerLayer: AVPlayerLayer { layer as! AVPlayerLayer }
    }
}

struct CameraPreview: UIViewRepresentable {
    let session: AVCaptureSession
    func makeUIView(context: Context) -> PreviewView {
        let v = PreviewView()
        v.previewLayer.session = session
        v.previewLayer.videoGravity = .resizeAspectFill
        if let c = v.previewLayer.connection, c.isVideoRotationAngleSupported(90) { c.videoRotationAngle = 90 }
        return v
    }
    func updateUIView(_ uiView: PreviewView, context: Context) {}

    final class PreviewView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }
}
