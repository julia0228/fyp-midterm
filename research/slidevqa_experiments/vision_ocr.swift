import Foundation
import Vision
import ImageIO

// Emit one OCR record per image.
for path in CommandLine.arguments.dropFirst() {
    let started = Date()
    do {
        let request = VNRecognizeTextRequest()
        request.revision = VNRecognizeTextRequestRevision3
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        request.usesLanguageCorrection = false
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: path), options: [:])
        try handler.perform([request])
        let lines: [[String: Any]] = (request.results ?? []).compactMap { observation in
            guard let candidate = observation.topCandidates(1).first else { return nil }
            return ["text": candidate.string, "confidence": candidate.confidence,
                "bbox": [observation.boundingBox.minX, observation.boundingBox.minY,
                         observation.boundingBox.width, observation.boundingBox.height]]
        }
        let object: [String: Any] = ["path": path, "status": "ok", "lines": lines,
            "text": lines.compactMap { $0["text"] as? String }.joined(separator: "\n"),
            "seconds": Date().timeIntervalSince(started), "revision": request.revision]
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8)!)
        fflush(stdout)
    } catch {
        let object: [String: Any] = ["path": path, "status": "ocr_error", "error": String(describing: error),
            "seconds": Date().timeIntervalSince(started)]
        let data = try! JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        print(String(data: data, encoding: .utf8)!)
        fflush(stdout)
    }
}
