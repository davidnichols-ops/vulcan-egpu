// activate-dext.swift — Activate the AMDRX580 DEXT via SystemExtensions framework
import Foundation
import SystemExtensions

class DextDelegate: NSObject, OSSystemExtensionRequestDelegate {
    func request(_ request: OSSystemExtensionRequest,
                 didFinishWithResult result: OSSystemExtensionRequest.Result) {
        print("Activation result: \(result.rawValue) (\(result == .completed ? "completed" : "willCompleteAfterReboot"))")
        exit(0)
    }

    func request(_ request: OSSystemExtensionRequest,
                 didFailWithError error: Error) {
        print("Activation failed: \(error.localizedDescription)")
        if let nsError = error as NSError? {
            print("  domain: \(nsError.domain)")
            print("  code: \(nsError.code)")
            print("  userInfo: \(nsError.userInfo)")
        }
        exit(1)
    }

    func requestNeedsUserApproval(_ request: OSSystemExtensionRequest) {
        print("Needs user approval — go to System Settings > Privacy & Security")
    }

    func request(_ request: OSSystemExtensionRequest,
                 didExtendWithProperties properties: [String: Any]) {
        print("Extended with properties: \(properties)")
    }

    func request(_ request: OSSystemExtensionRequest,
                 actionForReplacingExtension existing: OSSystemExtensionProperties,
                 withExtension ext: OSSystemExtensionProperties) -> OSSystemExtensionRequest.ReplacementAction {
        print("Replacing \(existing.bundleIdentifier) with \(ext.bundleIdentifier)")
        return .replace
    }
}

let bundleId = "com.amd-bridge.dext.AMDRX580"
let delegate = DextDelegate()
let req = OSSystemExtensionRequest.activationRequest(
    forExtensionWithIdentifier: bundleId,
    queue: .main
)
req.delegate = delegate

print("Activating DEXT: \(bundleId)")
OSSystemExtensionManager.shared.submitRequest(req)

RunLoop.main.run(until: Date(timeIntervalSinceNow: 30))
print("Timed out waiting for activation response")
exit(2)
