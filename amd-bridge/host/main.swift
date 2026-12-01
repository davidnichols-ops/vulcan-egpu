import Foundation
import SystemExtensions
import IOKit

// Command-line host application for the VULCAN AMDRX580 DriverKit extension.
// The app bundle carries the DEXT in Contents/Library/SystemExtensions and is
// signed with the System Extension plus scoped DriverKit user-client entitlements.

final class SystemExtensionDelegate: NSObject, OSSystemExtensionRequestDelegate {
    private let actionName: String
    private(set) var finished = false
    private(set) var exitCode: Int32 = 2

    init(actionName: String) {
        self.actionName = actionName
    }

    func request(_ request: OSSystemExtensionRequest,
                 didFinishWithResult result: OSSystemExtensionRequest.Result) {
        let text = result == .completed ? "completed" : "will complete after reboot"
        print("\(actionName) \(text)")
        exitCode = 0
        finished = true
    }

    func request(_ request: OSSystemExtensionRequest,
                 didFailWithError error: Error) {
        let nsError = error as NSError
        print("\(actionName) failed: \(error.localizedDescription)")
        print("  domain: \(nsError.domain)")
        print("  code: \(nsError.code)")
        print("  userInfo: \(nsError.userInfo)")
        exitCode = 1
        finished = true
    }

    func requestNeedsUserApproval(_ request: OSSystemExtensionRequest) {
        print("\(actionName) needs user approval")
        print("Open System Settings → Privacy & Security and allow the system extension, then run this command again if it times out.")
    }

    func request(_ request: OSSystemExtensionRequest,
                 actionForReplacingExtension existing: OSSystemExtensionProperties,
                 withExtension ext: OSSystemExtensionProperties) -> OSSystemExtensionRequest.ReplacementAction {
        print("Replacing \(existing.bundleIdentifier) \(existing.bundleShortVersion) (\(existing.bundleVersion)) with \(ext.bundleShortVersion) (\(ext.bundleVersion))")
        return .replace
    }
}

func submitSystemExtensionRequest(deactivate: Bool) -> Int32 {
    let actionName = deactivate ? "deactivation" : "activation"
    let delegate = SystemExtensionDelegate(actionName: actionName)
    let request: OSSystemExtensionRequest

    if deactivate {
        request = OSSystemExtensionRequest.deactivationRequest(
            forExtensionWithIdentifier: BuildConfig.dextBundleID,
            queue: .main
        )
    } else {
        request = OSSystemExtensionRequest.activationRequest(
            forExtensionWithIdentifier: BuildConfig.dextBundleID,
            queue: .main
        )
    }

    request.delegate = delegate
    print("Host bundle: \(Bundle.main.bundleURL.path)")
    print("Host executable: \(Bundle.main.executableURL?.path ?? "unknown")")
    print("Submitting \(actionName) request for \(BuildConfig.dextBundleID)")
    OSSystemExtensionManager.shared.submitRequest(request)

    let deadline = Date().addingTimeInterval(120)
    while !delegate.finished && Date() < deadline {
        RunLoop.current.run(until: Date().addingTimeInterval(0.25))
    }

    if !delegate.finished {
        print("Timed out waiting for \(actionName). If approval is still pending, approve it and rerun this command.")
        return 2
    }
    return delegate.exitCode
}

func stringProperty(_ service: io_service_t, _ key: String) -> String? {
    guard let unmanaged = IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0) else {
        return nil
    }
    return unmanaged.takeRetainedValue() as? String
}

func propertyDescription(_ service: io_service_t, _ key: String) -> String? {
    guard let unmanaged = IORegistryEntryCreateCFProperty(service, key as CFString, kCFAllocatorDefault, 0) else {
        return nil
    }
    let value = unmanaged.takeRetainedValue()
    if let string = value as? String { return "\"\(string)\"" }
    if let number = value as? NSNumber { return number.stringValue }
    if let data = value as? Data {
        return "<" + data.map { String(format: "%02x", $0) }.joined(separator: " ") + ">"
    }
    return String(describing: value)
}

func findDriverService(matchingClass className: String) -> io_service_t {
    var iterator = io_iterator_t()
    let matching = IOServiceMatching(className)
    guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS else {
        return 0
    }
    defer { IOObjectRelease(iterator) }

    var service = IOIteratorNext(iterator)
    while service != 0 {
        let values = [
            stringProperty(service, "IOUserServerName"),
            stringProperty(service, "CFBundleIdentifier"),
            stringProperty(service, "IOUserClass"),
            stringProperty(service, "IOClass"),
            stringProperty(service, "IOName"),
        ]

        if values.contains(where: {
            $0 == BuildConfig.dextBundleID || $0 == "AMDRX580Driver" || $0 == "AMDRX580"
        }) {
            return service
        }

        IOObjectRelease(service)
        service = IOIteratorNext(iterator)
    }
    return 0
}

func findAMDDriverService() -> io_service_t {
    let namedService = IOServiceGetMatchingService(
        kIOMainPortDefault,
        IOServiceNameMatching(BuildConfig.dextBundleID)
    )
    if namedService != 0 { return namedService }

    let userService = findDriverService(matchingClass: "IOUserService")
    if userService != 0 { return userService }
    return findDriverService(matchingClass: "IOService")
}

func scalarCall(_ connect: io_connect_t,
                selector: UInt32,
                inputs: [UInt64],
                outputCapacity: UInt32) -> (kern_return_t, [UInt64]) {
    var mutableInputs = inputs
    var outputs = [UInt64](repeating: 0, count: Int(outputCapacity))
    var outputCount = outputCapacity
    let inputCount = UInt32(inputs.count)

    let kr = mutableInputs.withUnsafeMutableBufferPointer { inputBuffer in
        outputs.withUnsafeMutableBufferPointer { outputBuffer in
            IOConnectCallScalarMethod(
                connect,
                selector,
                inputBuffer.baseAddress,
                inputCount,
                outputBuffer.baseAddress,
                &outputCount
            )
        }
    }

    return (kr, Array(outputs.prefix(Int(outputCount))))
}

func read32(_ connect: io_connect_t, selector: UInt32, offset: UInt64) -> UInt32? {
    let (kr, output) = scalarCall(connect, selector: selector, inputs: [offset], outputCapacity: 1)
    guard kr == KERN_SUCCESS, let value = output.first else {
        print(String(format: "  read selector %u offset 0x%llx failed: kr=0x%08x", selector, offset, kr))
        return nil
    }
    return UInt32(truncatingIfNeeded: value)
}

func printRegistryStatus() -> Int32 {
    let service = findAMDDriverService()
    guard service != 0 else {
        print("No AMDRX580 IOUserService found in the I/O Registry")
        return 1
    }
    defer { IOObjectRelease(service) }

    print("AMDRX580 IOUserService found")
    for key in ["IOUserServerName", "CFBundleIdentifier", "IOUserClass", "IOClass", "IOName", "IOState", "IOServiceState"] {
        if let value = propertyDescription(service, key) {
            print("  \(key) = \(value)")
        }
    }
    return 0
}

func probeDriver() -> Int32 {
    let service = findAMDDriverService()
    guard service != 0 else {
        print("No AMDRX580 IOUserService found. Activate the DEXT first.")
        return 1
    }
    defer { IOObjectRelease(service) }

    var connect = io_connect_t()
    let openKr = IOServiceOpen(service, mach_task_self_, 0, &connect)
    guard openKr == KERN_SUCCESS else {
        print(String(format: "IOServiceOpen failed: kr=0x%08x", openKr))
        print("If the service exists, check the host app's scoped userclient-access entitlement.")
        return 1
    }
    defer { IOServiceClose(connect) }

    print("Opened AMDRX580 user client")

    if let vendorDevice = read32(connect, selector: 0, offset: 0x00) {
        print(String(format: "  PCI vendor/device     = 0x%08x", vendorDevice))
    }
    if let classRevision = read32(connect, selector: 0, offset: 0x08) {
        print(String(format: "  PCI class/revision    = 0x%08x", classRevision))
    }
    if let commandStatus = read32(connect, selector: 0, offset: 0x04) {
        print(String(format: "  PCI command/status    = 0x%08x", commandStatus))
    }

    let (barKr, barInfo) = scalarCall(connect, selector: 3, inputs: [], outputCapacity: 6)
    if barKr == KERN_SUCCESS, barInfo.count >= 6 {
        print(String(format: "  BAR0 memoryIndex=%llu size=%llu", barInfo[0], barInfo[1]))
        print(String(format: "  BAR2 memoryIndex=%llu size=%llu", barInfo[2], barInfo[3]))
        print(String(format: "  BAR5 memoryIndex=%llu size=%llu (register MMIO)", barInfo[4], barInfo[5]))
    } else {
        print(String(format: "  GetBARInfo failed: kr=0x%08x", barKr))
    }

    let registers: [(String, UInt64)] = [
        ("GRBM_STATUS", 0x8010),
        ("GRBM_STATUS2", 0x8008),
        ("SRBM_STATUS", 0x0E50),
        ("SRBM_GFX_CNTL", 0x0E44),
    ]

    for (name, offset) in registers {
        if let value = read32(connect, selector: 4, offset: offset) {
            let paddedName = name.padding(toLength: 14, withPad: " ", startingAt: 0)
            print(String(format: "  %@ [0x%04llx] = 0x%08x", paddedName as NSString, offset, value))
        }
    }

    return 0
}


func parseUInt64Argument(_ text: String) -> UInt64? {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.lowercased().hasPrefix("0x") {
        return UInt64(trimmed.dropFirst(2), radix: 16)
    }
    return UInt64(trimmed, radix: 10)
}

func openAMDUserClient() -> io_connect_t? {
    let service = findAMDDriverService()
    guard service != 0 else {
        print("No AMDRX580 IOUserService found. Activate the DEXT first.")
        return nil
    }
    defer { IOObjectRelease(service) }

    var connect = io_connect_t()
    let openKr = IOServiceOpen(service, mach_task_self_, 0, &connect)
    guard openKr == KERN_SUCCESS else {
        print(String(format: "IOServiceOpen failed: kr=0x%08x", openKr))
        print("If the service exists, check the host app's scoped userclient-access entitlement.")
        return nil
    }
    return connect
}

func readRegisterCommand() -> Int32 {
    guard CommandLine.arguments.count >= 3,
          let offset = parseUInt64Argument(CommandLine.arguments[2]) else {
        print("Usage: VulcanAMDBridge readreg OFFSET")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    guard let value = read32(connect, selector: 4, offset: offset) else { return 1 }
    print(String(format: "BAR5 [0x%04llx] = 0x%08x", offset, value))
    return 0
}

func readBAR0Command() -> Int32 {
    guard CommandLine.arguments.count >= 3,
          let offset = parseUInt64Argument(CommandLine.arguments[2]) else {
        print("Usage: VulcanAMDBridge readbar0 OFFSET")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }
    guard let value = read32(connect, selector: 1, offset: offset) else { return 1 }
    print(String(format: "BAR0 [0x%08llx] = 0x%08x", offset, value))
    return 0
}

func writeBAR0Command() -> Int32 {
    guard CommandLine.arguments.count >= 4,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let value = parseUInt64Argument(CommandLine.arguments[3]) else {
        print("Usage: VulcanAMDBridge writebar0 OFFSET VALUE")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }
    let (kr, output) = scalarCall(connect, selector: 11, inputs: [offset, value], outputCapacity: 2)
    guard kr == KERN_SUCCESS, output.count >= 2 else {
        print(String(format: "writebar0 failed: kr=0x%08x", kr))
        return 1
    }
    let before = UInt32(truncatingIfNeeded: output[0])
    let readback = UInt32(truncatingIfNeeded: output[1])
    print(String(format: "BAR0 [0x%08llx] old=0x%08x wrote=0x%08x readback=0x%08x", offset, before, UInt32(truncatingIfNeeded: value), readback))
    return 0
}

func writeRegisterCommand() -> Int32 {
    guard CommandLine.arguments.count >= 4,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let value = parseUInt64Argument(CommandLine.arguments[3]) else {
        print("Usage: VulcanAMDBridge writereg OFFSET VALUE")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 5, inputs: [offset, value], outputCapacity: 2)
    guard kr == KERN_SUCCESS, output.count >= 2 else {
        print(String(format: "writereg failed: kr=0x%08x", kr))
        return 1
    }

    let before = UInt32(truncatingIfNeeded: output[0])
    let readback = UInt32(truncatingIfNeeded: output[1])
    let value32 = UInt32(truncatingIfNeeded: value)
    print(String(format: "BAR5 [0x%04llx] old=0x%08x wrote=0x%08x readback=0x%08x", offset, before, value32, readback))
    if readback != value32 {
        print("  note: readback differs; this can be normal for write-only, write-clear, or status-dependent bits")
    }
    print(String(format: "  restore command: writereg 0x%llx 0x%08x", offset, before))
    return 0
}

func modifyRegisterCommand() -> Int32 {
    guard CommandLine.arguments.count >= 5,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let mask = parseUInt64Argument(CommandLine.arguments[3]),
          let bits = parseUInt64Argument(CommandLine.arguments[4]) else {
        print("Usage: VulcanAMDBridge rmwreg OFFSET MASK BITS")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 6, inputs: [offset, mask, bits], outputCapacity: 3)
    guard kr == KERN_SUCCESS, output.count >= 3 else {
        print(String(format: "rmwreg failed: kr=0x%08x", kr))
        return 1
    }

    let before = UInt32(truncatingIfNeeded: output[0])
    let readback = UInt32(truncatingIfNeeded: output[1])
    let written = UInt32(truncatingIfNeeded: output[2])
    print(String(format: "BAR5 [0x%04llx] old=0x%08x mask=0x%08x bits=0x%08x wrote=0x%08x readback=0x%08x",
                 offset,
                 before,
                 UInt32(truncatingIfNeeded: mask),
                 UInt32(truncatingIfNeeded: bits),
                 written,
                 readback))
    print(String(format: "  restore command: writereg 0x%llx 0x%08x", offset, before))
    return 0
}

func writeConfig16Command() -> Int32 {
    guard CommandLine.arguments.count >= 4,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let value = parseUInt64Argument(CommandLine.arguments[3]) else {
        print("Usage: VulcanAMDBridge writeconfig16 OFFSET VALUE")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 7, inputs: [offset, value], outputCapacity: 2)
    guard kr == KERN_SUCCESS, output.count >= 2 else {
        print(String(format: "writeconfig16 failed: kr=0x%08x", kr))
        return 1
    }

    let before = UInt16(truncatingIfNeeded: output[0])
    let readback = UInt16(truncatingIfNeeded: output[1])
    let value16 = UInt16(truncatingIfNeeded: value)
    print(String(format: "config16 [0x%03llx] old=0x%04x wrote=0x%04x readback=0x%04x", offset, before, value16, readback))
    if readback != value16 {
        print("  note: readback differs; platform or hardware may mask some PCI command bits")
    }
    print(String(format: "  restore command: writeconfig16 0x%llx 0x%04x", offset, before))
    return 0
}


func readConfig32Command() -> Int32 {
    guard CommandLine.arguments.count >= 3,
          let offset = parseUInt64Argument(CommandLine.arguments[2]) else {
        print("Usage: VulcanAMDBridge readconfig32 OFFSET")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    guard let value = read32(connect, selector: 0, offset: offset) else { return 1 }
    print(String(format: "config32 [0x%03llx] = 0x%08x", offset, value))
    return 0
}

func config32(_ connect: io_connect_t, _ offset: UInt64) -> UInt32? {
    read32(connect, selector: 0, offset: offset & ~3)
}

func config16(_ connect: io_connect_t, _ offset: UInt64) -> UInt16? {
    guard let value = config32(connect, offset) else { return nil }
    let shift = (offset & 2) * 8
    return UInt16(truncatingIfNeeded: value >> shift)
}

func config8(_ connect: io_connect_t, _ offset: UInt64) -> UInt8? {
    guard let value = config32(connect, offset) else { return nil }
    let shift = (offset & 3) * 8
    return UInt8(truncatingIfNeeded: value >> shift)
}

func configCapsCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    guard let commandStatus = config32(connect, 0x04),
          let capPointer = config8(connect, 0x34) else {
        print("failed to read PCI command/status or capability pointer")
        return 1
    }

    let command = commandStatus & 0xffff
    let status = commandStatus >> 16
    print(String(format: "command=0x%04x memory=%u io=%u busmaster=%u", command, (command >> 1) & 1, command & 1, (command >> 2) & 1))
    print(String(format: "status=0x%04x capabilities=%u", status, (status >> 4) & 1))

    guard (status & 0x10) != 0 else {
        print("device reports no PCI capability list")
        return 0
    }

    var pointer = UInt64(capPointer)
    var seen = Set<UInt64>()
    var count = 0
    while pointer >= 0x40 && pointer <= 0xfc && !seen.contains(pointer) && count < 48 {
        seen.insert(pointer)
        count += 1
        guard let capID = config8(connect, pointer),
              let next = config8(connect, pointer + 1) else {
            print(String(format: "capability read failed at 0x%02llx", pointer))
            return 1
        }

        let name: String
        switch capID {
        case 0x01: name = "power-management"
        case 0x05: name = "msi"
        case 0x10: name = "pci-express"
        case 0x11: name = "msi-x"
        default: name = "unknown"
        }
        print(String(format: "cap [0x%02llx] id=0x%02x %@ next=0x%02x", pointer, capID, name as NSString, next))

        if capID == 0x01 {
            if let pmc = config16(connect, pointer + 2), let pmcsr = config16(connect, pointer + 4) {
                print(String(format: "  pmc=0x%04x pmcsr=0x%04x power-state=D%u", pmc, pmcsr, pmcsr & 0x3))
            }
        } else if capID == 0x10 {
            if let pcieCaps = config16(connect, pointer + 2) {
                print(String(format: "  pcie-caps=0x%04x device-type=0x%x", pcieCaps, (pcieCaps >> 4) & 0xf))
            }
            if let linkCap = config32(connect, pointer + 0x0c) {
                print(String(format: "  link-cap=0x%08x max-speed-encoding=%u max-width=x%u", linkCap, linkCap & 0xf, (linkCap >> 4) & 0x3f))
            }
            if let linkWord = config32(connect, pointer + 0x10) {
                let linkControl = linkWord & 0xffff
                let linkStatus = linkWord >> 16
                let speed = linkStatus & 0xf
                let width = (linkStatus >> 4) & 0x3f
                let speedText = speed == 1 ? "2.5GT/s" : speed == 2 ? "5GT/s" : speed == 3 ? "8GT/s" : "unknown"
                print(String(format: "  link-control=0x%04x link-status=0x%04x speed=%@ width=x%u", linkControl, linkStatus, speedText as NSString, width))
            }
        } else if capID == 0x05 {
            if let msgControl = config16(connect, pointer + 2) {
                print(String(format: "  msi-control=0x%04x enabled=%u x64=%u", msgControl, msgControl & 1, (msgControl >> 7) & 1))
            }
        } else if capID == 0x11 {
            if let msgControl = config16(connect, pointer + 2) {
                print(String(format: "  msix-control=0x%04x enabled=%u table-size=%u", msgControl, (msgControl >> 15) & 1, (msgControl & 0x07ff) + 1))
            }
        }

        if next == 0 { break }
        pointer = UInt64(next)
    }

    return 0
}

struct SnapshotEntry: Codable {
    let name: String
    let kind: String
    let offset: UInt64
    let value: UInt32
}

struct ControlSnapshot: Codable {
    let formatVersion: Int
    let created: String
    let note: String
    let entries: [SnapshotEntry]
}

func snapshotCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let definitions: [(String, String, UInt64)] = [
        ("PCI_VENDOR_DEVICE", "config32", 0x00),
        ("PCI_COMMAND_STATUS", "config32", 0x04),
        ("PCI_CLASS_REVISION", "config32", 0x08),
        ("PCI_BAR0_LOW", "config32", 0x10),
        ("PCI_BAR0_HIGH", "config32", 0x14),
        ("PCI_BAR2_LOW", "config32", 0x18),
        ("PCI_BAR2_HIGH", "config32", 0x1c),
        ("PCI_BAR5_LOW", "config32", 0x24),
        ("PCI_SUBSYSTEM", "config32", 0x2c),
        ("PCI_INTERRUPT_LINE", "config32", 0x3c),
        ("PCI_CAP_POINTER_DWORD", "config32", 0x34),
        ("PCI_PMCSR_DWORD", "config32", 0x54),
        ("PCI_PCIE_LINKCAP", "config32", 0x64),
        ("PCI_PCIE_LINKCONTROL_STATUS", "config32", 0x68),
        ("PCI_MSI_DWORD", "config32", 0xa0),
        ("GRBM_STATUS", "bar5", 0x8010),
        ("GRBM_STATUS2", "bar5", 0x8008),
        ("GRBM_SOFT_RESET", "bar5", 0x8020),
        ("GRBM_GFX_INDEX", "bar5", 0x30800),
        ("SRBM_GFX_CNTL", "bar5", 0x0e44),
        ("SRBM_STATUS", "bar5", 0x0e50),
        ("SRBM_SOFT_RESET", "bar5", 0x0e60),
        ("MC_VM_FB_LOCATION", "bar5", 0x2024),
        ("MC_SEQ_MISC0", "bar5", 0x2630),
        ("VM_L2_CNTL", "bar5", 0x1400),
        ("CP_HQD_ACTIVE", "bar5", 0xc91c),
        ("CP_HQD_PQ_BASE", "bar5", 0xc934),
        ("CP_HQD_PQ_WPTR", "bar5", 0xc954),
        ("CP_HQD_PQ_DOORBELL_CONTROL", "bar5", 0xc950),
    ]

    var entries: [SnapshotEntry] = []
    var failures = 0
    for (name, kind, offset) in definitions {
        let selector: UInt32 = kind == "config32" ? 0 : 4
        if let value = read32(connect, selector: selector, offset: offset) {
            entries.append(SnapshotEntry(name: name, kind: kind, offset: offset, value: value))
            print(String(format: "%@ %@ [0x%04llx] = 0x%08x", kind as NSString, name as NSString, offset, value))
        } else {
            failures += 1
        }
    }

    if CommandLine.arguments.count >= 3 {
        let snapshot = ControlSnapshot(
            formatVersion: 1,
            created: ISO8601DateFormatter().string(from: Date()),
            note: "Observability snapshot. Writes are restored explicitly with writereg/writeconfig16 commands; there is no blind bulk restore because many status/reset registers are not idempotent.",
            entries: entries
        )
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(snapshot)
            let outputPath = CommandLine.arguments[2]
            try data.write(to: URL(fileURLWithPath: outputPath))
            print("snapshot written: \(outputPath)")
        } catch {
            print("failed to write snapshot: \(error.localizedDescription)")
            return 1
        }
    }

    return failures == 0 ? 0 : 1
}

func writeConfig32Command() -> Int32 {
    guard CommandLine.arguments.count >= 4,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let value = parseUInt64Argument(CommandLine.arguments[3]) else {
        print("Usage: VulcanAMDBridge writeconfig32 OFFSET VALUE")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 9, inputs: [offset, value], outputCapacity: 2)
    guard kr == KERN_SUCCESS, output.count >= 2 else {
        print(String(format: "writeconfig32 failed: kr=0x%08x", kr))
        return 1
    }
    print(String(format: "config32 [0x%03llx] old=0x%08x wrote=0x%08x readback=0x%08x", offset, UInt32(truncatingIfNeeded: output[0]), UInt32(truncatingIfNeeded: value), UInt32(truncatingIfNeeded: output[1])))
    print(String(format: "  restore command: writeconfig32 0x%llx 0x%08x", offset, UInt32(truncatingIfNeeded: output[0])))
    return 0
}

func resetProofCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 10, inputs: [], outputCapacity: 12)
    print(String(format: "resetproof kr=0x%08x outputCount=%d", kr, output.count))
    guard output.count >= 12 else {
        print("resetproof failed: incomplete output")
        return 1
    }
    print(String(format: "  command/status before=0x%08x after=0x%08x", UInt32(truncatingIfNeeded: output[0]), UInt32(truncatingIfNeeded: output[1])))
    print(String(format: "  CONFIG_MEMSIZE=0x%08x GRBM_STATUS=0x%08x GRBM_STATUS2=0x%08x SRBM_STATUS=0x%08x", UInt32(truncatingIfNeeded: output[2]), UInt32(truncatingIfNeeded: output[3]), UInt32(truncatingIfNeeded: output[4]), UInt32(truncatingIfNeeded: output[5])))
    print(String(format: "  polls=%llu settled=%llu resetReadback=0x%08x commandBefore=0x%04x commandAfterClear=0x%04x", output[6], output[7], UInt32(truncatingIfNeeded: output[8]), UInt16(truncatingIfNeeded: output[9]), UInt16(truncatingIfNeeded: output[10])))
    guard kr == KERN_SUCCESS, output[7] == 1, UInt32(truncatingIfNeeded: output[2]) != 0xffffffff, (output[1] & 0x4) != 0 else {
        print("RESET_PROOF_FAIL")
        return 1
    }
    print("RESET_PROOF_PASS")
    return 0
}


func dmaTestCommand() -> Int32 {
    var size: UInt64 = 4096
    if CommandLine.arguments.count >= 3 {
        guard let parsed = parseUInt64Argument(CommandLine.arguments[2]) else {
            print("Usage: VulcanAMDBridge dmatest [SIZE]")
            return 64
        }
        size = parsed
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 8, inputs: [size, 4096], outputCapacity: 16)
    guard kr == KERN_SUCCESS, output.count >= 16 else {
        print(String(format: "dmatest failed: kr=0x%08x outputCount=%d", kr, output.count))
        return 1
    }

    let magics = output[0]
    print(String(format: "dmatest size=%llu cpu=0x%llx cpuLen=%llu flags=0x%llx segments=%llu maxAddressBits=%llu alignment=%llu",
                 output[1], output[2], output[3], output[4], output[5], output[6], output[7]))
    print(String(format: "  cpu write/read magic first=0x%08x last=0x%08x", UInt32(truncatingIfNeeded: magics >> 32), UInt32(truncatingIfNeeded: magics)))
    var total: UInt64 = 0
    var nonzero = 0
    for i in 0..<4 {
        let address = output[8 + i * 2]
        let length = output[9 + i * 2]
        if length != 0 {
            nonzero += 1
            total += length
            print(String(format: "  segment%d dma=0x%llx length=%llu end=0x%llx", i, address, length, address + length))
        }
    }
    print(String(format: "  segment total=%llu nonzero=%d", total, nonzero))
    guard nonzero > 0, total >= size else {
        print("dmatest failed: segments do not cover requested allocation")
        return 1
    }
    print("DMA_TEST_PASS")
    return 0
}


func streamRegistersCommand(raw: Bool = false) -> Int32 {
    guard CommandLine.arguments.count >= 3 else {
        print("Usage: VulcanAMDBridge streamregs PLAN.bin")
        return 64
    }
    let path = CommandLine.arguments[2]
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
        print("streamregs failed: cannot read \(path)")
        return 1
    }
    func u32le(_ offset: Int) -> UInt32? {
        guard offset + 4 <= data.count else { return nil }
        return UInt32(data[offset]) |
            (UInt32(data[offset + 1]) << 8) |
            (UInt32(data[offset + 2]) << 16) |
            (UInt32(data[offset + 3]) << 24)
    }
    guard data.count >= 8,
          data[0] == 0x56, data[1] == 0x53, data[2] == 0x57, data[3] == 0x31,
          let count32 = u32le(4) else {
        print("streamregs failed: bad VSW1 header")
        return 1
    }
    let count = Int(count32)
    guard data.count == 8 + count * 8 else {
        print(String(format: "streamregs failed: size mismatch bytes=%d expected=%d count=%d", data.count, 8 + count * 8, count))
        return 1
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let start = Date()
    var failed = false
    for i in 0..<count {
        guard let offset32 = u32le(8 + i * 8), let value = u32le(12 + i * 8) else {
            print("streamregs failed: truncated record \(i)")
            return 1
        }
        let offset = UInt64(offset32)
        let (kr, output) = scalarCall(connect, selector: raw ? 12 : 5, inputs: [offset, UInt64(value)], outputCapacity: raw ? 0 : 2)
        if kr != KERN_SUCCESS || (!raw && output.count < 2) {
            print(String(format: "streamregs failed at %d/%d offset=0x%08x value=0x%08x kr=0x%08x outputCount=%d", i + 1, count, offset32, value, kr, output.count))
            failed = true
            break
        }
        if (i + 1) % 1024 == 0 || i + 1 == count {
            print(String(format: "streamregs progress %d/%d", i + 1, count))
        }
    }
    let elapsed = Date().timeIntervalSince(start)
    print(String(format: "streamregs count=%d seconds=%.3f writesPerSecond=%.1f result=%@", count, elapsed, Double(count) / max(elapsed, 0.000001), failed ? "FAIL" : "PASS"))
    return failed ? 1 : 0
}

func streamBAR0Command() -> Int32 {
    if CommandLine.arguments.count < 3 {
        print("Usage: VulcanAMDBridge streambar0 PLAN.bin")
        return 64
    }
    let path = CommandLine.arguments[2]
    guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
        print("streambar0 failed: cannot read \(path)")
        return 1
    }
    func u32le(_ offset: Int) -> UInt32? {
        guard offset + 4 <= data.count else { return nil }
        return UInt32(data[offset]) | (UInt32(data[offset+1]) << 8) | (UInt32(data[offset+2]) << 16) | (UInt32(data[offset+3]) << 24)
    }
    guard data.count >= 8, data[0] == 0x56, data[1] == 0x53, data[2] == 0x57, data[3] == 0x31, let count32 = u32le(4) else {
        print("streambar0 failed: bad VSW1 header")
        return 1
    }
    let count = Int(count32)
    guard data.count == 8 + count * 8 else {
        print(String(format: "streambar0 failed: size mismatch bytes=%d expected=%d count=%d", data.count, 8 + count * 8, count))
        return 1
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }
    let start = Date()
    for i in 0..<count {
        guard let offset32 = u32le(8+i*8), let value = u32le(12+i*8) else { print("streambar0 failed: truncated record \(i)"); return 1 }
        let (kr, output) = scalarCall(connect, selector: 11, inputs: [UInt64(offset32), UInt64(value)], outputCapacity: 2)
        if kr != KERN_SUCCESS || output.count < 2 {
            print(String(format: "streambar0 failed at %d/%d offset=0x%08x value=0x%08x kr=0x%08x outputCount=%d", i+1,count,offset32,value,kr,output.count))
            return 1
        }
        if (i+1) % 8192 == 0 || i+1 == count { print(String(format: "streambar0 progress %d/%d", i+1,count)) }
    }
    let elapsed = Date().timeIntervalSince(start)
    print(String(format: "streambar0 count=%d seconds=%.3f writesPerSecond=%.1f result=PASS", count, elapsed, Double(count)/max(elapsed,0.000001)))
    return 0
}

func printPersistentDMAInfo(_ label: String, output: [UInt64]) {
    let size = output[0]
    let cpu = output[1]
    let flags = output[2]
    let segCount = Int(output[3])
    print(String(format: "%@ size=%llu cpu=0x%llx flags=0x%llx segments=%d", label as NSString, size, cpu, flags, segCount))
    for i in 0..<min(segCount, 4) {
        let addr = output[4 + i * 2]
        let len = output[5 + i * 2]
        print(String(format: "  segment%d dma=0x%llx length=%llu end=0x%llx", i, addr, len, addr + len))
    }
}

func dmaAllocCommand() -> Int32 {
    let size: UInt64
    if CommandLine.arguments.count >= 3 {
        guard let parsed = parseUInt64Argument(CommandLine.arguments[2]) else {
            print("Usage: VulcanAMDBridge dmaalloc [SIZE]")
            return 64
        }
        size = parsed
    } else {
        size = 65536
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 13, inputs: [size], outputCapacity: 12)
    guard kr == KERN_SUCCESS, output.count >= 12 else {
        print(String(format: "dmaalloc failed: kr=0x%08x", kr))
        return 1
    }
    printPersistentDMAInfo("dmaalloc", output: output)
    return 0
}

func dmaInfoCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 14, inputs: [], outputCapacity: 12)
    guard kr == KERN_SUCCESS, output.count >= 12 else {
        print(String(format: "dmainfo failed: kr=0x%08x", kr))
        return 1
    }
    printPersistentDMAInfo("dmainfo", output: output)
    return 0
}

func dmaReadCommand() -> Int32 {
    guard CommandLine.arguments.count >= 3,
          let offset = parseUInt64Argument(CommandLine.arguments[2]) else {
        print("Usage: VulcanAMDBridge dmaread OFFSET")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 15, inputs: [offset], outputCapacity: 1)
    guard kr == KERN_SUCCESS, output.count >= 1 else {
        print(String(format: "dmaread failed: kr=0x%08x", kr))
        return 1
    }
    print(String(format: "DMA [0x%06llx] = 0x%08x", offset, UInt32(truncatingIfNeeded: output[0])))
    return 0
}

func dmaWriteCommand() -> Int32 {
    guard CommandLine.arguments.count >= 4,
          let offset = parseUInt64Argument(CommandLine.arguments[2]),
          let value = parseUInt64Argument(CommandLine.arguments[3]) else {
        print("Usage: VulcanAMDBridge dmawrite OFFSET VALUE")
        return 64
    }
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, output) = scalarCall(connect, selector: 16, inputs: [offset, value], outputCapacity: 1)
    guard kr == KERN_SUCCESS, output.count >= 1 else {
        print(String(format: "dmawrite failed: kr=0x%08x", kr))
        return 1
    }
    print(String(format: "DMA [0x%06llx] wrote=0x%08x readback=0x%08x", offset, UInt32(truncatingIfNeeded: value), UInt32(truncatingIfNeeded: output[0])))
    return 0
}

func dmaFreeCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    let (kr, _) = scalarCall(connect, selector: 17, inputs: [], outputCapacity: 0)
    guard kr == KERN_SUCCESS else {
        print(String(format: "dmafree failed: kr=0x%08x", kr))
        return 1
    }
    print("dmafree ok")
    return 0
}

func dmaMmapTestCommand() -> Int32 {
    guard let connect = openAMDUserClient() else { return 1 }
    defer { IOServiceClose(connect) }

    var addr: mach_vm_address_t = 0
    var len: mach_vm_size_t = 0
    let kr = IOConnectMapMemory64(connect, 0, mach_task_self_, &addr, &len, IOOptionBits(kIOMapAnywhere))
    guard kr == KERN_SUCCESS, addr != 0, len >= 4096 else {
        print(String(format: "dmammaptest map failed: kr=0x%08x addr=0x%llx len=%llu", kr, addr, len))
        return 1
    }
    defer { IOConnectUnmapMemory64(connect, 0, mach_task_self_, addr) }
    let ptr = UnsafeMutablePointer<UInt32>(bitPattern: UInt(addr))!
    let magic: UInt32 = 0x5A45524F // "ZERO"
    ptr[0] = magic
    let rb = ptr[0]
    // Also verify DEXT sees the exact same value via kDmaRead32
    let (rkr, rout) = scalarCall(connect, selector: 15, inputs: [0], outputCapacity: 1)
    let dextVal = (rkr == KERN_SUCCESS && !rout.isEmpty) ? UInt32(truncatingIfNeeded: rout[0]) : 0
    print(String(format: "dmammaptest addr=0x%llx len=%llu cpuRead=0x%08x dextRead=0x%08x pass=%@", addr, len, rb, dextVal, (rb == magic && dextVal == magic) ? "true" : "false"))
    return (rb == magic && dextVal == magic) ? 0 : 1
}

func printUsage() {
    print("""
    VulcanAMDBridge — AMDRX580 DriverKit host

    Usage:
      VulcanAMDBridge activate                         Activate the embedded DEXT
      VulcanAMDBridge deactivate                       Deactivate the DEXT
      VulcanAMDBridge status                           Check for the driver service in I/O Registry
      VulcanAMDBridge probe                            Read PCI/BAR/Polaris baseline registers
      VulcanAMDBridge readbar0 OFFSET                  Read one BAR0 VRAM-aperture dword
      VulcanAMDBridge writebar0 OFFSET VALUE           Write one BAR0 VRAM-aperture dword
      VulcanAMDBridge readreg OFFSET                   Read one BAR5 register
      VulcanAMDBridge writereg OFFSET VALUE            Write one BAR5 register and print old/readback
      VulcanAMDBridge rmwreg OFFSET MASK BITS          Read-modify-write one BAR5 register
      VulcanAMDBridge writeconfig16 OFFSET VALUE       Write one 16-bit PCI config register
      VulcanAMDBridge writeconfig32 OFFSET VALUE       Write one aligned 32-bit PCI config dword
      VulcanAMDBridge resetproof                       Execute controlled vendor PCI-config reset proof
      VulcanAMDBridge readconfig32 OFFSET              Read one aligned PCI config dword
      VulcanAMDBridge configcaps                       Walk/decode PCI power and PCIe capabilities
      VulcanAMDBridge snapshot [PATH]                  Capture control-register evidence, optionally as JSON
      VulcanAMDBridge dmatest [SIZE]                   Allocate/map coherent DMA memory, print segments, teardown
      VulcanAMDBridge dmaalloc [SIZE]                  Allocate persistent DART-mapped coherent DMA buffer
      VulcanAMDBridge dmainfo                          Show persistent DMA buffer IOVA segments
      VulcanAMDBridge dmaread OFFSET                   Read 32-bit word from persistent DMA buffer
      VulcanAMDBridge dmawrite OFFSET VALUE            Write 32-bit word to persistent DMA buffer
      VulcanAMDBridge dmafree                          Release persistent DMA buffer
      VulcanAMDBridge dmammaptest                      Verify zero-copy IOConnectMapMemory64 into userspace
      VulcanAMDBridge streamregs PLAN.bin              Stream VSW1 BAR5 writes with per-write readback fences
      VulcanAMDBridge streamregsraw PLAN.bin           Stream VSW1 BAR5 writes without readback fences
      VulcanAMDBridge streambar0 PLAN.bin              Stream VSW1 binary BAR0 write plan over one user-client connection

    Numeric arguments accept decimal or 0x-prefixed hexadecimal. Write commands
    print an operation-level restore command. There is deliberately no blind bulk
    restore: reset/status registers are not all idempotent.
    """)
}

let command = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "help"
let exitCode: Int32

switch command {
case "activate":
    exitCode = submitSystemExtensionRequest(deactivate: false)
case "deactivate":
    exitCode = submitSystemExtensionRequest(deactivate: true)
case "status":
    exitCode = printRegistryStatus()
case "probe":
    exitCode = probeDriver()
case "readbar0":
    exitCode = readBAR0Command()
case "writebar0":
    exitCode = writeBAR0Command()
case "readreg":
    exitCode = readRegisterCommand()
case "writereg":
    exitCode = writeRegisterCommand()
case "rmwreg":
    exitCode = modifyRegisterCommand()
case "writeconfig16":
    exitCode = writeConfig16Command()
case "writeconfig32":
    exitCode = writeConfig32Command()
case "resetproof":
    exitCode = resetProofCommand()
case "readconfig32":
    exitCode = readConfig32Command()
case "configcaps":
    exitCode = configCapsCommand()
case "snapshot":
    exitCode = snapshotCommand()
case "dmatest":
    exitCode = dmaTestCommand()
case "dmaalloc":
    exitCode = dmaAllocCommand()
case "dmainfo":
    exitCode = dmaInfoCommand()
case "dmaread":
    exitCode = dmaReadCommand()
case "dmawrite":
    exitCode = dmaWriteCommand()
case "dmafree":
    exitCode = dmaFreeCommand()
case "dmammaptest":
    exitCode = dmaMmapTestCommand()
case "streamregs":
    exitCode = streamRegistersCommand()
case "streamregsraw":
    exitCode = streamRegistersCommand(raw: true)
case "streambar0":
    exitCode = streamBAR0Command()
case "help", "--help", "-h":
    printUsage()
    exitCode = 0
default:
    print("Unknown command: \(command)\n")
    printUsage()
    exitCode = 64
}

fflush(stdout)
exit(exitCode)
