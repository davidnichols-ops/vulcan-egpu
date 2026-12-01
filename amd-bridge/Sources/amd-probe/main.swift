import Foundation
import IOKit

func log(_ msg: String) {
    print(msg)
    fflush(stdout)
}

func hex32(_ v: UInt32) -> String { String(format: "0x%08X", v) }
func hex64(_ v: UInt64) -> String { String(format: "0x%016llX", v) }

// Parse a 4-byte little-endian Data to UInt32
func dataToU32(_ data: Data) -> UInt32 {
    guard data.count >= 4 else { return 0 }
    return UInt32(data[0]) | (UInt32(data[1]) << 8) | (UInt32(data[2]) << 16) | (UInt32(data[3]) << 24)
}

log("AMD Bridge — Phase 1: BAR0 Probe")
log("Searching for AMD GPU (vendor 0x1002) on PCI bus...\n")

// Iterate all IOPCIDevices and find the AMD one
let matchingDict = IOServiceMatching("IOPCIDevice")
var iterator: io_iterator_t = 0
let kr = IOServiceGetMatchingServices(kIOMainPortDefault, matchingDict, &iterator)

if kr != kIOReturnSuccess {
    log("ERROR: IOServiceGetMatchingServices failed: 0x\(String(kr, radix: 16))")
    exit(1)
}

var amdService: io_service_t = 0
var deviceCount = 0

var service = IOIteratorNext(iterator)
while service != 0 {
    deviceCount += 1
    
    // Read vendor-id and device-id
    var vendor: UInt32 = 0
    var device_id: UInt32 = 0
    var className = "unknown"
    
    if let um = IORegistryEntryCreateCFProperty(service, "vendor-id" as CFString, kCFAllocatorDefault, 0) {
        let val = um.takeRetainedValue()
        if let data = val as? Data { vendor = dataToU32(data) }
    }
    if let um = IORegistryEntryCreateCFProperty(service, "device-id" as CFString, kCFAllocatorDefault, 0) {
        let val = um.takeRetainedValue()
        if let data = val as? Data { device_id = dataToU32(data) }
    }
    if let um = IORegistryEntryCreateCFProperty(service, "IOName" as CFString, kCFAllocatorDefault, 0) {
        let val = um.takeRetainedValue()
        if let str = val as? String { className = str }
    }
    
    // Log all PCI devices for debugging
    let isAMD = (vendor == 0x1002)
    let marker = isAMD ? " <<< AMD" : ""
    log("  [\(deviceCount)] vendor=\(hex32(vendor)) device=\(hex32(device_id)) name=\"\(className)\"\(marker)")
    
    if isAMD && amdService == 0 {
        amdService = service
        // Don't release — we keep this one
    } else {
        IOObjectRelease(service)
    }
    
    service = IOIteratorNext(iterator)
}
IOObjectRelease(iterator)

log("\nScanned \(deviceCount) PCI devices")

if amdService == 0 {
    log("\n❌ No AMD GPU found! Make sure the eGPU enclosure is connected.")
    exit(1)
}

log("\n✅ Found AMD GPU!\n")

// Now dump all properties of the AMD GPU
log("=== AMD GPU Registry Properties ===")
let propKeys = [
    "vendor-id", "device-id", "subsystem-vendor-id", "subsystem-id",
    "class-code", "revision-id", "IOName", "compatible",
    "pcidebug", "IOPCITunnelled", "IOPCIExpressLinkCapabilities",
    "IOPCIExpressLinkStatus", "IOPCIExpressDeviceCapabilities",
    "IOPCIPowerManagementCapabilities", "IOPowerManagement",
    "IODeviceMemory", "assigned-addresses",
    "Capability Offsets", "IOPCIResourced",
    "IOServiceDEXTEntitlements",
]

for key in propKeys {
    if let um = IORegistryEntryCreateCFProperty(amdService, key as CFString, kCFAllocatorDefault, 0) {
        let val = um.takeRetainedValue()
        if let data = val as? Data {
            log("  \(key) = <\(data.map { String(format: "%02x", $0) }.joined(separator: " "))>")
        } else if let str = val as? String {
            log("  \(key) = \"\(str)\"")
        } else if let num = val as? NSNumber {
            log("  \(key) = \(num)")
        } else if let arr = val as? [[String: Any]] {
            log("  \(key) = [")
            for (i, item) in arr.enumerated() {
                let addr = item["address"] as? UInt64 ?? 0
                let len = item["length"] as? UInt64 ?? 0
                let sizeStr = len >= 1024*1024 ? "\(len/1024/1024)MB" : "\(len/1024)KB"
                log("    [\(i)] addr=\(hex64(addr)) len=\(sizeStr)")
            }
            log("  ]")
        } else if let dict = val as? [String: Any] {
            log("  \(key) = \(dict)")
        } else if let arr = val as? [Any] {
            log("  \(key) = \(arr)")
        } else {
            log("  \(key) = \(val)")
        }
    }
}

// Decode BAR layout
log("\n=== BAR Layout ===")
if let um = IORegistryEntryCreateCFProperty(amdService, "IODeviceMemory" as CFString, kCFAllocatorDefault, 0) {
    let val = um.takeRetainedValue()
    if let arr = val as? [[String: Any]] {
        let barNames = ["BAR0 (MMIO registers)", "BAR2 (Doorbells)", "BAR4 (I/O ports)", "BAR4 (I/O ports)"]
        for (i, item) in arr.enumerated() {
            let addr = item["address"] as? UInt64 ?? 0
            let len = item["length"] as? UInt64 ?? 0
            let name = i < barNames.count ? barNames[i] : "BAR\(i)"
            let sizeStr = len >= 1024*1024 ? "\(len/1024/1024)MB" : "\(len/1024)KB"
            log("  \(name): addr=\(hex64(addr)) size=\(sizeStr)")
        }
    }
}

// Attempt IOServiceOpen
log("\n=== IOServiceOpen Attempt ===")
var connect: io_connect_t = 0
let openResult = IOServiceOpen(amdService, mach_task_self_, 0, &connect)

if openResult == kIOReturnSuccess {
    log("✅ Connection opened! handle=\(connect)")
    
    var mapAddress: mach_vm_address_t = 0
    var mapSize: mach_vm_size_t = 0
    
    for i in 0..<4 {
        mapAddress = 0
        mapSize = 0
        let r = IOConnectMapMemory(connect, UInt32(i), UInt32(kIOMapAnywhere), &mapAddress, &mapSize, 0)
        if r == kIOReturnSuccess {
            let sizeStr = mapSize >= 1024*1024 ? "\(mapSize/1024/1024)MB" : "\(mapSize/1024)KB"
            log("  ✅ BAR\(i): MAPPED at \(hex64(mapAddress)) size=\(sizeStr)")
        } else {
            log("  ❌ BAR\(i): map failed 0x\(String(r, radix: 16))")
        }
    }
    IOServiceClose(connect)
} else {
    let errName: String
    switch openResult {
    case kIOReturnNotPermitted: errName = "notPermitted (sandbox/entitlement)"
    case kIOReturnUnsupported:   errName = "unsupported (no user client)"
    case kIOReturnNotFound:      errName = "notFound"
    case kIOReturnBusy:          errName = "busy"
    default:                     errName = "0x\(String(openResult, radix: 16))"
    }
    log("❌ IOServiceOpen failed: \(errName)")
    log("   (Expected — bare IOPCIDevice has no user client on Apple Silicon)")
    log("   Next step: build a DriverKit DEXT to get sanctioned BAR access")
}

IOObjectRelease(amdService)
log("\nDONE")
