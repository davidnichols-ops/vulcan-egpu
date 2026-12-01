//
// amd-mmio.swift — User-space tool that connects to the AMDRX580 kext
//                  and reads/writes GPU MMIO registers via BAR0.
//
// Usage:
//   amd-mmio                    — dump key registers
//   amd-mmio read <offset>      — read a single register (hex offset)
//   amd-mmio write <offset> <val> — write a register
//   amd-mmio scan               — scan first 256 registers
//   amd-mmio config             — dump PCI config space
//

import Foundation
import IOKit

// Method selectors (must match kext v2)
private let kReadMMIO: UInt32    = 0
private let kWriteMMIO: UInt32   = 1
private let kReadConfig: UInt32  = 2
private let kWriteConfig: UInt32 = 3
private let kGetBar0Info: UInt32 = 4
private let kReadBAR2: UInt32    = 5
private let kWriteBAR2: UInt32   = 6
private let kGetBarInfo: UInt32  = 7
private let kReadROM: UInt32     = 8
private let kGetInitRegs: UInt32 = 9
private let kAtomInit: UInt32    = 10

// AMD Polaris 20 register offsets (BAR0 byte offsets)
struct Reg {
    let name: String
    let offset: UInt32
    let desc: String
}

let knownRegs: [Reg] = [
    Reg(name: "mmMM_INDEX",          offset: 0x0000, desc: "Indirect MMIO index"),
    Reg(name: "mmMM_DATA",           offset: 0x0004, desc: "Indirect MMIO data"),
    Reg(name: "mmSMC_MESSAGE_0",     offset: 0x0250, desc: "SMU message"),
    Reg(name: "mmSMC_RESP_0",        offset: 0x0254, desc: "SMU response"),
    Reg(name: "mmSRBM_GFX_CNTL",     offset: 0x0E44, desc: "SRBM queue selector"),
    Reg(name: "mmSRBM_STATUS",       offset: 0x0E50, desc: "SRBM status"),
    Reg(name: "mmSRBM_SOFT_RESET",   offset: 0x0E60, desc: "SRBM soft reset"),
    Reg(name: "mmGRBM_STATUS2",      offset: 0x8008, desc: "GRBM status 2"),
    Reg(name: "mmGRBM_STATUS",       offset: 0x8010, desc: "GRBM status (GPU busy bits)"),
    Reg(name: "mmGRBM_SOFT_RESET",   offset: 0x8020, desc: "GRBM soft reset"),
    Reg(name: "mmMC_SEQ_MISC0",      offset: 0x2630, desc: "Memory controller info"),
    Reg(name: "mmMC_SEQ_MISC1",      offset: 0x2634, desc: "Memory controller info 1"),
    Reg(name: "mmMC_VM_FB_LOCATION", offset: 0x2024, desc: "Framebuffer location"),
    Reg(name: "mmVM_L2_CNTL",        offset: 0x1400, desc: "VM L2 cache control"),
    Reg(name: "mmCP_HQD_ACTIVE",     offset: 0xC91C, desc: "Compute queue active"),
    Reg(name: "mmCP_HQD_PQ_BASE",    offset: 0xC934, desc: "Compute queue ring base"),
    Reg(name: "mmCP_MEC_DOORBELL_RANGE_LOWER", offset: 0xC170, desc: "MEC doorbell range low"),
    Reg(name: "mmCP_MEC_DOORBELL_RANGE_UPPER", offset: 0xC174, desc: "MEC doorbell range high"),
]

func findKextService() -> io_service_t {
    let matching = IOServiceMatching("AMDRX580Kext")
    return IOServiceGetMatchingService(kIOMainPortDefault, matching)
}

func readMMIO(_ connect: io_connect_t, offset: UInt32) -> UInt32? {
    var input: UInt64 = UInt64(offset)
    var output: UInt64 = 0
    var outputCount: UInt32 = 1
    let kr = IOConnectCallScalarMethod(connect, kReadMMIO,
                                       &input, 1, &output, &outputCount)
    if kr != KERN_SUCCESS {
        print("  [!] readMMIO failed at 0x\(String(offset, radix: 16)): kr=0x\(String(kr, radix: 16))")
        return nil
    }
    return UInt32(output)
}

func writeMMIO(_ connect: io_connect_t, offset: UInt32, value: UInt32) -> Bool {
    var input: [UInt64] = [UInt64(offset), UInt64(value)]
    let kr = IOConnectCallScalarMethod(connect, kWriteMMIO,
                                       &input, 2, nil, nil)
    return kr == KERN_SUCCESS
}

func readConfig(_ connect: io_connect_t, offset: UInt32) -> UInt32? {
    var input: UInt64 = UInt64(offset)
    var output: UInt64 = 0
    var outputCount: UInt32 = 1
    let kr = IOConnectCallScalarMethod(connect, kReadConfig,
                                       &input, 1, &output, &outputCount)
    if kr != KERN_SUCCESS { return nil }
    return UInt32(output)
}

func getBar0Info(_ connect: io_connect_t) -> (UInt64, UInt64)? {
    var outputs: [UInt64] = [0, 0]
    var outputCount: UInt32 = 2
    let kr = IOConnectCallScalarMethod(connect, kGetBar0Info,
                                       nil, 0, &outputs, &outputCount)
    if kr != KERN_SUCCESS {
        print("  [!] getBar0Info failed: kr=0x\(String(kr, radix: 16))")
        return nil
    }
    if outputCount >= 2 {
        return (outputs[0], outputs[1])
    }
    return (outputs[0], 0)
}

func readBAR2(_ connect: io_connect_t, offset: UInt32) -> UInt32? {
    var input: UInt64 = UInt64(offset)
    var output: UInt64 = 0
    var outputCount: UInt32 = 1
    let kr = IOConnectCallScalarMethod(connect, kReadBAR2,
                                       &input, 1, &output, &outputCount)
    if kr != KERN_SUCCESS { return nil }
    return UInt32(output)
}

func getBarInfo(_ connect: io_connect_t, barIndex: UInt32) -> (UInt64, UInt64)? {
    var input: UInt64 = UInt64(barIndex)
    var outputs: [UInt64] = [0, 0]
    var outputCount: UInt32 = 2
    let kr = IOConnectCallScalarMethod(connect, kGetBarInfo,
                                       &input, 1, &outputs, &outputCount)
    if kr != KERN_SUCCESS { return nil }
    return (outputs[0], outputs[1])
}

func readROM(_ connect: io_connect_t, offset: UInt32) -> UInt32? {
    var input: UInt64 = UInt64(offset)
    var output: UInt64 = 0
    var outputCount: UInt32 = 1
    let kr = IOConnectCallScalarMethod(connect, kReadROM,
                                       &input, 1, &output, &outputCount)
    if kr != KERN_SUCCESS { return nil }
    return UInt32(output)
}

func getInitRegs(_ connect: io_connect_t) -> (UInt32, UInt32, UInt32, UInt64)? {
    var outputs: [UInt64] = [0, 0, 0, 0]
    var outputCount: UInt32 = 4
    let kr = IOConnectCallScalarMethod(connect, kGetInitRegs,
                                       nil, 0, &outputs, &outputCount)
    if kr != KERN_SUCCESS { return nil }
    return (UInt32(outputs[0]), UInt32(outputs[1]), UInt32(outputs[2]), outputs[3])
}

func hex32(_ v: UInt32) -> String {
    return "0x" + String(format: "%08X", v)
}

func hex16(_ v: UInt32) -> String {
    return "0x" + String(format: "%04X", v)
}

// MARK: - Main

print("=== AMD Bridge — MMIO Tool ===")
print("    Target: AMD RX 580 (Polaris 20) via Thunderbolt")
print("")

print("[1] Finding AMDRX580Kext service...")
let service = findKextService()
if service == 0 {
    print("    ERROR: AMDRX580Kext not found. Is the kext loaded?")
    print("    Load with: sudo kmutil load -p /Library/Extensions/AMDRX580.kext")
    exit(1)
}
print("    OK: service handle = \(service)")

print("[2] Opening connection to kext...")
var connect: io_connect_t = 0
let openResult = IOServiceOpen(service, mach_task_self_, 0, &connect)
if openResult != KERN_SUCCESS {
    print("    ERROR: IOServiceOpen failed: 0x\(String(openResult, radix: 16))")
    exit(1)
}
print("    OK: connect handle = \(connect)")

print("[3] Querying BAR0 info...")
if let (phys, len) = getBar0Info(connect) {
    print("    BAR0 length: \(len) bytes (\(len / 1024 / 1024)MB)")
} else {
    print("    WARNING: could not get BAR0 info")
}

// Parse command line args
let args = CommandLine.arguments

if args.count >= 2 {
    let cmd = args[1]
    switch cmd {
    case "read":
        if args.count < 3 {
            print("Usage: amd-mmio read <hex_offset>")
            exit(1)
        }
        let offset = UInt32(args[2], radix: 16) ?? UInt32(args[2]) ?? 0
        if let val = readMMIO(connect, offset: offset) {
            print("  [\(hex16(offset))] = \(hex32(val))")
        } else {
            print("  ERROR: Read failed at offset \(hex16(offset))")
        }

    case "write":
        if args.count < 4 {
            print("Usage: amd-mmio write <hex_offset> <hex_value>")
            exit(1)
        }
        let offset = UInt32(args[2], radix: 16) ?? UInt32(args[2]) ?? 0
        let value  = UInt32(args[3], radix: 16) ?? UInt32(args[3]) ?? 0
        if writeMMIO(connect, offset: offset, value: value) {
            print("  OK: Wrote \(hex32(value)) to [\(hex16(offset))]")
        } else {
            print("  ERROR: Write failed")
        }

    case "scan":
        print("\n=== Register Scan (first 256 dwords) ===")
        for i in 0..<256 {
            let off = UInt32(i * 4)
            if let val = readMMIO(connect, offset: off) {
                if val != 0 && val != 0xFFFFFFFF {
                    print("  [\(hex16(off))] = \(hex32(val))")
                }
            }
        }

    case "readconfig":
        if args.count < 3 {
            print("Usage: amd-mmio readconfig <hex_offset>")
            exit(1)
        }
        let offset = UInt32(args[2], radix: 16) ?? UInt32(args[2]) ?? 0
        if let val = readConfig(connect, offset: offset) {
            print("  Config[\(hex16(offset))] = \(hex32(val))")
        } else {
            print("  ERROR: Config read failed at \(hex16(offset))")
        }

    case "writeconfig":
        if args.count < 4 {
            print("Usage: amd-mmio writeconfig <hex_offset> <hex_value>")
            exit(1)
        }
        let offset = UInt32(args[2], radix: 16) ?? UInt32(args[2]) ?? 0
        let value  = UInt32(args[3], radix: 16) ?? UInt32(args[3]) ?? 0
        var input: [UInt64] = [UInt64(offset), UInt64(value)]
        let kr = IOConnectCallScalarMethod(connect, kWriteConfig, &input, 2, nil, nil)
        if kr == KERN_SUCCESS {
            print("  OK: Wrote \(hex32(value)) to Config[\(hex16(offset))]")
        } else {
            print("  ERROR: Config write failed (kr=0x\(String(kr, radix: 16)))")
        }

    case "poweron":
        // Bring GPU from D2 to D0 via PCI PM Capability
        // PMCSR is at config offset 0x54 (PM capability at 0x50, +4 for control/status)
        print("\n=== Power State Transition: D2 -> D0 ===")
        print("[1] Reading PMCSR (config offset 0x54)...")
        if let pmcsr = readConfig(connect, offset: 0x54) {
            let curState = pmcsr & 0x3
            let stateName = ["D0", "D1", "D2", "D3hot"][Int(curState)]
            print("    PMCSR = \(hex32(pmcsr)) -> power state = \(stateName)")
            
            if curState == 0 {
                print("    Already in D0!")
            } else {
                print("[2] Writing D0 to PMCSR...")
                var input: [UInt64] = [UInt64(0x54), UInt64(pmcsr & ~UInt32(0x3))]
                let kr = IOConnectCallScalarMethod(connect, kWriteConfig, &input, 2, nil, nil)
                if kr == KERN_SUCCESS {
                    print("    OK: Wrote \(hex32(pmcsr & ~UInt32(0x3))) to PMCSR")
                    // Wait a moment for power transition
                    Thread.sleep(forTimeInterval: 0.1)
                    print("[3] Re-reading PMCSR...")
                    if let pmcsr2 = readConfig(connect, offset: 0x54) {
                        let newState = pmcsr2 & 0x3
                        let newName = ["D0", "D1", "D2", "D3hot"][Int(newState)]
                        print("    PMCSR = \(hex32(pmcsr2)) -> power state = \(newName)")
                    }
                    print("[4] Re-reading key MMIO registers...")
                    for reg in knownRegs {
                        if let val = readMMIO(connect, offset: reg.offset) {
                            print("    \(reg.name) [\(hex16(reg.offset))] = \(hex32(val))")
                        }
                    }
                } else {
                    print("    ERROR: Write failed (kr=0x\(String(kr, radix: 16)))")
                }
            }
        } else {
            print("    ERROR: Could not read PMCSR")
        }

    case "config":
        print("\n=== PCI Config Space ===")
        let configRegs: [(String, UInt32)] = [
            ("Vendor ID",      0x00),
            ("Device ID",      0x02),
            ("Command",        0x04),
            ("Status",         0x06),
            ("Revision ID",    0x08),
            ("Class Code",     0x09),
            ("Cache Line Size",0x0C),
            ("BAR0",           0x10),
            ("BAR1",           0x14),
            ("BAR2",           0x18),
            ("BAR3",           0x1C),
            ("BAR4",           0x20),
            ("BAR5",           0x24),
            ("Subsystem VID",  0x2C),
            ("Subsystem ID",   0x2E),
            ("ROM Base",       0x30),
            ("Cap Pointer",    0x34),
            ("Interrupt Line", 0x3C),
            ("Interrupt Pin",  0x3D),
            ("Min Grant",      0x3E),
            ("Max Latency",    0x3F),
        ]
        for (name, off) in configRegs {
            if let val = readConfig(connect, offset: off) {
                print("  \(name) (\(hex16(off))): \(hex32(val))")
            }
        }

    case "readrom":
        if args.count < 3 {
            print("Usage: amd-mmio readrom <hex_offset>")
            exit(1)
        }
        var offStr = args[2]
        if offStr.hasPrefix("0x") || offStr.hasPrefix("0X") {
            offStr = String(offStr.dropFirst(2))
        }
        let offset = UInt32(offStr, radix: 16) ?? UInt32(args[2]) ?? 0
        if let val = readROM(connect, offset: offset) {
            print("  ROM[\(hex16(offset))] = \(hex32(val))")
        } else {
            print("  ERROR: ROM read failed at \(hex16(offset))")
        }

    case "romsearch":
        // Search for a pattern in the ROM (first 64KB)
        let pattern: UInt32 = 0x4D4F5441  // 'ATOM' in LE
        print("\n=== ROM Search for 'ATOM' (0x\(String(pattern, radix: 16))) ===")
        for i in 0..<(0x10000 / 4) {
            let off = UInt32(i * 4)
            if let val = readROM(connect, offset: off) {
                if val == pattern {
                    print("  FOUND at offset \(hex16(off))")
                }
            }
        }
        print("  Search complete.")

    case "romdump":
        if args.count >= 3 {
            var offStr = args[2]
            if offStr.hasPrefix("0x") || offStr.hasPrefix("0X") {
                offStr = String(offStr.dropFirst(2))
            }
            let startOff = UInt32(offStr, radix: 16) ?? UInt32(args[2]) ?? 0
            let count = 64  // 256 bytes
            print("\n=== VBIOS ROM Dump (offset 0x\(String(startOff, radix: 16)), 256 bytes) ===\n")
            for i in 0..<count {
                let off = startOff + UInt32(i * 4)
                if let val = readROM(connect, offset: off) {
                    let b0 = val & 0xFF
                    let b1 = (val >> 8) & 0xFF
                    let b2 = (val >> 16) & 0xFF
                    let b3 = (val >> 24) & 0xFF
                    let s0 = (b0 >= 0x20 && b0 < 0x7F) ? String(UnicodeScalar(b0)!) : "."
                    let s1 = (b1 >= 0x20 && b1 < 0x7F) ? String(UnicodeScalar(b1)!) : "."
                    let s2 = (b2 >= 0x20 && b2 < 0x7F) ? String(UnicodeScalar(b2)!) : "."
                    let s3 = (b3 >= 0x20 && b3 < 0x7F) ? String(UnicodeScalar(b3)!) : "."
                    print("  \(hex16(off)): \(hex32(val))  \(s0)\(s1)\(s2)\(s3)")
                } else {
                    print("  \(hex16(off)): ERROR")
                }
            }
        } else {
            print("\n=== VBIOS ROM Dump (first 256 bytes) ===\n")
            for i in 0..<64 {
                let off = UInt32(i * 4)
                if let val = readROM(connect, offset: off) {
                    let b0 = val & 0xFF
                    let b1 = (val >> 8) & 0xFF
                    let b2 = (val >> 16) & 0xFF
                    let b3 = (val >> 24) & 0xFF
                    let s0 = (b0 >= 0x20 && b0 < 0x7F) ? String(UnicodeScalar(b0)!) : "."
                    let s1 = (b1 >= 0x20 && b1 < 0x7F) ? String(UnicodeScalar(b1)!) : "."
                    let s2 = (b2 >= 0x20 && b2 < 0x7F) ? String(UnicodeScalar(b2)!) : "."
                    let s3 = (b3 >= 0x20 && b3 < 0x7F) ? String(UnicodeScalar(b3)!) : "."
                    print("  \(hex16(off)): \(hex32(val))  \(s0)\(s1)\(s2)\(s3)")
                } else {
                    print("  \(hex16(off)): ERROR")
                }
            }
        }

    case "romsave":
        print("Saving full VBIOS ROM to vbios.bin...")
        var romData = Data()
        let romSize: UInt32 = 0x10000  // 64KB
        for i in 0..<(Int(romSize) / 4) {
            let off = UInt32(i * 4)
            if let val = readROM(connect, offset: off) {
                romData.append(UInt8(val & 0xFF))
                romData.append(UInt8((val >> 8) & 0xFF))
                romData.append(UInt8((val >> 16) & 0xFF))
                romData.append(UInt8((val >> 24) & 0xFF))
            } else {
                print("  ERROR reading ROM at offset \(hex16(off))")
                break
            }
        }
        let outPath = "vbios.bin"
        do {
            try romData.write(to: URL(fileURLWithPath: outPath))
            print("  Saved \(romData.count) bytes to \(outPath)")
        } catch {
            print("  ERROR writing file: \(error)")
        }

    case "diag":
        print("\n=== FULL DIAGNOSTIC ===\n")

        // 1. Init register snapshot (read during kext start())
        print("--- Init Register Snapshot (from kext start()) ---")
        if let (grbm, srbm, mc, bar0phys) = getInitRegs(connect) {
            print("  GRBM_STATUS  = \(hex32(grbm))")
            print("  SRBM_STATUS  = \(hex32(srbm))")
            print("  MC_SEQ_MISC0 = \(hex32(mc))")
            print("  BAR0 phys    = 0x\(String(bar0phys, radix: 16))")
        } else {
            print("  ERROR: getInitRegs failed")
        }

        // 2. BAR info
        print("\n--- BAR Mapping Info ---")
        if let (phys0, len0) = getBarInfo(connect, barIndex: 0) {
            print("  BAR0: phys=0x\(String(phys0, radix: 16)) len=\(len0) (\(len0/1024/1024)MB)")
        }
        if let (phys2, len2) = getBarInfo(connect, barIndex: 2) {
            print("  BAR2: phys=0x\(String(phys2, radix: 16)) len=\(len2) (\(len2/1024)KB)")
        } else {
            print("  BAR2: not mapped")
        }

        // 3. Extended config space — AER registers
        print("\n--- Extended Config Space (PCIe capabilities + AER) ---")
        let extConfigRegs: [(String, UInt32)] = [
            ("PCIe Cap ID",        0x58),
            ("PCIe DevCap",        0x5C),
            ("PCIe DevCtrl/Status",0x60),
            ("PCIe LinkCap",       0x64),
            ("PCIe LinkCtrl/Stat", 0x68),
            ("AER Cap ID",         0x100),
            ("AER Uncorr Status",  0x104),
            ("AER Uncorr Mask",    0x108),
            ("AER Uncorr Severity",0x10C),
            ("AER Corr Status",    0x110),
            ("AER Corr Mask",      0x114),
            ("AER RootErr Cmd",    0x11C),
            ("AER RootErr Status", 0x120),
        ]
        for (name, off) in extConfigRegs {
            if let val = readConfig(connect, offset: off) {
                print("  \(name) (0x\(String(format: "%03X", off))): \(hex32(val))")
            }
        }

        // 4. VBIOS ROM header
        print("\n--- VBIOS ROM (first 64 bytes) ---")
        for i in 0..<16 {
            let off = UInt32(i * 4)
            if let val = readROM(connect, offset: off) {
                print("  ROM[\(hex16(off))] = \(hex32(val))")
            } else {
                print("  ROM[\(hex16(off))] = ERROR")
            }
        }
        // Check for AMD ROM signature (0x55AA at offset 0)
        if let sig = readROM(connect, offset: 0) {
            if (sig & 0xFFFF) == 0xAA55 {
                print("  -> Valid ROM signature found (0x55AA)")
                if let romSize = readROM(connect, offset: 2) {
                    let sizeBytes = (romSize & 0xFF) * 512
                    print("  -> ROM size indicator: \(romSize & 0xFF) = \(sizeBytes) bytes")
                }
            } else {
                print("  -> No valid ROM signature (got 0x\(String(format: "%04X", sig & 0xFFFF)))")
            }
        }

        // 5. BAR2 doorbell scan
        print("\n--- BAR2 Doorbell Region (first 16 dwords) ---")
        for i in 0..<16 {
            let off = UInt32(i * 4)
            if let val = readBAR2(connect, offset: off) {
                print("  BAR2[\(hex16(off))] = \(hex32(val))")
            } else {
                print("  BAR2[\(hex16(off))] = ERROR")
            }
        }

        // 6. Live MMIO reads (compare with init snapshot)
        print("\n--- Live MMIO Reads ---")
        for reg in knownRegs.prefix(10) {
            if let val = readMMIO(connect, offset: reg.offset) {
                print("  \(reg.name) [\(hex16(reg.offset))] = \(hex32(val))")
            }
        }

    case "atomtrace":
        print("=== ATOM BIOS Init — DRY-RUN TRACE (no MMIO writes) ===")
        do {
            var input: UInt64 = 1  // dry_run = 1
            var output: UInt64 = 0
            var outCount: UInt32 = 1
            let kr = IOConnectCallScalarMethod(connect, kAtomInit,
                                               &input, 1, &output, &outCount)
            if kr == KERN_SUCCESS {
                print("  ATOM dry-run result: \(output)")
                print("  (Check 'log show --predicate 'sender == \"AMDRX580\"' --last 1m' for trace)")
            } else {
                print("  [!] atomtrace failed: kr=\(kr)")
            }
        }

    case "atominit":
        print("=== Executing ATOM BIOS Init — LIVE ===")
        var input: UInt64 = 0  // dry_run = 0 (live)
        var output: UInt64 = 0
        var outCount: UInt32 = 1
        let kr = IOConnectCallScalarMethod(connect, kAtomInit,
                                           &input, 1, &output, &outCount)
        if kr == KERN_SUCCESS {
            print("  ATOM init result: \(output)")
        } else {
            print("  [!] atominit failed: kr=\(kr)")
        }
        // Check registers after init
        print("\n--- Post-init register check ---")
        if let grbm = readMMIO(connect, offset: 0x8010) {
            print("  GRBM_STATUS  = \(hex32(grbm))")
        }
        if let mc = readMMIO(connect, offset: 0x2630) {
            print("  MC_SEQ_MISC0 = \(hex32(mc))")
        }
        if let memsize = readMMIO(connect, offset: 0xDE0) {
            print("  CONFIG_MEMSIZE (0xDE0) = \(hex32(memsize))")
        }

    default:
        print("Unknown command: \(cmd)")
        print("Commands: read <off>, write <off> <val>, scan, config, readconfig <off>, writeconfig <off> <val>, poweron, romdump <off>, romsave, atomtrace, atominit")
    }
} else {
    // Default: dump known registers
    print("\n=== AMD RX 580 Register Dump ===\n")
    print("Register                          Offset    Value       Description")
    print(String(repeating: "-", count: 80))

    for reg in knownRegs {
        let offStr = hex16(reg.offset)
        if let val = readMMIO(connect, offset: reg.offset) {
            let valStr = hex32(val)
            print("\(reg.name)  \(offStr)  \(valStr)  \(reg.desc)")

            // Decode special registers
            if reg.name == "mmGRBM_STATUS" {
                let guiActive = (val >> 31) & 1
                let cpBusy = (val >> 14) & 1
                print("    -> GUI_ACTIVE=\(guiActive) CP_BUSY=\(cpBusy)")
                if val == 0 { print("    -> GPU is IDLE (expected for uninitialized card)") }
            }
            if reg.name == "mmMC_SEQ_MISC0" {
                if val == 0xFFFFFFFF {
                    print("    -> GPU in D3 (powered down)")
                } else {
                    let memType = (val >> 28) & 0xF
                    let memVendor = (val >> 24) & 0xF
                    let memDensity = (val >> 20) & 0xF
                    print("    -> Memory type=\(memType) (5=GDDR5) vendor=\(memVendor) density=\(memDensity)")
                }
            }
        } else {
            print("\(reg.name)  \(offStr)  ERROR")
        }
    }

    // Also dump PCI config space
    print("\n=== PCI Config Space (key registers) ===\n")
    let configRegs: [(String, UInt32)] = [
        ("Vendor/Device", 0x00),
        ("Command/Status", 0x04),
        ("Rev/Class",     0x08),
        ("BAR0",          0x10),
        ("BAR2",          0x18),
        ("Subsystem",     0x2C),
        ("ROM Base",      0x30),
    ]
    for (name, off) in configRegs {
        if let val = readConfig(connect, offset: off) {
            print("  \(name) (\(hex16(off))): \(hex32(val))")
        }
    }
}

IOServiceClose(connect)
print("\n=== Done ===")
