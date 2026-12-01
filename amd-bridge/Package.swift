// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "amd-bridge",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "amd-probe",
            path: "Sources/amd-probe"
        ),
        .executableTarget(
            name: "amd-mmio",
            path: "Sources/amd-mmio"
        ),
    ]
)
