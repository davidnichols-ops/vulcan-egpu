// AMDRX580Driver.cpp — DriverKit DEXT for AMD RX 580 (Polaris 20)
//
// Matches the PCI device, opens it, discovers BARs, and exposes
// bounded explicit register/config control to userspace.
// No implicit hardware initialization writes. NO ATOM execution.

#include "AMDRX580Driver.h"
#include "AMDRX580UserClient.h"

#include <DriverKit/DriverKit.h>
#include <DriverKit/IOLib.h>
#include <DriverKit/IOUserServer.h>
#include <DriverKit/IOBufferMemoryDescriptor.h>
#include <DriverKit/IODMACommand.h>
#include <DriverKit/OSDictionary.h>
#include <DriverKit/OSString.h>
#include <PCIDriverKit/IOPCIDevice.h>

#include <os/log.h>

#define LOG_PREFIX "AMDRX580"

#define dlog(fmt, ...)  os_log(OS_LOG_DEFAULT, LOG_PREFIX ": " fmt, ##__VA_ARGS__)

static kern_return_t ReadBAR32(IOPCIDevice *pci, uint8_t barIndex, uint64_t offset, uint32_t *value)
{
    if (offset & 0x3)
        return kIOReturnBadArgument;

    uint8_t memoryIndex = 0, barType = 0;
    uint64_t barSize = 0;
    kern_return_t kr = pci->GetBARInfo(barIndex, &memoryIndex, &barSize, &barType);
    if (kr != kIOReturnSuccess)
        return kr;
    if (barSize < 4 || offset > barSize - 4)
        return kIOReturnBadArgument;

    pci->MemoryRead32(memoryIndex, offset, value);
    return kIOReturnSuccess;
}

static kern_return_t GetRegisterBAR(IOPCIDevice *pci, uint8_t *memoryIndex, uint64_t *barSize)
{
    uint8_t barType = 0;
    return pci->GetBARInfo(kPCIMemoryRangeBAR5, memoryIndex, barSize, &barType);
}

static kern_return_t ValidateBAR32Access(IOPCIDevice *pci, uint8_t barIndex, uint64_t offset, uint8_t *memoryIndex)
{
    if (offset & 0x3)
        return kIOReturnBadArgument;

    uint8_t barType = 0;
    uint64_t barSize = 0;
    kern_return_t kr = pci->GetBARInfo(barIndex, memoryIndex, &barSize, &barType);
    if (kr != kIOReturnSuccess)
        return kr;
    if (barSize < 4 || offset > barSize - 4)
        return kIOReturnBadArgument;

    return kIOReturnSuccess;
}

static kern_return_t WriteBAR32(IOPCIDevice *pci,
                                uint8_t barIndex,
                                uint64_t offset,
                                uint32_t value,
                                uint32_t *before,
                                uint32_t *after)
{
    uint8_t memoryIndex = 0;
    kern_return_t kr = ValidateBAR32Access(pci, barIndex, offset, &memoryIndex);
    if (kr != kIOReturnSuccess)
        return kr;

    uint32_t oldValue = 0;
    pci->MemoryRead32(memoryIndex, offset, &oldValue);
    pci->MemoryWrite32(memoryIndex, offset, value);

    uint32_t readback = 0;
    pci->MemoryRead32(memoryIndex, offset, &readback);

    if (before)
        *before = oldValue;
    if (after)
        *after = readback;

    dlog("BAR%u write [0x%llx]: old=0x%08x value=0x%08x readback=0x%08x\n",
         barIndex, offset, oldValue, value, readback);
    return kIOReturnSuccess;
}

// ─── AMDRX580Driver implementation ────────────────────────────────────────────

struct AMDRX580Driver_IVars {
    IOBufferMemoryDescriptor *dmaMemory;
    IODMACommand             *dmaCommand;
    uint64_t                  dmaSize;
    uint64_t                  dmaCpuAddress;
    uint64_t                  dmaFlags;
    uint32_t                  dmaSegmentCount;
    IOAddressSegment          dmaSegments[8];
};

bool AMDRX580Driver::init()
{
    if (!super::init())
        return false;
    ivars = IONewZero(AMDRX580Driver_IVars, 1);
    if (!ivars)
        return false;
    dlog("init\n");
    return true;
}

void AMDRX580Driver::free()
{
    dlog("free\n");
    FreePersistentDMA();
    IOSafeDeleteNULL(ivars, AMDRX580Driver_IVars, 1);
    super::free();
}

kern_return_t AMDRX580Driver::Start_Impl(IOService * provider)
{
    kern_return_t kr;

    kr = Start(provider, SUPERDISPATCH);
    if (kr != kIOReturnSuccess) {
        dlog("super::Start failed: 0x%x\n", kr);
        return kr;
    }

    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (!pci) {
        dlog("Provider is not IOPCIDevice\n");
        return kIOReturnBadArgument;
    }

    // Open the PCI device — enables Memory Space and Bus Master
    kr = pci->Open(this, 0);
    if (kr != kIOReturnSuccess) {
        dlog("IOPCIDevice::Open failed: 0x%x\n", kr);
        return kr;
    }

    dlog("PCI device opened\n");

    // Read device identity from config space
    uint32_t identity = 0, classRevision = 0, commandStatus = 0;
    pci->ConfigurationRead32(0x00, &identity);
    pci->ConfigurationRead32(0x08, &classRevision);
    pci->ConfigurationRead32(0x04, &commandStatus);

    dlog("Identity: 0x%08X  Class/Rev: 0x%08X  Command/Status: 0x%08X\n",
         identity, classRevision, commandStatus);

    // Get BAR0 info
    uint8_t bar0Idx = 0, barType = 0;
    uint64_t bar0Size = 0;
    kr = pci->GetBARInfo(kPCIMemoryRangeBAR0, &bar0Idx, &bar0Size, &barType);
    if (kr == kIOReturnSuccess) {
        dlog("BAR0: memoryIndex=%u size=%llu type=%u\n",
             bar0Idx, bar0Size, barType);
    } else {
        dlog("GetBARInfo BAR0 failed: 0x%x\n", kr);
    }

    // Get BAR2 info
    uint8_t bar2Idx = 0;
    uint64_t bar2Size = 0;
    kr = pci->GetBARInfo(kPCIMemoryRangeBAR2, &bar2Idx, &bar2Size, &barType);
    if (kr == kIOReturnSuccess) {
        dlog("BAR2: memoryIndex=%u size=%llu type=%u\n",
             bar2Idx, bar2Size, barType);
    } else {
        dlog("GetBARInfo BAR2 failed: 0x%x\n", kr);
    }

    // Polaris exposes its 256 KiB register MMIO aperture through BAR5
    uint8_t registerIdx = 0;
    uint64_t registerSize = 0;
    kr = GetRegisterBAR(pci, &registerIdx, &registerSize);
    if (kr == kIOReturnSuccess) {
        dlog("BAR5 registers: memoryIndex=%u size=%llu\n",
             registerIdx, registerSize);

        uint32_t grbmStatus = 0;
        pci->MemoryRead32(registerIdx, 0x8010, &grbmStatus);
        dlog("GRBM_STATUS (0x8010) = 0x%08X\n", grbmStatus);

        uint32_t grbmStatus2 = 0;
        pci->MemoryRead32(registerIdx, 0x8008, &grbmStatus2);
        dlog("GRBM_STATUS2 (0x8008) = 0x%08X\n", grbmStatus2);

        uint32_t srbmStatus = 0;
        pci->MemoryRead32(registerIdx, 0x0E50, &srbmStatus);
        dlog("SRBM_STATUS (0x0E50) = 0x%08X\n", srbmStatus);
    } else {
        dlog("GetBARInfo BAR5 failed: 0x%x\n", kr);
    }

    // Register for matching so userspace can find us
    RegisterService();

    dlog("Driver started, RegisterService() called\n");
    return kIOReturnSuccess;
}

kern_return_t AMDRX580Driver::Stop_Impl(IOService * provider)
{
    dlog("Stop\n");
    FreePersistentDMA();

    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, provider);
    if (pci) {
        pci->Close(this, 0);
    }

    return Stop(provider, SUPERDISPATCH);
}

kern_return_t AMDRX580Driver::FreePersistentDMA()
{
    if (!ivars)
        return kIOReturnSuccess;

    if (ivars->dmaCommand) {
        ivars->dmaCommand->CompleteDMA(kIODMACommandCompleteDMANoOptions);
        ivars->dmaCommand->release();
        ivars->dmaCommand = nullptr;
    }
    if (ivars->dmaMemory) {
        ivars->dmaMemory->release();
        ivars->dmaMemory = nullptr;
    }
    ivars->dmaSize = 0;
    ivars->dmaCpuAddress = 0;
    ivars->dmaFlags = 0;
    ivars->dmaSegmentCount = 0;
    for (uint32_t i = 0; i < 8; i++) {
        ivars->dmaSegments[i].address = 0;
        ivars->dmaSegments[i].length = 0;
    }
    return kIOReturnSuccess;
}

kern_return_t AMDRX580Driver::AllocPersistentDMA(IOPCIDevice *pci, uint64_t size)
{
    if (!ivars || !pci)
        return kIOReturnNotReady;
    if (size < 4096 || size > 4 * 1024 * 1024 || (size & 0xfff))
        return kIOReturnBadArgument;

    FreePersistentDMA();

    IOBufferMemoryDescriptor *memory = nullptr;
    IODMACommand *dma = nullptr;
    kern_return_t kr = IOBufferMemoryDescriptor::Create(kIOMemoryDirectionOutIn, size, 4096, &memory);
    if (kr != kIOReturnSuccess || !memory)
        return kr == kIOReturnSuccess ? kIOReturnError : kr;

    IOAddressSegment cpuRange = {};
    uint64_t flags = 0;
    uint32_t segCount = 8;
    IOAddressSegment segs[8] = {};
    bool prepared = false;
    kern_return_t result = kIOReturnError;

    do {
        kr = memory->SetLength(size);
        if (kr != kIOReturnSuccess) { result = kr; break; }

        kr = memory->GetAddressRange(&cpuRange);
        if (kr != kIOReturnSuccess || !cpuRange.address || cpuRange.length < size) {
            result = kr == kIOReturnSuccess ? kIOReturnError : kr;
            break;
        }

        // Zero-initialize persistent coherent host RAM buffer
        memset(reinterpret_cast<void *>(static_cast<uintptr_t>(cpuRange.address)), 0, static_cast<size_t>(size));
        __sync_synchronize();

        IODMACommandSpecification spec = {};
        spec.options = kIODMACommandSpecificationNoOptions;
        spec.maxAddressBits = 40;
        kr = IODMACommand::Create(pci, kIODMACommandCreateNoOptions, &spec, &dma);
        if (kr != kIOReturnSuccess || !dma) {
            result = kr == kIOReturnSuccess ? kIOReturnError : kr;
            break;
        }

        kr = dma->PrepareForDMA(kIODMACommandPrepareForDMANoOptions, memory, 0, 0, &flags, &segCount, segs);
        if (kr != kIOReturnSuccess || segCount == 0) {
            result = kr == kIOReturnSuccess ? kIOReturnIOError : kr;
            break;
        }
        prepared = true;

        ivars->dmaMemory = memory;
        ivars->dmaCommand = dma;
        ivars->dmaSize = size;
        ivars->dmaCpuAddress = cpuRange.address;
        ivars->dmaFlags = flags;
        ivars->dmaSegmentCount = segCount;
        for (uint32_t i = 0; i < segCount && i < 8; i++)
            ivars->dmaSegments[i] = segs[i];

        dlog("Persistent DMA alloc size=%llu segs=%u seg0=0x%llx len=%llu cpu=0x%llx\n",
             size, segCount, segs[0].address, segs[0].length, cpuRange.address);
        return kIOReturnSuccess;
    } while (false);

    if (prepared && dma)
        dma->CompleteDMA(kIODMACommandCompleteDMANoOptions);
    if (dma)
        dma->release();
    memory->release();
    return result;
}

kern_return_t AMDRX580Driver::GetPersistentDMAInfo(
    uint64_t *size,
    uint64_t *cpuAddress,
    uint64_t *flags,
    uint32_t *segmentCount,
    IOAddressSegment *segments,
    uint32_t maxSegments)
{
    if (!ivars)
        return kIOReturnNotReady;
    if (size) *size = ivars->dmaSize;
    if (cpuAddress) *cpuAddress = ivars->dmaCpuAddress;
    if (flags) *flags = ivars->dmaFlags;
    if (segmentCount) *segmentCount = ivars->dmaSegmentCount;
    if (segments) {
        for (uint32_t i = 0; i < maxSegments; i++) {
            if (i < ivars->dmaSegmentCount && i < 8)
                segments[i] = ivars->dmaSegments[i];
            else {
                segments[i].address = 0;
                segments[i].length = 0;
            }
        }
    }
    return kIOReturnSuccess;
}

kern_return_t AMDRX580Driver::ReadPersistentDMA32(uint64_t offset, uint32_t *value)
{
    if (!ivars || !ivars->dmaMemory || !ivars->dmaCpuAddress)
        return kIOReturnNotReady;
    if ((offset & 0x3) || offset + 4 > ivars->dmaSize)
        return kIOReturnBadArgument;
    __sync_synchronize();
    volatile uint32_t *ptr = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(ivars->dmaCpuAddress + offset));
    *value = *ptr;
    return kIOReturnSuccess;
}

kern_return_t AMDRX580Driver::WritePersistentDMA32(uint64_t offset, uint32_t value, uint32_t *readback)
{
    if (!ivars || !ivars->dmaMemory || !ivars->dmaCpuAddress)
        return kIOReturnNotReady;
    if ((offset & 0x3) || offset + 4 > ivars->dmaSize)
        return kIOReturnBadArgument;
    volatile uint32_t *ptr = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(ivars->dmaCpuAddress + offset));
    *ptr = value;
    __sync_synchronize();
    if (readback)
        *readback = *ptr;
    return kIOReturnSuccess;
}

IOBufferMemoryDescriptor *AMDRX580Driver::CopyPersistentDMAMemory()
{
    if (!ivars || !ivars->dmaMemory)
        return nullptr;
    ivars->dmaMemory->retain();
    return ivars->dmaMemory;
}

kern_return_t AMDRX580Driver::NewUserClient_Impl(
    uint32_t type,
    IOUserClient ** userClient)
{
    dlog("NewUserClient type=%u\n", type);

    IOService *service = nullptr;
    kern_return_t kr = Create(this, "UserClientProperties", &service);
    if (kr != kIOReturnSuccess) {
        dlog("Create UserClientProperties failed: 0x%x\n", kr);
        return kr;
    }

    *userClient = OSDynamicCast(IOUserClient, service);
    if (!*userClient) {
        service->release();
        return kIOReturnError;
    }

    return kIOReturnSuccess;
}

// ─── AMDRX580UserClient implementation ────────────────────────────────────────

// External method selectors
enum {
    kReadConfig32       = 0,
    kReadBAR0_32        = 1,
    kReadBAR2_32        = 2,
    kGetBARInfo         = 3,
    kReadRegister32     = 4,
    kWriteRegister32    = 5,
    kModifyRegister32   = 6,
    kWriteConfig16      = 7,
    kTestDMA            = 8,
    kWriteConfig32      = 9,
    kResetProof         = 10,
    kWriteBAR0_32       = 11,
    kWriteRegister32Raw = 12,
    kDmaAlloc           = 13,
    kDmaInfo            = 14,
    kDmaRead32          = 15,
    kDmaWrite32         = 16,
    kDmaFree            = 17,
    kMethodCount
};

bool AMDRX580UserClient::init()
{
    if (!super::init())
        return false;
    dlog("UserClient init\n");
    return true;
}

void AMDRX580UserClient::free()
{
    dlog("UserClient free\n");
    super::free();
}

kern_return_t AMDRX580UserClient::Start_Impl(IOService * provider)
{
    kern_return_t kr = Start(provider, SUPERDISPATCH);
    if (kr != kIOReturnSuccess)
        return kr;

    dlog("UserClient started\n");
    return kIOReturnSuccess;
}

kern_return_t AMDRX580UserClient::Stop_Impl(IOService * provider)
{
    dlog("UserClient stop\n");
    return Stop(provider, SUPERDISPATCH);
}

kern_return_t AMDRX580UserClient::ExternalMethod(
    uint64_t                            selector,
    IOUserClientMethodArguments       * arguments,
    const IOUserClientMethodDispatch  * dispatch,
    OSObject                          * target,
    void                              * reference)
{
    if (selector >= kMethodCount)
        return kIOReturnBadArgument;

    // Get the driver (our provider) to access the PCI device
    AMDRX580Driver *driver = OSDynamicCast(AMDRX580Driver, GetProvider());
    if (!driver)
        return kIOReturnNotAttached;

    // Access the PCI device through the driver's provider
    IOPCIDevice *pci = OSDynamicCast(IOPCIDevice, driver->GetProvider());
    if (!pci)
        return kIOReturnNotAttached;

    switch (selector) {
    case kReadConfig32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        if ((offset & 0x3) || offset > 0xffc)
            return kIOReturnBadArgument;

        uint32_t value = 0;
        pci->ConfigurationRead32(offset, &value);

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1) {
            arguments->scalarOutput[0] = value;
        }
        return kIOReturnSuccess;
    }

    case kReadBAR0_32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];

        // Enforce 4-byte alignment (ARM64 safety)
        if (offset & 0x3) {
            dlog("Reject unaligned BAR0 read at 0x%llx\n", offset);
            return kIOReturnBadArgument;
        }

        uint32_t value = 0;
        kern_return_t readKr = ReadBAR32(pci, kPCIMemoryRangeBAR0, offset, &value);
        if (readKr != kIOReturnSuccess)
            return readKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1) {
            arguments->scalarOutput[0] = value;
        }
        return kIOReturnSuccess;
    }

    case kWriteBAR0_32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        uint32_t value = static_cast<uint32_t>(arguments->scalarInput[1]);
        uint32_t before = 0, readback = 0;
        kern_return_t writeKr = WriteBAR32(pci, kPCIMemoryRangeBAR0, offset, value, &before, &readback);
        if (writeKr != kIOReturnSuccess)
            return writeKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 2) {
            arguments->scalarOutput[0] = before;
            arguments->scalarOutput[1] = readback;
        }
        return kIOReturnSuccess;
    }

    case kReadBAR2_32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];

        if (offset & 0x3) {
            dlog("Reject unaligned BAR2 read at 0x%llx\n", offset);
            return kIOReturnBadArgument;
        }

        uint32_t value = 0;
        kern_return_t readKr = ReadBAR32(pci, kPCIMemoryRangeBAR2, offset, &value);
        if (readKr != kIOReturnSuccess)
            return readKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1) {
            arguments->scalarOutput[0] = value;
        }
        return kIOReturnSuccess;
    }

    case kGetBARInfo: {
        uint8_t bar0Idx = 0, bar2Idx = 0, bar5Idx = 0, barType = 0;
        uint64_t bar0Size = 0, bar2Size = 0, bar5Size = 0;

        pci->GetBARInfo(kPCIMemoryRangeBAR0, &bar0Idx, &bar0Size, &barType);
        pci->GetBARInfo(kPCIMemoryRangeBAR2, &bar2Idx, &bar2Size, &barType);
        pci->GetBARInfo(kPCIMemoryRangeBAR5, &bar5Idx, &bar5Size, &barType);

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 6) {
            arguments->scalarOutput[0] = bar0Idx;
            arguments->scalarOutput[1] = bar0Size;
            arguments->scalarOutput[2] = bar2Idx;
            arguments->scalarOutput[3] = bar2Size;
            arguments->scalarOutput[4] = bar5Idx;
            arguments->scalarOutput[5] = bar5Size;
        }
        return kIOReturnSuccess;
    }

    case kReadRegister32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        if (offset & 0x3) {
            dlog("Reject unaligned register read at 0x%llx\n", offset);
            return kIOReturnBadArgument;
        }

        uint32_t value = 0;
        kern_return_t readKr = ReadBAR32(pci, kPCIMemoryRangeBAR5, offset, &value);
        if (readKr != kIOReturnSuccess)
            return readKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1) {
            arguments->scalarOutput[0] = value;
        }
        return kIOReturnSuccess;
    }

    case kWriteRegister32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        uint32_t value = static_cast<uint32_t>(arguments->scalarInput[1]);
        uint32_t before = 0, readback = 0;
        kern_return_t writeKr = WriteBAR32(pci, kPCIMemoryRangeBAR5, offset, value, &before, &readback);
        if (writeKr != kIOReturnSuccess)
            return writeKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 2) {
            arguments->scalarOutput[0] = before;
            arguments->scalarOutput[1] = readback;
        }
        return kIOReturnSuccess;
    }

    case kWriteRegister32Raw: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        uint32_t value = static_cast<uint32_t>(arguments->scalarInput[1]);
        uint8_t memoryIndex = 0;
        kern_return_t validKr = ValidateBAR32Access(pci, kPCIMemoryRangeBAR5, offset, &memoryIndex);
        if (validKr != kIOReturnSuccess)
            return validKr;

        pci->MemoryWrite32(memoryIndex, offset, value);
        return kIOReturnSuccess;
    }

    case kModifyRegister32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 3)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        uint32_t mask = static_cast<uint32_t>(arguments->scalarInput[1]);
        uint32_t bits = static_cast<uint32_t>(arguments->scalarInput[2]);

        uint32_t before = 0;
        kern_return_t readKr = ReadBAR32(pci, kPCIMemoryRangeBAR5, offset, &before);
        if (readKr != kIOReturnSuccess)
            return readKr;

        uint32_t value = (before & ~mask) | (bits & mask);
        uint32_t ignoredBefore = 0, readback = 0;
        kern_return_t writeKr = WriteBAR32(pci, kPCIMemoryRangeBAR5, offset, value, &ignoredBefore, &readback);
        if (writeKr != kIOReturnSuccess)
            return writeKr;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 3) {
            arguments->scalarOutput[0] = before;
            arguments->scalarOutput[1] = readback;
            arguments->scalarOutput[2] = value;
        }
        return kIOReturnSuccess;
    }

    case kWriteConfig16: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        if ((offset & 0x1) || offset > 0xffe)
            return kIOReturnBadArgument;

        uint16_t value = static_cast<uint16_t>(arguments->scalarInput[1]);
        uint16_t before = 0, readback = 0;
        pci->ConfigurationRead16(offset, &before);
        pci->ConfigurationWrite16(offset, value);
        pci->ConfigurationRead16(offset, &readback);

        dlog("config16 write [0x%llx]: old=0x%04x value=0x%04x readback=0x%04x\n",
             offset, before, value, readback);

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 2) {
            arguments->scalarOutput[0] = before;
            arguments->scalarOutput[1] = readback;
        }
        return kIOReturnSuccess;
    }

    case kTestDMA: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t size = arguments->scalarInput[0];
        uint64_t alignment = arguments->scalarInput[1];
        if (size < 4096 || size > 1024 * 1024 || (size & 0xfff))
            return kIOReturnBadArgument;
        if (alignment != 0 && alignment != 4096)
            return kIOReturnBadArgument;

        IOBufferMemoryDescriptor *memory = nullptr;
        IODMACommand *dma = nullptr;
        kern_return_t kr = IOBufferMemoryDescriptor::Create(kIOMemoryDirectionOutIn, size, alignment, &memory);
        if (kr != kIOReturnSuccess || !memory) {
            dlog("DMA test buffer create failed: 0x%x\n", kr);
            return kr == kIOReturnSuccess ? kIOReturnError : kr;
        }

        kern_return_t result = kIOReturnError;
        bool prepared = false;
        uint64_t flags = 0;
        uint32_t segmentCount = 4;
        IOAddressSegment segments[4] = {};
        IOAddressSegment cpuRange = {};

        do {
            kr = memory->SetLength(size);
            if (kr != kIOReturnSuccess) { result = kr; break; }
            kr = memory->GetAddressRange(&cpuRange);
            if (kr != kIOReturnSuccess || !cpuRange.address || cpuRange.length < size) { result = kr == kIOReturnSuccess ? kIOReturnError : kr; break; }

            volatile uint32_t *words = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(cpuRange.address));
            uint32_t first = 0x56534c43;
            uint32_t last = 0x444d4121;
            words[0] = first;
            words[(size / 4) - 1] = last;
            if (words[0] != first || words[(size / 4) - 1] != last) { result = kIOReturnIOError; break; }

            IODMACommandSpecification spec = {};
            spec.options = kIODMACommandSpecificationNoOptions;
            spec.maxAddressBits = 40;
            kr = IODMACommand::Create(pci, kIODMACommandCreateNoOptions, &spec, &dma);
            if (kr != kIOReturnSuccess || !dma) { result = kr == kIOReturnSuccess ? kIOReturnError : kr; break; }

            kr = dma->PrepareForDMA(kIODMACommandPrepareForDMANoOptions, memory, 0, 0, &flags, &segmentCount, segments);
            if (kr != kIOReturnSuccess) { result = kr; break; }
            prepared = true;
            if (!segmentCount) { result = kIOReturnIOError; break; }

            if (arguments->scalarOutput && arguments->scalarOutputCount >= 16) {
                arguments->scalarOutput[0] = (static_cast<uint64_t>(first) << 32) | last;
                arguments->scalarOutput[1] = size;
                arguments->scalarOutput[2] = cpuRange.address;
                arguments->scalarOutput[3] = cpuRange.length;
                arguments->scalarOutput[4] = flags;
                arguments->scalarOutput[5] = segmentCount;
                arguments->scalarOutput[6] = 40;
                arguments->scalarOutput[7] = alignment;
                for (uint32_t i = 0; i < 4; i++) {
                    arguments->scalarOutput[8 + (i * 2)] = i < segmentCount ? segments[i].address : 0;
                    arguments->scalarOutput[9 + (i * 2)] = i < segmentCount ? segments[i].length : 0;
                }
            }
            result = kIOReturnSuccess;
        } while (false);

        if (prepared && dma) {
            kern_return_t completeKr = dma->CompleteDMA(kIODMACommandCompleteDMANoOptions);
            if (result == kIOReturnSuccess && completeKr != kIOReturnSuccess)
                result = completeKr;
        }
        if (dma)
            dma->release();
        memory->release();
        dlog("DMA test size=%llu result=0x%x segments=%u first=0x%llx len=%llu\n",
             size, result, segmentCount, segments[0].address, segments[0].length);
        return result;
    }

    case kWriteConfig32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;

        uint64_t offset = arguments->scalarInput[0];
        if ((offset & 0x3) || offset > 0xffc)
            return kIOReturnBadArgument;

        uint32_t value = static_cast<uint32_t>(arguments->scalarInput[1]);
        uint32_t before = 0, readback = 0;
        pci->ConfigurationRead32(offset, &before);
        pci->ConfigurationWrite32(offset, value);
        pci->ConfigurationRead32(offset, &readback);

        dlog("config32 write [0x%llx]: old=0x%08x value=0x%08x readback=0x%08x\n",
             offset, before, value, readback);

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 2) {
            arguments->scalarOutput[0] = before;
            arguments->scalarOutput[1] = readback;
        }
        return kIOReturnSuccess;
    }

    case kResetProof: {
        uint32_t commandStatusBefore = 0;
        uint32_t commandStatusAfter = 0;
        uint16_t commandBefore = 0;
        uint16_t commandAfterClear = 0;
        uint32_t resetReadback = 0;
        uint32_t memsize = 0;
        uint32_t grbm = 0;
        uint32_t grbm2 = 0;
        uint32_t srbm = 0;
        uint32_t polls = 0;
        uint32_t settled = 0;
        kern_return_t result = kIOReturnSuccess;

        pci->ConfigurationRead32(0x04, &commandStatusBefore);
        pci->ConfigurationRead16(0x04, &commandBefore);

        pci->ConfigurationWrite16(0x04, commandBefore & ~static_cast<uint16_t>(0x4));
        pci->ConfigurationRead16(0x04, &commandAfterClear);

        pci->ConfigurationWrite32(0x7c, 0x39d5e86b);
        pci->ConfigurationRead32(0x7c, &resetReadback);
        IODelay(100);

        for (polls = 0; polls < 100000; polls++) {
            kern_return_t readKr = ReadBAR32(pci, kPCIMemoryRangeBAR5, 0x5428, &memsize);
            if (readKr == kIOReturnSuccess && memsize != 0xffffffff) {
                settled = 1;
                break;
            }
            IODelay(1);
        }

        pci->ConfigurationWrite16(0x04, (commandBefore & ~static_cast<uint16_t>(0x4)) | static_cast<uint16_t>(0x4));
        pci->ConfigurationRead32(0x04, &commandStatusAfter);

        ReadBAR32(pci, kPCIMemoryRangeBAR5, 0x8010, &grbm);
        ReadBAR32(pci, kPCIMemoryRangeBAR5, 0x8008, &grbm2);
        ReadBAR32(pci, kPCIMemoryRangeBAR5, 0x0e50, &srbm);

        if (!settled)
            result = kIOReturnTimeout;
        else if ((commandStatusAfter & 0x4) == 0)
            result = kIOReturnIOError;

        if (arguments->scalarOutput && arguments->scalarOutputCount >= 12) {
            arguments->scalarOutput[0] = commandStatusBefore;
            arguments->scalarOutput[1] = commandStatusAfter;
            arguments->scalarOutput[2] = memsize;
            arguments->scalarOutput[3] = grbm;
            arguments->scalarOutput[4] = grbm2;
            arguments->scalarOutput[5] = srbm;
            arguments->scalarOutput[6] = polls;
            arguments->scalarOutput[7] = settled;
            arguments->scalarOutput[8] = resetReadback;
            arguments->scalarOutput[9] = commandBefore;
            arguments->scalarOutput[10] = commandAfterClear;
            arguments->scalarOutput[11] = result;
        }

        dlog("reset proof result=0x%x settled=%u polls=%u memsize=0x%08x command before=0x%08x after=0x%08x\n",
             result, settled, polls, memsize, commandStatusBefore, commandStatusAfter);
        return result;
    }

    case kDmaAlloc: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;
        uint64_t size = arguments->scalarInput[0];
        kern_return_t kr = driver->AllocPersistentDMA(pci, size);
        if (kr != kIOReturnSuccess)
            return kr;

        uint64_t outSize = 0, cpuAddr = 0, flags = 0;
        uint32_t segCount = 0;
        IOAddressSegment segs[4] = {};
        driver->GetPersistentDMAInfo(&outSize, &cpuAddr, &flags, &segCount, segs, 4);
        if (arguments->scalarOutput && arguments->scalarOutputCount >= 12) {
            arguments->scalarOutput[0] = outSize;
            arguments->scalarOutput[1] = cpuAddr;
            arguments->scalarOutput[2] = flags;
            arguments->scalarOutput[3] = segCount;
            for (uint32_t i = 0; i < 4; i++) {
                arguments->scalarOutput[4 + i * 2] = segs[i].address;
                arguments->scalarOutput[5 + i * 2] = segs[i].length;
            }
        }
        return kIOReturnSuccess;
    }

    case kDmaInfo: {
        uint64_t outSize = 0, cpuAddr = 0, flags = 0;
        uint32_t segCount = 0;
        IOAddressSegment segs[4] = {};
        driver->GetPersistentDMAInfo(&outSize, &cpuAddr, &flags, &segCount, segs, 4);
        if (arguments->scalarOutput && arguments->scalarOutputCount >= 12) {
            arguments->scalarOutput[0] = outSize;
            arguments->scalarOutput[1] = cpuAddr;
            arguments->scalarOutput[2] = flags;
            arguments->scalarOutput[3] = segCount;
            for (uint32_t i = 0; i < 4; i++) {
                arguments->scalarOutput[4 + i * 2] = segs[i].address;
                arguments->scalarOutput[5 + i * 2] = segs[i].length;
            }
        }
        return kIOReturnSuccess;
    }

    case kDmaRead32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 1)
            return kIOReturnBadArgument;
        uint32_t val = 0;
        kern_return_t kr = driver->ReadPersistentDMA32(arguments->scalarInput[0], &val);
        if (kr != kIOReturnSuccess)
            return kr;
        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1)
            arguments->scalarOutput[0] = val;
        return kIOReturnSuccess;
    }

    case kDmaWrite32: {
        if (!arguments->scalarInput || arguments->scalarInputCount < 2)
            return kIOReturnBadArgument;
        uint32_t rb = 0;
        kern_return_t kr = driver->WritePersistentDMA32(arguments->scalarInput[0],
                                                        static_cast<uint32_t>(arguments->scalarInput[1]),
                                                        &rb);
        if (kr != kIOReturnSuccess)
            return kr;
        if (arguments->scalarOutput && arguments->scalarOutputCount >= 1)
            arguments->scalarOutput[0] = rb;
        return kIOReturnSuccess;
    }

    case kDmaFree: {
        return driver->FreePersistentDMA();
    }

    default:
        return kIOReturnBadArgument;
    }
}

kern_return_t AMDRX580UserClient::CopyClientMemoryForType_Impl(
    uint64_t              type,
    uint64_t            * options,
    IOMemoryDescriptor ** memory)
{
    if (type != 0 || !memory)
        return kIOReturnBadArgument;

    AMDRX580Driver *driver = OSDynamicCast(AMDRX580Driver, GetProvider());
    if (!driver)
        return kIOReturnNotAttached;

    IOBufferMemoryDescriptor *buf = driver->CopyPersistentDMAMemory();
    if (!buf)
        return kIOReturnNotReady;

    if (options)
        *options = 0;
    *memory = buf;
    return kIOReturnSuccess;
}
