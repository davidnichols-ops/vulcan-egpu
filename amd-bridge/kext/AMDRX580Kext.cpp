//
// AMDRX580Kext.cpp — IOKit kext for AMD RX 580 (Polaris 20) via Thunderbolt
//
// v2: Added BAR2 access, extended config space, VBIOS ROM read, init reg snapshot
//

#include <IOKit/IOLib.h>
#include <IOKit/IOService.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IOUserClient.h>
#include <mach/kmod.h>

// MARK: - AMD Polaris 20 register offsets (BAR0 byte offsets)
#define mmGRBM_STATUS       0x8010
#define mmGRBM_STATUS2      0x8008
#define mmSRBM_STATUS       0x0e50
#define mmMC_SEQ_MISC0      0x2630

// MARK: - User client method selectors
enum {
    kMethodReadMMIO     = 0,
    kMethodWriteMMIO    = 1,
    kMethodReadConfig   = 2,
    kMethodWriteConfig  = 3,
    kMethodGetBar0Info  = 4,
    kMethodReadBAR2     = 5,
    kMethodWriteBAR2    = 6,
    kMethodGetBarInfo   = 7,   // input: barIndex(0,2), output: physAddr, length
    kMethodReadROM      = 8,   // input: offset, output: dword
    kMethodGetInitRegs  = 9,   // output: grbm, srbm, mc_misc0, bar0phys
    kMethodAtomInit     = 10,  // no input, output: result code
    kMethodCount
};

// MARK: - Forward declaration of driver
class AMDRX580Kext;

// MARK: - User Client class (must be fully defined before driver uses it)

class AMDRX580UserClient : public IOUserClient
{
    OSDeclareDefaultStructors(AMDRX580UserClient)

public:
    virtual bool initWithTask(task_t owningTask, void *securityToken,
                              UInt32 type, OSDictionary *props) override;
    virtual bool start(IOService *provider) override;
    virtual IOReturn clientClose(void) override;
    virtual void free(void) override;

    virtual IOReturn externalMethod(uint32_t selector,
                                    IOExternalMethodArguments *args,
                                    IOExternalMethodDispatch *dispatch = nullptr,
                                    OSObject *target = nullptr, void *reference = nullptr) override;

    static IOReturn sReadMMIO(OSObject *target, void *ref,
                              IOExternalMethodArguments *args);
    static IOReturn sWriteMMIO(OSObject *target, void *ref,
                               IOExternalMethodArguments *args);
    static IOReturn sReadConfig(OSObject *target, void *ref,
                                IOExternalMethodArguments *args);
    static IOReturn sWriteConfig(OSObject *target, void *ref,
                                 IOExternalMethodArguments *args);
    static IOReturn sGetBar0Info(OSObject *target, void *ref,
                                 IOExternalMethodArguments *args);
    static IOReturn sReadBAR2(OSObject *target, void *ref,
                              IOExternalMethodArguments *args);
    static IOReturn sWriteBAR2(OSObject *target, void *ref,
                               IOExternalMethodArguments *args);
    static IOReturn sGetBarInfo(OSObject *target, void *ref,
                                IOExternalMethodArguments *args);
    static IOReturn sReadROM(OSObject *target, void *ref,
                             IOExternalMethodArguments *args);
    static IOReturn sGetInitRegs(OSObject *target, void *ref,
                                 IOExternalMethodArguments *args);
    static IOReturn sAtomInit(OSObject *target, void *ref,
                              IOExternalMethodArguments *args);

    AMDRX580Kext *fDriver;
};

OSDefineMetaClassAndStructors(AMDRX580UserClient, IOUserClient)

static const IOExternalMethodDispatch sMethods[kMethodCount] = {
    { (IOExternalMethodAction)&AMDRX580UserClient::sReadMMIO,    1, 0, 1, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sWriteMMIO,   2, 0, 0, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sReadConfig,  1, 0, 1, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sWriteConfig, 2, 0, 0, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sGetBar0Info, 0, 0, 2, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sReadBAR2,    1, 0, 1, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sWriteBAR2,   2, 0, 0, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sGetBarInfo,  1, 0, 2, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sReadROM,     1, 0, 1, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sGetInitRegs, 0, 0, 4, 0 },
    { (IOExternalMethodAction)&AMDRX580UserClient::sAtomInit,   1, 0, 1, 0 },
};

// MARK: - Driver class

class AMDRX580Kext : public IOService
{
    OSDeclareDefaultStructors(AMDRX580Kext)

public:
    virtual bool start(IOService *provider) override;
    virtual void stop(IOService *provider) override;
    virtual IOReturn newUserClient(task_t owningTask, void *securityToken,
                                   UInt32 type, OSDictionary *properties,
                                   IOUserClient **handler) override;

    volatile uint32_t *getBar0Ptr() const { return fBar0Ptr; }
    uint64_t           getBar0Len() const { return fBar0Len; }
    volatile uint32_t *getBar2Ptr() const { return fBar2Ptr; }
    uint64_t           getBar2Len() const { return fBar2Len; }
    IOPCIDevice       *getPCIDevice() const { return fPCIDevice; }
    uint64_t           getBar0Phys() const { return fBar0Map ? fBar0Map->getPhysicalAddress() : 0; }
    uint64_t           getBar2Phys() const { return fBar2Map ? fBar2Map->getPhysicalAddress() : 0; }

    // Init register snapshot (read during start())
    uint32_t           fInitGRBM;
    uint32_t           fInitSRBM;
    uint32_t           fInitMCMisc0;

    // ROM reading
    IOMemoryMap       *mapROM();
    void               unmapROM(IOMemoryMap *map);

private:
    IOPCIDevice       *fPCIDevice;
    IOMemoryMap       *fBar0Map;
    volatile uint32_t *fBar0Ptr;
    uint64_t           fBar0Len;
    IOMemoryMap       *fBar2Map;
    volatile uint32_t *fBar2Ptr;
    uint64_t           fBar2Len;
};

OSDefineMetaClassAndStructors(AMDRX580Kext, IOService)

// MARK: - Driver methods

bool AMDRX580Kext::start(IOService *provider)
{
    if (!IOService::start(provider))
        return false;

    fPCIDevice = OSDynamicCast(IOPCIDevice, provider);
    if (!fPCIDevice) {
        IOLog("AMDRX580: provider is not IOPCIDevice\n");
        return false;
    }

    fPCIDevice->setMemoryEnable(true);

    // Map BAR0 (256MB MMIO register space)
    fBar0Map = fPCIDevice->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress0);
    if (!fBar0Map) {
        IOLog("AMDRX580: failed to map BAR0\n");
        return false;
    }
    fBar0Len = fBar0Map->getLength();
    fBar0Ptr = (volatile uint32_t *)fBar0Map->getVirtualAddress();

    // Map BAR2 (2MB doorbell space)
    fBar2Map = fPCIDevice->mapDeviceMemoryWithRegister(kIOPCIConfigBaseAddress2);
    fBar2Ptr = nullptr;
    fBar2Len = 0;
    if (fBar2Map) {
        fBar2Len = fBar2Map->getLength();
        fBar2Ptr = (volatile uint32_t *)fBar2Map->getVirtualAddress();
        IOLog("AMDRX580: BAR2 mapped phys=0x%llx len=%lluMB virt=%p\n",
              fBar2Map->getPhysicalAddress(), fBar2Len / (1024 * 1024), fBar2Ptr);
    } else {
        IOLog("AMDRX580: BAR2 mapping failed (non-fatal)\n");
    }

    IOLog("AMDRX580: BAR0 mapped phys=0x%llx len=%lluMB virt=%p\n",
          fBar0Map->getPhysicalAddress(), fBar0Len / (1024 * 1024), fBar0Ptr);

    // Read key registers during start() and store for later retrieval
    volatile uint8_t *bar8 = (volatile uint8_t *)fBar0Ptr;
    fInitGRBM    = *(volatile uint32_t *)(bar8 + mmGRBM_STATUS);
    fInitSRBM    = *(volatile uint32_t *)(bar8 + mmSRBM_STATUS);
    fInitMCMisc0 = *(volatile uint32_t *)(bar8 + mmMC_SEQ_MISC0);

    IOLog("AMDRX580: GRBM_STATUS  = 0x%08x\n", fInitGRBM);
    IOLog("AMDRX580: SRBM_STATUS  = 0x%08x\n", fInitSRBM);
    IOLog("AMDRX580: MC_SEQ_MISC0 = 0x%08x\n", fInitMCMisc0);

    if (fInitMCMisc0 == 0xFFFFFFFF) {
        IOLog("AMDRX580: GPU in D3 (powered down) — reads return 0xFFFFFFFF\n");
    } else if (fInitMCMisc0 == 0x00000000) {
        IOLog("AMDRX580: GPU registers read 0 — core not initialized (VBIOS POST not run)\n");
        IOLog("AMDRX580: PCIe link is up but GPU internal clocks/power domains are off\n");
        IOLog("AMDRX580: Need SMU firmware init or VBIOS emulation to bring GPU online\n");
    } else {
        IOLog("AMDRX580: GPU registers readable! Memory type = 0x%x\n",
              (fInitMCMisc0 >> 28) & 0xF);
    }

    registerService();
    IOLog("AMDRX580: driver started successfully\n");
    return true;
}

void AMDRX580Kext::stop(IOService *provider)
{
    IOLog("AMDRX580: stopping\n");
    if (fBar2Map) {
        fBar2Map->release();
        fBar2Map = nullptr;
    }
    if (fBar0Map) {
        fBar0Map->release();
        fBar0Map = nullptr;
    }
    fBar0Ptr = nullptr;
    fBar2Ptr = nullptr;
    IOService::stop(provider);
}

IOMemoryMap *AMDRX580Kext::mapROM()
{
    // Enable ROM BAR (bit 0 of config offset 0x30)
    uint32_t romBar = fPCIDevice->configRead32(0x30);
    fPCIDevice->configWrite32(0x30, romBar | 1);

    // Map the ROM using the expansion ROM register
    IOMemoryMap *romMap = fPCIDevice->mapDeviceMemoryWithRegister(kIOPCIConfigExpansionROMBase);
    return romMap;
}

void AMDRX580Kext::unmapROM(IOMemoryMap *map)
{
    if (map) {
        map->release();
    }
    // Disable ROM BAR
    uint32_t romBar = fPCIDevice->configRead32(0x30);
    fPCIDevice->configWrite32(0x30, romBar & ~1u);
}

IOReturn AMDRX580Kext::newUserClient(task_t owningTask, void *securityToken,
                                     UInt32 type, OSDictionary *properties,
                                     IOUserClient **handler)
{
    IOLog("AMDRX580: newUserClient request\n");

    IOUserClient *client = OSTypeAlloc(AMDRX580UserClient);
    if (!client)
        return kIOReturnNoMemory;

    if (!client->initWithTask(owningTask, securityToken, type, properties)) {
        client->release();
        return kIOReturnBadArgument;
    }

    if (!client->attach(this)) {
        client->release();
        return kIOReturnUnsupported;
    }

    if (!client->start(this)) {
        client->detach(this);
        client->release();
        return kIOReturnUnsupported;
    }

    *handler = client;
    return kIOReturnSuccess;
}

// MARK: - User Client methods

bool AMDRX580UserClient::initWithTask(task_t owningTask, void *securityToken,
                                      UInt32 type, OSDictionary *props)
{
    if (!IOUserClient::initWithTask(owningTask, securityToken, type, props))
        return false;
    fDriver = nullptr;
    return true;
}

bool AMDRX580UserClient::start(IOService *provider)
{
    if (!IOUserClient::start(provider))
        return false;

    fDriver = OSDynamicCast(AMDRX580Kext, provider);
    if (!fDriver) {
        IOLog("AMDRX580: user client: provider is not AMDRX580Kext\n");
        return false;
    }

    IOLog("AMDRX580: user client started\n");
    return true;
}

IOReturn AMDRX580UserClient::clientClose(void)
{
    IOLog("AMDRX580: user client closing\n");
    fDriver = nullptr;
    terminate();
    return kIOReturnSuccess;
}

void AMDRX580UserClient::free(void)
{
    IOUserClient::free();
}

IOReturn AMDRX580UserClient::externalMethod(uint32_t selector,
                                            IOExternalMethodArguments *args,
                                            IOExternalMethodDispatch *dispatch,
                                            OSObject *target, void *reference)
{
    if (selector >= kMethodCount)
        return kIOReturnBadArgument;

    const IOExternalMethodDispatch *method = &sMethods[selector];
    return IOUserClient::externalMethod(selector, args,
                                        (IOExternalMethodDispatch *)method,
                                        this, nullptr);
}

IOReturn AMDRX580UserClient::sReadMMIO(OSObject *target, void *,
                                       IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint64_t offset = args->scalarInput[0];
    volatile uint32_t *bar = uc->fDriver->getBar0Ptr();
    uint64_t barLen = uc->fDriver->getBar0Len();

    if (!bar || (offset & 0x3) != 0 || offset + 4 > barLen)
        return kIOReturnBadArgument;

    uint32_t value = *(volatile uint32_t *)((uintptr_t)bar + offset);
    args->scalarOutput[0] = value;
    args->scalarOutputCount = 1;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sWriteMMIO(OSObject *target, void *,
                                        IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint64_t offset = args->scalarInput[0];
    uint32_t value  = (uint32_t)args->scalarInput[1];
    volatile uint32_t *bar = uc->fDriver->getBar0Ptr();
    uint64_t barLen = uc->fDriver->getBar0Len();

    if (!bar || (offset & 0x3) != 0 || offset + 4 > barLen)
        return kIOReturnBadArgument;

    *(volatile uint32_t *)((uintptr_t)bar + offset) = value;
    __sync_synchronize();

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sReadBAR2(OSObject *target, void *,
                                       IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint64_t offset = args->scalarInput[0];
    volatile uint32_t *bar = uc->fDriver->getBar2Ptr();
    uint64_t barLen = uc->fDriver->getBar2Len();

    if (!bar || (offset & 0x3) != 0 || offset + 4 > barLen)
        return kIOReturnBadArgument;

    uint32_t value = *(volatile uint32_t *)((uintptr_t)bar + offset);
    args->scalarOutput[0] = value;
    args->scalarOutputCount = 1;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sWriteBAR2(OSObject *target, void *,
                                        IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint64_t offset = args->scalarInput[0];
    uint32_t value  = (uint32_t)args->scalarInput[1];
    volatile uint32_t *bar = uc->fDriver->getBar2Ptr();
    uint64_t barLen = uc->fDriver->getBar2Len();

    if (!bar || (offset & 0x3) != 0 || offset + 4 > barLen)
        return kIOReturnBadArgument;

    *(volatile uint32_t *)((uintptr_t)bar + offset) = value;
    __sync_synchronize();

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sReadConfig(OSObject *target, void *,
                                         IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint32_t offset = (uint32_t)args->scalarInput[0];
    IOPCIDevice *pci = uc->fDriver->getPCIDevice();

    // Allow extended config space (up to 0xFFF for PCIe)
    if (offset > 0xFFF || (offset & 0x3) != 0)
        return kIOReturnBadArgument;

    uint32_t value = pci->configRead32(offset);
    args->scalarOutput[0] = value;
    args->scalarOutputCount = 1;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sWriteConfig(OSObject *target, void *,
                                          IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint32_t offset = (uint32_t)args->scalarInput[0];
    uint32_t value  = (uint32_t)args->scalarInput[1];
    IOPCIDevice *pci = uc->fDriver->getPCIDevice();

    // Allow extended config space for writes too
    if (offset > 0xFFF || (offset & 0x3) != 0)
        return kIOReturnBadArgument;

    pci->configWrite32(offset, value);
    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sGetBar0Info(OSObject *target, void *,
                                          IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    args->scalarOutput[0] = uc->fDriver->getBar0Phys();
    args->scalarOutput[1] = uc->fDriver->getBar0Len();
    args->scalarOutputCount = 2;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sGetBarInfo(OSObject *target, void *,
                                         IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint32_t barIndex = (uint32_t)args->scalarInput[0];

    if (barIndex == 0) {
        args->scalarOutput[0] = uc->fDriver->getBar0Phys();
        args->scalarOutput[1] = uc->fDriver->getBar0Len();
    } else if (barIndex == 2) {
        args->scalarOutput[0] = uc->fDriver->getBar2Phys();
        args->scalarOutput[1] = uc->fDriver->getBar2Len();
    } else {
        return kIOReturnBadArgument;
    }
    args->scalarOutputCount = 2;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sReadROM(OSObject *target, void *,
                                      IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    uint64_t offset = args->scalarInput[0];
    if (offset > 0x20000 || (offset & 0x3) != 0)
        return kIOReturnBadArgument;

    // Enable ROM BAR, map, read, unmap, disable
    IOPCIDevice *pci = uc->fDriver->getPCIDevice();
    uint32_t romBar = pci->configRead32(0x30);
    pci->configWrite32(0x30, romBar | 1);  // Enable ROM

    IOMemoryMap *romMap = pci->mapDeviceMemoryWithRegister(kIOPCIConfigExpansionROMBase);
    if (!romMap) {
        pci->configWrite32(0x30, romBar & ~1u);
        return kIOReturnNoMemory;
    }

    volatile uint32_t *romPtr = (volatile uint32_t *)romMap->getVirtualAddress();
    uint32_t value = *(volatile uint32_t *)((uintptr_t)romPtr + offset);

    romMap->release();
    pci->configWrite32(0x30, romBar & ~1u);  // Disable ROM

    args->scalarOutput[0] = value;
    args->scalarOutputCount = 1;

    return kIOReturnSuccess;
}

IOReturn AMDRX580UserClient::sGetInitRegs(OSObject *target, void *,
                                          IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    args->scalarOutput[0] = uc->fDriver->fInitGRBM;
    args->scalarOutput[1] = uc->fDriver->fInitSRBM;
    args->scalarOutput[2] = uc->fDriver->fInitMCMisc0;
    args->scalarOutput[3] = uc->fDriver->getBar0Phys();
    args->scalarOutputCount = 4;

    return kIOReturnSuccess;
}

// MARK: - ATOM BIOS interpreter integration

// Forward declarations from atom-interpreter.c (compiled as C++ in same kext)
typedef struct {
    void (*reg_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*reg_read)(void *ctx, uint32_t reg);
    void (*mc_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*mc_read)(void *ctx, uint32_t reg);
    void (*pll_write)(void *ctx, uint32_t reg, uint32_t val);
    uint32_t (*pll_read)(void *ctx, uint32_t reg);
} atom_card_info;

struct atom_context;

extern atom_context *atom_parse(atom_card_info *card, void *card_ctx,
                                const uint8_t *bios, uint32_t bios_size);
extern void atom_destroy(atom_context *ctx);
extern void atom_set_dry_run(atom_context *ctx, int flag);
extern int atom_asic_init(atom_context *ctx);

// ATOM card_info callbacks — these write/read BAR0 MMIO
struct AtomCallbackCtx {
    volatile uint32_t *bar0;
    uint64_t bar0Len;
    IOPCIDevice *pci;
};

static void atom_reg_write(void *ctx, uint32_t reg, uint32_t val)
{
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0) return;

    /* AMD GPU MMIO registers are 32-bit and must be 4-byte aligned.
     * The ATOM interpreter's atom_put_dst already does read-modify-write
     * at the bytecode level, so val is the full dword with the new
     * byte/word already merged in. We just need to write to the
     * aligned address. On x86, unaligned MMIO works; on ARM64 it
     * causes a bus fault, so we must align. */
    uint32_t aligned_reg = reg & ~3u;

    if (aligned_reg + 4 > ac->bar0Len) {
        IOLog("AMDRX580: reg_write out of bounds 0x%X\n", reg);
        return;
    }

    *(volatile uint32_t *)((uintptr_t)ac->bar0 + aligned_reg) = val;
    __sync_synchronize();
}

static uint32_t atom_reg_read(void *ctx, uint32_t reg)
{
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0) return 0;

    /* AMD GPU MMIO registers are 32-bit and must be 4-byte aligned.
     * The ATOM interpreter's atom_get_src_int handles masking/shifting
     * to extract the correct byte/word from the dword value. We just
     * need to read from the aligned address and return the full dword. */
    uint32_t aligned_reg = reg & ~3u;

    if (aligned_reg + 4 > ac->bar0Len) {
        IOLog("AMDRX580: reg_read out of bounds 0x%X\n", reg);
        return 0;
    }

    return *(volatile uint32_t *)((uintptr_t)ac->bar0 + aligned_reg);
}

// MC register access via MM_INDEX/MM_DATA (indirect access)
static void atom_mc_write(void *ctx, uint32_t reg, uint32_t val)
{
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0 || 0x0008 > ac->bar0Len) return;
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0000) = reg; // MM_INDEX
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0004) = val; // MM_DATA
    __sync_synchronize();
}

static uint32_t atom_mc_read(void *ctx, uint32_t reg)
{
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0 || 0x0008 > ac->bar0Len) return 0;
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0000) = reg; // MM_INDEX
    __sync_synchronize();
    return *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0004); // MM_DATA
}

// PLL register access via PLL_INDEX/PLL_DATA (indirect)
static void atom_pll_write(void *ctx, uint32_t reg, uint32_t val)
{
    // On Polaris, PLL access is via SMC indirect registers
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0 || 0x0258 > ac->bar0Len) return;
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0250) = reg; // SMC_MESSAGE_0
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0254) = val; // SMC_RESP_0
    __sync_synchronize();
}

static uint32_t atom_pll_read(void *ctx, uint32_t reg)
{
    AtomCallbackCtx *ac = (AtomCallbackCtx *)ctx;
    if (!ac->bar0 || 0x0258 > ac->bar0Len) return 0;
    *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0250) = reg;
    __sync_synchronize();
    return *(volatile uint32_t *)((uintptr_t)ac->bar0 + 0x0254);
}

IOReturn AMDRX580UserClient::sAtomInit(OSObject *target, void *,
                                        IOExternalMethodArguments *args)
{
    AMDRX580UserClient *uc = OSDynamicCast(AMDRX580UserClient, target);
    if (!uc || !uc->fDriver)
        return kIOReturnNotAttached;

    AMDRX580Kext *drv = uc->fDriver;
    volatile uint32_t *bar0 = drv->getBar0Ptr();
    uint64_t bar0Len = drv->getBar0Len();
    IOPCIDevice *pci = drv->getPCIDevice();

    /* dry_run flag: scalarInput[0] != 0 means trace only, no MMIO writes */
    uint64_t dryRun = 0;
    if (args->scalarInputCount > 0)
        dryRun = args->scalarInput[0];

    if (!pci) {
        IOLog("AMDRX580: ATOM init — PCI not available\n");
        return kIOReturnNotReady;
    }

    if (dryRun)
        IOLog("AMDRX580: ATOM init — DRY-RUN mode (no MMIO writes)\n");
    else
        IOLog("AMDRX580: ATOM init — LIVE mode\n");

    if (!bar0 && !dryRun) {
        IOLog("AMDRX580: ATOM init — BAR0 not available for live mode\n");
        return kIOReturnNotReady;
    }

    // Read VBIOS ROM into buffer
    IOLog("AMDRX580: ATOM init — reading VBIOS ROM\n");

    // Enable ROM BAR
    uint32_t romBar = pci->configRead32(0x30);
    pci->configWrite32(0x30, romBar | 1);

    IOMemoryMap *romMap = pci->mapDeviceMemoryWithRegister(kIOPCIConfigExpansionROMBase);
    if (!romMap) {
        IOLog("AMDRX580: ATOM init — failed to map ROM\n");
        pci->configWrite32(0x30, romBar & ~1u);
        return kIOReturnNoMemory;
    }

    volatile uint8_t *romPtr = (volatile uint8_t *)romMap->getVirtualAddress();
    uint64_t romLen = romMap->getLength();

    // Determine actual ROM size from header
    // ROM size indicator at offset 2: size = (byte + 1) * 512
    uint8_t romSizeIndicator = romPtr[2];
    uint32_t actualRomSize = (romSizeIndicator + 1) * 512;
    if (actualRomSize > romLen) actualRomSize = (uint32_t)romLen;
    if (actualRomSize > 0x20000) actualRomSize = 0x20000; // cap at 128KB

    IOLog("AMDRX580: ROM size = %u bytes (indicator=0x%02X)\n", actualRomSize, romSizeIndicator);

    // Copy ROM to kernel buffer
    uint8_t *bios = (uint8_t *)IOMalloc(actualRomSize);
    if (!bios) {
        romMap->release();
        pci->configWrite32(0x30, romBar & ~1u);
        return kIOReturnNoMemory;
    }

    for (uint32_t i = 0; i < actualRomSize; i++)
        bios[i] = romPtr[i];

    romMap->release();
    pci->configWrite32(0x30, romBar & ~1u);

    // Verify ROM signature
    if (bios[0] != 0x55 || bios[1] != 0xAA) {
        IOLog("AMDRX580: ATOM init — bad ROM signature 0x%02X%02X\n", bios[1], bios[0]);
        IOFree(bios, actualRomSize);
        return kIOReturnBadArgument;
    }

    // Set up ATOM card_info callbacks
    AtomCallbackCtx acbCtx;
    acbCtx.bar0 = bar0;
    acbCtx.bar0Len = bar0Len;
    acbCtx.pci = pci;

    atom_card_info card;
    card.reg_write = atom_reg_write;
    card.reg_read = atom_reg_read;
    card.mc_write = atom_mc_write;
    card.mc_read = atom_mc_read;
    card.pll_write = atom_pll_write;
    card.pll_read = atom_pll_read;

    // Parse ATOM BIOS
    atom_context *actx = atom_parse(&card, &acbCtx, bios, actualRomSize);
    if (!actx) {
        IOLog("AMDRX580: ATOM init — parse failed\n");
        IOFree(bios, actualRomSize);
        return kIOReturnBadArgument;
    }

    // Set dry-run mode
    atom_set_dry_run(actx, dryRun ? 1 : 0);

    // Execute ASIC init
    int result = atom_asic_init(actx);

    // Clean up
    atom_destroy(actx);
    IOFree(bios, actualRomSize);

    // Check if GPU is now alive (only in live mode, and guard BAR0 access)
    if (!dryRun && bar0 && bar0Len >= 0x2640) {
        volatile uint8_t *bar8 = (volatile uint8_t *)bar0;
        if (mmGRBM_STATUS + 4 <= bar0Len && mmMC_SEQ_MISC0 + 4 <= bar0Len) {
            uint32_t grbm = *(volatile uint32_t *)(bar8 + mmGRBM_STATUS);
            uint32_t mcMisc0 = *(volatile uint32_t *)(bar8 + mmMC_SEQ_MISC0);
            IOLog("AMDRX580: After ATOM init — GRBM=0x%08X MC_SEQ_MISC0=0x%08X\n",
                  grbm, mcMisc0);
        }
    }

    args->scalarOutput[0] = (uint32_t)result;
    args->scalarOutputCount = 1;

    return kIOReturnSuccess;
}

// Module start/stop functions required for kmod_info
static kern_return_t AMDRX580Kext_module_start(struct kmod_info *ki, void *data)
{
    return KERN_SUCCESS;
}

static kern_return_t AMDRX580Kext_module_stop(struct kmod_info *ki, void *data)
{
    return KERN_SUCCESS;
}

KMOD_DECL(AMDRX580Kext, "1.0.0")
