# AMD Polaris 20 (RX 580) — amdgpu Init Sequence Reference

## Register Tables (BAR0 byte offsets)

### GRBM
| Symbol | Byte Offset | Purpose |
|---|---|---|
| mmGRBM_STATUS | 0x8010 | Global GPU status |
| mmGRBM_STATUS2 | 0x8008 | Global status 2 |
| mmGRBM_SOFT_RESET | 0x8020 | Soft reset |
| mmGRBM_GFX_INDEX | 0x30800 | SE/SH instance selector |

### SRBM
| Symbol | Byte Offset | Purpose |
|---|---|---|
| mmSRBM_GFX_CNTL | 0x0E44 | Queue selector |
| mmSRBM_STATUS | 0x0E50 | Status |
| mmSRBM_SOFT_RESET | 0x0E60 | Soft reset |

### GMC (Memory Controller)
| Symbol | Byte Offset | Purpose |
|---|---|---|
| mmMC_VM_FB_LOCATION | 0x2024 | Framebuffer location |
| mmMC_SEQ_MISC0 | 0x2630 | Memory info |
| mmVM_L2_CNTL | 0x1400 | VM L2 cache |

### SMU
| Symbol | Byte Offset | Purpose |
|---|---|---|
| mmSMC_IND_INDEX_11 | 0x06B0 | SMC indirect index |
| mmSMC_IND_DATA_11 | 0x06B4 | SMC indirect data |
| mmSMC_MESSAGE_0 | 0x0250 | SMU message |
| mmSMC_RESP_0 | 0x0254 | SMU response |

### Compute Queue
| Symbol | Byte Offset | Purpose |
|---|---|---|
| mmCP_HQD_ACTIVE | 0xC91C | Queue active |
| mmCP_HQD_PQ_BASE | 0xC934 | Ring base |
| mmCP_HQD_PQ_WPTR | 0xC954 | Write pointer |
| mmCP_HQD_PQ_DOORBELL_CONTROL | 0xC950 | Doorbell enable |
| mmCP_MEC_DOORBELL_RANGE_LOWER | 0xC170 | Doorbell range low |
| mmCP_MEC_DOORBELL_RANGE_UPPER | 0xC174 | Doorbell range high |

## Init Order
1. PCIe/VBIOS POST
2. VI early init (straps)
3. GMC: golden regs, MC program, load ellesmere_mc.bin, GART
4. IH interrupts
5. SMU: reset, upload polaris10_smc.bin, start, wait for DONE/PASS
6. GFX: golden regs, load CE/PFP/ME/MEC/RLC, setup compute queues
7. GART/VM page tables
8. SDMA, DPM

## Firmware (from /lib/firmware/amdgpu/)
polaris10_{ce,pfp,me,mec,mec_2,rlc,smc,k_smc,k2_smc}.bin, ellesmere_mc.bin

## AQL Packet (64 bytes)
HSA_PACKET_TYPE_KERNEL_DISPATCH=2, doorbell=BAR2+index*4, MEC range 0x000-0x05C
