# Vulcan — Bare-Metal AMD Polaris (GCN3 / gfx803) Compute & LLM Runtime for Apple Silicon
#
# Common targets:
#   make tools           Compile & codesign all C userspace tools and LLM engines
#   make examples        Compile & codesign libvulcan examples (examples/hello-gcn3)
#   make firmware        Download & SHA-256 verify official Polaris 10 microcode blobs
#   make firmware-check  Offline SHA-256 verification of local firmware blobs
#   make unlock          Bring up RX 470/570/580 & unlock factory clocks (1126/1750 MHz)
#   make verify          Run libvulcan hello-gcn3 SAXPY proof + GDDR5 bandwidth check
#   make chat            Launch Vulcan Studio web UI & OpenAI API (http://127.0.0.1:8765)
#   make bench           Reproduce full clock-scaling & CPU-vs-GPU experiment
#   make audit           Check repo hygiene (zero personal paths, firmware hashes, syntax)
#   make clean           Remove compiled C binaries

CC            := clang
CFLAGS        := -O3 -Wall -Wextra -Wno-unused-function
FRAMEWORKS    := -framework IOKit -framework CoreFoundation -lm
ENTITLEMENTS  := amd-bridge/host/VulcanAMDBridge.entitlements.plist
SIGN_IDENTITY ?= -
SIGN          := codesign --force --sign "$(SIGN_IDENTITY)" --entitlements $(ENTITLEMENTS)
ENGINE        ?= llama31
MODEL         ?=

TOOLS_DIR    := amd-bridge/tools
TOOLS        := \
	$(TOOLS_DIR)/dump-rom \
	$(TOOLS_DIR)/atom-hw \
	$(TOOLS_DIR)/atom-cmd \
	$(TOOLS_DIR)/vulcan-bw \
	$(TOOLS_DIR)/vulcan-llama \
	$(TOOLS_DIR)/vulcan-qwen \
	$(TOOLS_DIR)/vulcan-mistral

EXAMPLES     := examples/hello-gcn3

.PHONY: all tools examples firmware firmware-check unlock verify chat bench audit clean help

all: tools examples

help:
	@sed -n '3,13p' Makefile

tools: $(TOOLS)

examples: $(EXAMPLES)

$(TOOLS_DIR)/dump-rom: $(TOOLS_DIR)/dump-rom.c $(TOOLS_DIR)/vulcan-env.h
	$(CC) $(CFLAGS) $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/atom-hw: $(TOOLS_DIR)/atom-hw.c $(TOOLS_DIR)/vulcan-env.h amd-bridge/kext/atom-interpreter.c
	$(CC) -O3 -Wall -I$(TOOLS_DIR)/fake_include $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/atom-cmd: $(TOOLS_DIR)/atom-cmd.c $(TOOLS_DIR)/vulcan-env.h amd-bridge/kext/atom-interpreter.c
	$(CC) -O3 -Wall -I$(TOOLS_DIR)/fake_include $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/vulcan-bw: $(TOOLS_DIR)/vulcan-bw.c $(TOOLS_DIR)/vulcan-qwen-kernels.h $(TOOLS_DIR)/vulcan-env.h
	$(CC) -O3 -Wall -Wno-unused-function $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/vulcan-llama: $(TOOLS_DIR)/vulcan-llama.c $(TOOLS_DIR)/vulcan-env.h
	$(CC) -O3 -Wall $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/vulcan-qwen: $(TOOLS_DIR)/vulcan-qwen.c $(TOOLS_DIR)/vulcan-qwen-kernels.h $(TOOLS_DIR)/vulcan-env.h
	$(CC) -O3 -Wall -pthread $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

$(TOOLS_DIR)/vulcan-mistral: $(TOOLS_DIR)/vulcan-mistral.c $(TOOLS_DIR)/vulcan-mistral-kernels.h $(TOOLS_DIR)/vulcan-env.h
	$(CC) -O3 -Wall -pthread $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

examples/hello-gcn3: examples/hello-gcn3.c include/vulcan.h
	$(CC) $(CFLAGS) -Iinclude $(FRAMEWORKS) -o $@ $<
	@$(SIGN) $@ >/dev/null 2>&1

firmware:
	@chmod +x scripts/fetch-firmware.sh
	@./scripts/fetch-firmware.sh

firmware-check:
	@chmod +x scripts/fetch-firmware.sh
	@./scripts/fetch-firmware.sh --check

unlock: tools
	@./scripts/vulcan-unlock.sh

verify: tools examples
	@./examples/hello-gcn3
	@./$(TOOLS_DIR)/vulcan-bw

chat: tools
	@python3 $(TOOLS_DIR)/vulcan-chat.py --engine $(ENGINE) $(if $(MODEL),--model "$(MODEL)",) --open

bench: tools
	@python3 experiment/run-experiment.py

audit:
	@echo "=== Checking for hardcoded personal paths ==="
	@if grep -rn "/Users/" --exclude=Makefile --exclude-dir=.git --exclude-dir=models --exclude-dir=firmware --exclude-dir=evidence --exclude-dir='*.dext' --exclude-dir='*.app' --exclude-dir=build --exclude-dir=dist --exclude='*.bin' --exclude='*.gguf' --exclude='*.o' --binary-files=without-match . ; then \
		echo "ERROR: Found hardcoded /Users/ path above!" ; exit 1 ; \
	else \
		echo "PASS: Zero hardcoded /Users/ paths in source files." ; \
	fi
	@echo "=== Checking Python syntax ==="
	@python3 -m py_compile $(TOOLS_DIR)/vulcan-chat.py experiment/run-experiment.py amd-bridge/scripts/*.py
	@echo "PASS: All Python scripts compiled cleanly."
	@echo "=== Checking firmware manifest hashes (if present) ==="
	@if [ -f amd-bridge/firmware/amdgpu/polaris10_mc.bin ]; then ./scripts/fetch-firmware.sh --check; else echo "SKIP: firmware not downloaded yet (run make firmware)"; fi

clean:
	rm -f $(TOOLS) $(EXAMPLES) $(TOOLS_DIR)/atom-test
