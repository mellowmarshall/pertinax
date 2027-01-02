comma := ,
ROCM_PATH ?= $(shell for d in /opt/rocm /opt/rocm-*; do if [ -f "$$d/include/hip/hip_runtime.h" ]; then echo "$$d"; break; fi; done)
HIPCC ?= $(shell if [ -x "$(ROCM_PATH)/bin/hipcc" ]; then echo "$(ROCM_PATH)/bin/hipcc"; else echo hipcc; fi)
ARCH ?= gfx1030
OUT ?= libettin_hip.so

CXXFLAGS := -O3 -std=c++17 -fPIC -shared --offload-arch=$(ARCH) $(if $(ROCM_PATH),-I$(ROCM_PATH)/include,)
LDFLAGS := $(if $(ROCM_PATH),-L$(ROCM_PATH)/lib -Wl$(comma)-rpath$(comma)$(ROCM_PATH)/lib,) -lrocblas -lamdhip64
SRCS := api.hip encoder_run.hip set_head_run.hip
HDRS := ettin_hip.h engine_state.h encoder_kernels.hip set_head_kernels.hip

all: $(OUT)

$(OUT): $(SRCS) $(HDRS)
	$(HIPCC) $(CXXFLAGS) $(SRCS) -o $(OUT) $(LDFLAGS)

clean:
	rm -f $(OUT)

.PHONY: all clean
