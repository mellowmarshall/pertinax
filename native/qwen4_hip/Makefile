HIPCC ?= hipcc
ARCH ?= gfx1030
ROCM_PATH ?= /opt/rocm
TARGET := libqwen4_hip.so

HIPFLAGS := -O3 -std=c++17 -fPIC -shared --offload-arch=$(ARCH) -I$(ROCM_PATH)/include
LDFLAGS := -L$(ROCM_PATH)/lib -Wl,-rpath,$(ROCM_PATH)/lib -lamdhip64

SRCS := api.hip state_ops.hip forward_run.hip mtp_run.hip
HDRS := qwen4_hip.h engine_state.h validate.h quant_dot.hip quant_dot_m.hip gemv_kernels.hip hc_kernels.hip moe_kernels.hip attn_gdn_kernels.hip gemv_launch.h

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(HIPCC) $(HIPFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)
