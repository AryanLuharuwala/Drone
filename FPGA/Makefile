# FPGA SLAM — Software simulation Makefile
# Build and run testbench WITHOUT Vitis HLS (uses stub HLS types)
#
# Usage:
#   make sim       — compile + run C testbench
#   make hls       — run Vitis HLS synthesis (requires vitis_hls in PATH)
#   make clean

CXX      := g++
CXXFLAGS := -O2 -std=c++17 -I./include -I./include/hls_stub -Wall -Wno-unused-variable

SRCS := src/feature_extractor.cpp \
        src/descriptor_matcher.cpp \
        src/pose_estimator.cpp \
        src/map_manager.cpp \
        src/slam_top.cpp \
        tb/tb_slam.cpp

TARGET := slam_sim

.PHONY: sim hls clean stub

# Build HLS stub headers (thin wrappers so ap_int etc compile with g++)
stub:
	@mkdir -p include/hls_stub
	@python3 scripts/gen_hls_stubs.py

sim: stub
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) -lm
	./$(TARGET)

hls:
	vitis_hls -f scripts/run_hls.tcl

csim:
	vitis_hls -f scripts/run_csim_only.tcl

clean:
	rm -rf $(TARGET) slam_csim slam_fpga include/hls_stub
