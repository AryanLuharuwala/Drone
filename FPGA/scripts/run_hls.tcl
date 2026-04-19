# run_hls.tcl
# -----------
# Vitis HLS project setup and synthesis script.
# Usage: vitis_hls -f scripts/run_hls.tcl
#
# Targets: Zynq UltraScale+ ZU9EG (e.g. ZCU102 eval board)
#          Swap part/clock for your board.

set PROJ_NAME  "slam_fpga"
set PART       "xczu9eg-ffvb1156-2-e"   ;# ZCU102
set CLOCK_NS   5                         ;# 200 MHz target
set TOP_FUNC   "slam_top"

set SCRIPT_DIR [file dirname [info script]]
set ROOT_DIR   [file dirname $SCRIPT_DIR]

# ---------------------------------------------------------------------------
# Open / create project
# ---------------------------------------------------------------------------
open_project -reset $PROJ_NAME

# ---------------------------------------------------------------------------
# Add source files
# ---------------------------------------------------------------------------
add_files ${ROOT_DIR}/src/feature_extractor.cpp  -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/descriptor_matcher.cpp -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/pose_estimator.cpp     -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/map_manager.cpp        -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/slam_top.cpp           -cflags "-I${ROOT_DIR}/include"

# Testbench
add_files -tb ${ROOT_DIR}/tb/tb_slam.cpp -cflags "-I${ROOT_DIR}/include"

# ---------------------------------------------------------------------------
# Top-level function
# ---------------------------------------------------------------------------
set_top $TOP_FUNC

# ---------------------------------------------------------------------------
# Create solution
# ---------------------------------------------------------------------------
open_solution -reset "solution1"
set_part $PART
create_clock -period ${CLOCK_NS}ns -name default

# ---------------------------------------------------------------------------
# Directives (can also be in #pragma — kept here for visibility)
# ---------------------------------------------------------------------------
# Feature extractor: pipeline the inner loops
set_directive_pipeline "feature_extractor/blur_cols"
set_directive_pipeline "feature_extractor/fast_c"
set_directive_pipeline "feature_extractor/nms_c"
set_directive_pipeline "feature_extractor/desc_loop"

# Matcher: pipeline inner loop; partition train buffer
set_directive_pipeline   "descriptor_matcher/match_outer"
set_directive_array_partition -type cyclic -factor 16 \
    "descriptor_matcher" train_buf

# Pose estimator: unroll Jacobian computation
set_directive_pipeline "pose_estimator/inlier_loop"
set_directive_pipeline "pose_estimator/gn_inliers"

# Map manager
set_directive_pipeline "map_triangulate/tri_loop"
set_directive_pipeline "map_query_visible/vis_loop"

# Top-level dataflow
set_directive_dataflow "slam_top"

# ---------------------------------------------------------------------------
# C simulation
# ---------------------------------------------------------------------------
csim_design -clean

# ---------------------------------------------------------------------------
# C synthesis
# ---------------------------------------------------------------------------
csynth_design

# ---------------------------------------------------------------------------
# RTL Co-simulation (comment out if slow — needs QuestaSim/XSim license)
# ---------------------------------------------------------------------------
# cosim_design -rtl verilog -tool xsim

# ---------------------------------------------------------------------------
# Export as IP (for Vivado block design integration)
# ---------------------------------------------------------------------------
export_design -format ip_catalog -description "FPGA SLAM Pipeline" -vendor "photogammetry" -version "1.0"

puts "\n=== Synthesis complete. IP exported to ${PROJ_NAME}/solution1/impl/ip/ ==="
