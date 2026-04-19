# run_csim_only.tcl — C simulation only (no synthesis license needed)
set ROOT_DIR [file dirname [file dirname [info script]]]

open_project -reset slam_csim
add_files ${ROOT_DIR}/src/feature_extractor.cpp  -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/descriptor_matcher.cpp -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/pose_estimator.cpp     -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/map_manager.cpp        -cflags "-I${ROOT_DIR}/include"
add_files ${ROOT_DIR}/src/slam_top.cpp           -cflags "-I${ROOT_DIR}/include"
add_files -tb ${ROOT_DIR}/tb/tb_slam.cpp         -cflags "-I${ROOT_DIR}/include"
set_top slam_top
open_solution "solution1"
set_part {xczu9eg-ffvb1156-2-e}
create_clock -period 5ns -name default
csim_design -clean
puts "C simulation done."
