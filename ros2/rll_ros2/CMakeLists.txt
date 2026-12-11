cmake_minimum_required(VERSION 3.20)
project(rll_ros2 CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rll_interfaces REQUIRED)

# MuJoCo and ONNX Runtime are the very builds the Python side and the vendor C++ rollout use: pass
# -DMUJOCO_DIR=<python wheel's mujoco folder> -DONNXRUNTIME_DIR=<assets/onnxruntime/...> (rll.ros2_workspace does).
if(NOT MUJOCO_DIR)
  message(FATAL_ERROR "set MUJOCO_DIR (folder with include/ and libmujoco.so.*)")
endif()
if(NOT ONNXRUNTIME_DIR)
  message(FATAL_ERROR "set ONNXRUNTIME_DIR (folder with include/ and lib/libonnxruntime.so)")
endif()
# The vendor header sim.h (shared simulation core); the submodule is never edited.
set(VENDOR_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../vendor/teleop-il/cpp")
file(GLOB MUJOCO_LIB "${MUJOCO_DIR}/libmujoco.so.*")
if(NOT MUJOCO_LIB)
  message(FATAL_ERROR "no libmujoco.so.* in ${MUJOCO_DIR}")
endif()

# Same flags as the vendor policy rollout; -ffp-contract=off keeps the arithmetic in the order written.
function(rll_target name)
  target_include_directories(${name} PRIVATE include "${VENDOR_CPP_DIR}" "${MUJOCO_DIR}/include"
                             "${ONNXRUNTIME_DIR}/include")
  target_link_libraries(${name} ${MUJOCO_LIB} "${ONNXRUNTIME_DIR}/lib/libonnxruntime.so")
  set_target_properties(${name} PROPERTIES BUILD_RPATH "${MUJOCO_DIR};${ONNXRUNTIME_DIR}/lib"
                        INSTALL_RPATH "${MUJOCO_DIR};${ONNXRUNTIME_DIR}/lib")
  target_compile_options(${name} PRIVATE -Wall -Wextra -O2 -ffp-contract=off)
endfunction()

# Same command line as the vendor rollout's `infer` and `controller` modes, so the same Python helpers drive both.
add_executable(core_check src/core_check.cc)
rll_target(core_check)
install(TARGETS core_check DESTINATION lib/${PROJECT_NAME})
add_executable(sim_bridge src/sim_bridge.cc)
ament_target_dependencies(sim_bridge rclcpp rll_interfaces)
rll_target(sim_bridge)
add_executable(policy_node src/policy_node.cc)
ament_target_dependencies(policy_node rclcpp rll_interfaces)
rll_target(policy_node)
install(TARGETS sim_bridge policy_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/bag_replay_node.py DESTINATION lib/${PROJECT_NAME} RENAME bag_replay_node)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})
ament_package()
