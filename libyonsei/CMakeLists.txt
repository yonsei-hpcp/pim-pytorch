cmake_minimum_required(VERSION 3.16)
project(yonsei LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PIM_SIM_ROOT ../third_party/pim-sim)

add_library(yonsei SHARED add.cc dram_buf.cc gemv.cc kernel.cc yonsei.cc)

target_include_directories(yonsei
  PUBLIC
  ${PIM_SIM_ROOT}/src
  ${PIM_SIM_ROOT}/lib
  ${PIM_SIM_ROOT}/tools
)

target_link_libraries(yonsei PUBLIC dramsim2 pthread gtest)
target_link_directories(yonsei PUBLIC ${PIM_SIM_ROOT}/libdramsim)

add_executable(gemv_test gemv_test.cc)
target_link_libraries(gemv_test yonsei)

add_executable(yonsei_test yonsei_test.cc)
target_link_libraries(yonsei_test yonsei)

add_executable(add_test add_test.cc)
target_link_libraries(add_test yonsei)

add_executable(mv_add_test mv_add_test.cc)
target_link_libraries(mv_add_test yonsei)
