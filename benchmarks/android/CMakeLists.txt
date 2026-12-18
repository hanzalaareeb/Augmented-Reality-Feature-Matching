cmake_minimum_required(VERSION 3.22)
project(tracker_bench LANGUAGES CXX)
if(NOT ANDROID OR NOT EXISTS "${OPENCV_AAR}/prefab/modules/opencv_java5/include")
    message(FATAL_ERROR "Use the Android NDK toolchain and set OPENCV_AAR to the extracted OpenCV 5.1.0 AAR")
endif()
add_library(opencv SHARED IMPORTED)
set_target_properties(opencv PROPERTIES
    IMPORTED_LOCATION "${OPENCV_AAR}/jni/${ANDROID_ABI}/libopencv_java5.so"
    INTERFACE_INCLUDE_DIRECTORIES "${OPENCV_AAR}/prefab/modules/opencv_java5/include")
add_executable(tracker_bench tracker_bench.cpp)
target_compile_features(tracker_bench PRIVATE cxx_std_17)
target_link_libraries(tracker_bench PRIVATE opencv)
add_executable(character_bench character_bench.cpp)
target_compile_features(character_bench PRIVATE cxx_std_17)
target_link_libraries(character_bench PRIVATE opencv)

foreach(target IN ITEMS tracker_bench character_bench)
    target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../native")
endforeach()
