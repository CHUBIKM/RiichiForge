cmake_minimum_required(VERSION 3.20)

project(RiichiForge VERSION 0.5.0 LANGUAGES CXX)

option(RIICHI_ENABLE_SANITIZERS "Instrument the engine and consumers with address and undefined behavior sanitizers" OFF)
option(RIICHI_BUILD_PYTHON "Build optional pybind11 NumPy bindings" OFF)

find_package(Threads REQUIRED)

add_library(riichi_sanitizers INTERFACE)
if(RIICHI_ENABLE_SANITIZERS)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang|GNU")
        message(FATAL_ERROR "RIICHI_ENABLE_SANITIZERS requires Clang or GCC")
    endif()
    target_compile_options(riichi_sanitizers INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(riichi_sanitizers INTERFACE -fsanitize=address,undefined)
endif()

add_library(riichi_engine
    src/game.cpp
    src/hand.cpp
    src/linear_policy.cpp
    src/match.cpp
    src/observation.cpp
    src/rules.cpp
    src/scoring.cpp
    src/tile.cpp
    src/wall.cpp
)

add_library(RiichiForge::engine ALIAS riichi_engine)

target_include_directories(riichi_engine
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(riichi_engine PUBLIC cxx_std_20)
set_target_properties(riichi_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(riichi_engine PUBLIC riichi_sanitizers)

target_compile_options(riichi_engine PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
)

enable_testing()

add_executable(riichi_tests
    tests/test_game.cpp
    tests/test_hand.cpp
    tests/test_linear_policy.cpp
    tests/test_mahjax.cpp
    tests/test_match.cpp
    tests/test_main.cpp
    tests/test_observation.cpp
    tests/test_reference_oracle.cpp
    tests/test_scoring.cpp
    tests/test_tile_rules_wall.cpp
)

target_link_libraries(riichi_tests PRIVATE riichi_engine Threads::Threads)
target_compile_features(riichi_tests PRIVATE cxx_std_20)
target_compile_options(riichi_tests PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
)

add_test(NAME riichi_tests COMMAND riichi_tests)

if(RIICHI_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(mahjong_core bindings/python.cpp)
    target_link_libraries(mahjong_core PRIVATE riichi_engine)
    target_include_directories(mahjong_core PRIVATE python/mahjong/rl)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(mahjong_core PRIVATE OpenMP::OpenMP_CXX)
    endif()
    pybind11_add_module(mahjong_training bindings/training.cpp)
    target_link_libraries(mahjong_training PRIVATE riichi_engine)
    pybind11_add_module(mahjong_linear bindings/linear.cpp)
    target_link_libraries(mahjong_linear PRIVATE riichi_engine Threads::Threads)
    install(TARGETS mahjong_core mahjong_training mahjong_linear LIBRARY DESTINATION .)
endif()

add_executable(riichi_bench bench/rollout_bench.cpp)
target_link_libraries(riichi_bench PRIVATE riichi_engine Threads::Threads)
target_compile_features(riichi_bench PRIVATE cxx_std_20)
target_compile_options(riichi_bench PRIVATE
    $<$<CXX_COMPILER_ID:AppleClang,Clang,GNU>:-Wall -Wextra -Wpedantic -Wconversion -Wshadow>
)

# The CUDA environment uses NVRTC to compile the same rules as the host.
if(RIICHI_BUILD_PYTHON)
    install(DIRECTORY include/riichi DESTINATION mahjong/rl/device/include
            FILES_MATCHING PATTERN "*.hpp" PATTERN "linear_policy.hpp" EXCLUDE)
    install(FILES src/game.cpp src/hand.cpp src/match.cpp src/observation.cpp
            src/rules.cpp src/scoring.cpp src/tile.cpp src/wall.cpp
            DESTINATION mahjong/rl/device/src)
endif()
