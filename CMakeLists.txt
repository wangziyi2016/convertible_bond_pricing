cmake_minimum_required(VERSION 3.18)
project(convertible_bond_pricing)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find CUDA
find_package(CUDA REQUIRED)
enable_language(CUDA)

# CUDA settings
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

# Source files
set(CUDA_SOURCES
    src/calculate_payoff.cu
    src/payoff_kernels.cu
    src/generate_stock_paths.cu
)

set(CPP_SOURCES
    src/tensor.cu
)

# Create executable
add_executable(calculate_payoff ${CUDA_SOURCES} ${CPP_SOURCES})

# CUDA compilation options
set_property(TARGET calculate_payoff PROPERTY CUDA_ARCHITECTURES "native")
set_property(TARGET calculate_payoff PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# Link CUDA libraries
target_link_libraries(calculate_payoff 
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
    ${CUDA_curand_LIBRARY}
)

# Compiler flags
target_compile_options(calculate_payoff PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# Google Test setup
# Try to find installed Google Test first
find_package(GTest QUIET)
if(NOT GTest_FOUND)
    # If not found, download it
    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.14.0
    )
    # For Windows: Prevent overriding the parent project's compiler/linker settings
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)
endif()

# Enable testing
enable_testing()

# Test executable for stock path generation
# Only include generate_stock_paths.cu (not calculate_payoff.cu which has its own main)
add_executable(test_generate_stock_paths 
    test/test_generate_stock_paths.cu 
    src/generate_stock_paths.cu
    ${CPP_SOURCES}
)

# CUDA compilation options for test
set_property(TARGET test_generate_stock_paths PROPERTY CUDA_ARCHITECTURES "native")
set_property(TARGET test_generate_stock_paths PROPERTY CUDA_SEPARABLE_COMPILATION ON)

# Link libraries for test
target_link_libraries(test_generate_stock_paths 
    ${CUDA_LIBRARIES}
    ${CUDA_CUDART_LIBRARY}
    ${CUDA_curand_LIBRARY}
    GTest::gtest
    GTest::gtest_main
)

# Compiler flags for test
target_compile_options(test_generate_stock_paths PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
    $<$<COMPILE_LANGUAGE:CXX>:-O3>
)

# Register test with CTest
add_test(NAME GenerateStockPathsTest COMMAND test_generate_stock_paths)

