cmake_minimum_required(VERSION 3.14)
project("nanaa" C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if (NOT XCODE AND NOT MSVC AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(THREADS_PREFER_PTHREAD_FLAG ON)

find_package(Threads REQUIRED)

# Noqeri-native NANAA BitNet 1.58-bit library (shared + static)
add_library(nanaa_static STATIC
    src/nanaa_formats.cpp
    src/nanaa_core.cpp
    src/nanaa_kernels.cpp
)
target_include_directories(nanaa_static PUBLIC include src)
set_target_properties(nanaa_static PROPERTIES POSITION_INDEPENDENT_CODE ON OUTPUT_NAME nanaa)
target_link_libraries(nanaa_static PUBLIC ${CMAKE_DL_LIBS} Threads::Threads)

add_library(nanaa SHARED
    src/nanaa_formats.cpp
    src/nanaa_core.cpp
    src/nanaa_kernels.cpp
)
target_include_directories(nanaa PUBLIC include src)
set_target_properties(nanaa PROPERTIES POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(nanaa PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)

add_executable(nanaa_cli src/nanaa_cli.cpp)
set_target_properties(nanaa_cli PROPERTIES OUTPUT_NAME nanaa)
target_link_libraries(nanaa_cli PRIVATE nanaa_static Threads::Threads)

enable_testing()
add_executable(nanaa_test tests/nanaa_test.cpp)
target_link_libraries(nanaa_test PRIVATE nanaa_static Threads::Threads)
add_test(NAME nanaa_test COMMAND nanaa_test)

# Optional legacy llama.cpp / ggml-bitnet integration when submodule is populated
option(NANAA_BUILD_LLAMA "Build legacy llama.cpp integration if 3rdparty/llama.cpp exists" OFF)
if (NANAA_BUILD_LLAMA AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty/llama.cpp/CMakeLists.txt")
    option(nana_ARM_TL1 "nana: use tl1 on arm platform" OFF)
    option(nana_X86_TL2 "nana: use tl2 on x86 platform" OFF)
    set(GGML_nana_ARM_TL1 ${nana_ARM_TL1})
    set(GGML_nana_X86_TL2 ${nana_X86_TL2})
    if (GGML_nana_ARM_TL1)
        add_compile_definitions(GGML_nana_ARM_TL1)
    endif()
    if (GGML_nana_X86_TL2)
        add_compile_definitions(GGML_nana_X86_TL2)
    endif()
    add_subdirectory(src)
    set(LLAMA_BUILD_SERVER ON CACHE BOOL "Build llama.cpp server" FORCE)
    add_subdirectory(3rdparty/llama.cpp)
endif()
