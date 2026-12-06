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

# Locate Noqeri compiler to emit C11 from src/nanaa_core.noqeri
find_program(NOQERI_COMPILER NAMES noqeri HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../Noqeri/build" REQUIRED)
set(NANAA_NOQERI_C "${CMAKE_CURRENT_BINARY_DIR}/nanaa_noqeri.c")

add_custom_command(
    OUTPUT "${NANAA_NOQERI_C}"
    COMMAND "${NOQERI_COMPILER}" emit-c "${CMAKE_CURRENT_SOURCE_DIR}/src/nanaa_core.noqeri" "${NANAA_NOQERI_C}" -O3
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/src/nanaa_core.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/sha256.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/stack.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/formats.noqeri"
        "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.noqeri"
    COMMENT "Compiling Noqeri src/*.noqeri -> C11"
)

add_library(nanaa_noqeri_obj OBJECT "${NANAA_NOQERI_C}")
set_target_properties(nanaa_noqeri_obj PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(nanaa_noqeri_obj PRIVATE NOQERI_NO_MAIN)

add_library(nanaa_static STATIC
    $<TARGET_OBJECTS:nanaa_noqeri_obj>
    src/host_abi.c
    src/host_formats.c
)
target_include_directories(nanaa_static PUBLIC include)
set_target_properties(nanaa_static PROPERTIES POSITION_INDEPENDENT_CODE ON OUTPUT_NAME nanaa)
target_link_libraries(nanaa_static PUBLIC m ${CMAKE_DL_LIBS} Threads::Threads)

add_library(nanaa SHARED
    $<TARGET_OBJECTS:nanaa_noqeri_obj>
    src/host_abi.c
    src/host_formats.c
)
target_include_directories(nanaa PUBLIC include)
set_target_properties(nanaa PROPERTIES POSITION_INDEPENDENT_CODE ON WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_link_libraries(nanaa PRIVATE m ${CMAKE_DL_LIBS} Threads::Threads)

add_executable(nanaa_cli src/nanaa_cli.c)
set_target_properties(nanaa_cli PROPERTIES OUTPUT_NAME nanaa)
target_link_libraries(nanaa_cli PRIVATE nanaa_static m ${CMAKE_DL_LIBS} Threads::Threads)

enable_testing()
add_executable(nanaa_test tests/nanaa_test.cpp)
target_link_libraries(nanaa_test PRIVATE nanaa_static)
add_test(NAME nanaa_test COMMAND nanaa_test)

add_executable(noqeri_parity_test tests/noqeri_parity_test.cpp)
target_link_libraries(noqeri_parity_test PRIVATE nanaa_static)
add_test(NAME noqeri_parity_test COMMAND noqeri_parity_test)
