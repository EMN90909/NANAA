set(GGML_HEADERS_nana ../include/ggml-nana.h)
set(GGML_SOURCES_nana ggml-nana-mad.cpp)
set(GGML_SOURCES_nana ggml-nana-lut.cpp)

include_directories(3rdparty/llama.cpp/ggml/include)

if (NOT (CMAKE_C_COMPILER_ID MATCHES "Clang" OR CMAKE_C_COMPILER_ID STREQUAL "GNU") OR
    NOT (CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR CMAKE_CXX_COMPILER_ID STREQUAL "GNU"))
    message(FATAL_ERROR "Clang or GCC is required for nana compilation")
endif()
