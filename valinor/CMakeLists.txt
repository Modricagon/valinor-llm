cmake_minimum_required(VERSION 3.24)

project(valinor_native
    VERSION 0.1.0
    DESCRIPTION "Valinor Native Clean-Room C++20 + AMD HIP Inference Stack"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Standards & Global Hygiene (ADR-0001, ADR-0002)
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Allow pinned upstream subprojects with older cmake_minimum_required under CMake 4.x.
if(NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
    set(CMAKE_POLICY_VERSION_MINIMUM "3.5" CACHE STRING "Minimum CMake policy version for third-party deps")
endif()

# ---------------------------------------------------------------------------
# ROCm / HIP Discovery (amdhip64 ONLY — ADR-0003)
# ---------------------------------------------------------------------------
set(_valinor_hip_hints "")
if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
    list(APPEND _valinor_hip_hints "$ENV{ROCM_PATH}")
endif()
if(DEFINED ENV{HIP_PATH} AND EXISTS "$ENV{HIP_PATH}")
    list(APPEND _valinor_hip_hints "$ENV{HIP_PATH}")
endif()
if(WIN32 AND EXISTS "$ENV{LOCALAPPDATA}/Valinor/rocm-10.2")
    list(APPEND _valinor_hip_hints "$ENV{LOCALAPPDATA}/Valinor/rocm-10.2")
endif()

find_package(hip CONFIG QUIET HINTS ${_valinor_hip_hints} PATH_SUFFIXES lib/cmake/hip)
if(hip_FOUND)
    set(_valinor_hip_default ON)
else()
    set(_valinor_hip_default OFF)
endif()

# ---------------------------------------------------------------------------
# Build Options
# ---------------------------------------------------------------------------
option(VALINOR_ENABLE_HIP "Enable AMD ROCm/HIP GPU runtime (links amdhip64 only)" ${_valinor_hip_default})
option(VALINOR_OFFLOAD_COMPRESS "Compress HIP offload code-object bundles (--offload-compress)" OFF)

if(WIN32)
    set(_valinor_default_gpu_targets "gfx1201")
else()
    set(_valinor_default_gpu_targets "gfx11-generic;gfx12-generic")
endif()
set(VALINOR_GPU_TARGETS "${_valinor_default_gpu_targets}" CACHE STRING
    "Semicolon-separated AMDGPU targets (e.g. gfx1201, gfx1100, gfx11-generic;gfx12-generic)")
set(VALINOR_QUANTS "ALL" CACHE STRING
    "QuantTrait TUs to build: ALL or semicolon-separated list (e.g. Q4_K;Q8_0)")
option(VALINOR_ENABLE_COVERAGE "Enable Clang LLVM source-based code coverage (llvm-cov)" OFF)
set(VALINOR_SANITIZERS "NONE" CACHE STRING "Host sanitizers: NONE, ASAN_UBSAN, or TSAN")
set_property(CACHE VALINOR_SANITIZERS PROPERTY STRINGS NONE ASAN_UBSAN TSAN)
option(VALINOR_BUILD_TESTS "Build Valinor Native test suite" ON)
set(VALINOR_DEPS_CACHE_DIR "" CACHE PATH "Optional shared FetchContent base directory for fast rebuilds")

if(VALINOR_ENABLE_HIP)
    if(NOT hip_FOUND)
        find_package(hip CONFIG REQUIRED HINTS ${_valinor_hip_hints} PATH_SUFFIXES lib/cmake/hip)
    endif()

    set(VALINOR_ROCM_ROOT "${HIP_PACKAGE_PREFIX_DIR}" CACHE PATH "Discovered ROCm/HIP SDK prefix")
    set(VALINOR_ROCM_DEVICE_LIB_PATH "")
    foreach(_bc_cand
        "${VALINOR_ROCM_ROOT}/lib/llvm/amdgcn/bitcode"
        "${VALINOR_ROCM_ROOT}/amdgcn/bitcode"
        "${VALINOR_ROCM_ROOT}/llvm/amdgcn/bitcode")
        if(EXISTS "${_bc_cand}/ockl.bc")
            set(VALINOR_ROCM_DEVICE_LIB_PATH "${_bc_cand}")
            break()
        endif()
    endforeach()

    set(VALINOR_LLVM_BIN_DIR "")
    foreach(_llvm_cand
        "${VALINOR_ROCM_ROOT}/lib/llvm/bin"
        "${VALINOR_ROCM_ROOT}/llvm/bin")
        if(EXISTS "${_llvm_cand}")
            set(VALINOR_LLVM_BIN_DIR "${_llvm_cand}")
            break()
        endif()
    endforeach()

    add_library(valinor_amdhip64 INTERFACE)
    add_library(valinor::amdhip64 ALIAS valinor_amdhip64)
    target_link_libraries(valinor_amdhip64 INTERFACE hip::host)
    target_compile_definitions(valinor_amdhip64 INTERFACE VALINOR_HAS_HIP=1)

    function(valinor_add_hip_sources target scope)
        set(_hip_flags
            -x hip
            "--rocm-path=${VALINOR_ROCM_ROOT}"
            -isystem "${VALINOR_ROCM_ROOT}/include"
        )
        if(VALINOR_ROCM_DEVICE_LIB_PATH)
            list(APPEND _hip_flags "--rocm-device-lib-path=${VALINOR_ROCM_DEVICE_LIB_PATH}")
        endif()
        if(VALINOR_OFFLOAD_COMPRESS)
            list(APPEND _hip_flags "--offload-compress")
        endif()
        foreach(_arch IN LISTS VALINOR_GPU_TARGETS)
            list(APPEND _hip_flags "--offload-arch=${_arch}")
        endforeach()
        foreach(_src IN LISTS ARGN)
            set_source_files_properties("${_src}" PROPERTIES
                LANGUAGE CXX
                COMPILE_OPTIONS "${_hip_flags}"
            )
            target_sources(${target} ${scope} "${_src}")
        endforeach()
    endfunction()

    message(STATUS "[Valinor] HIP enabled (amdhip64 only); ROCm: ${VALINOR_ROCM_ROOT}; GPU targets: ${VALINOR_GPU_TARGETS}")
else()
    message(STATUS "[Valinor] HIP disabled (pure CPU host build)")
endif()

# ---------------------------------------------------------------------------
# Strict Warning, Coverage & Sanitizer Interface Target (Valinor targets only)
# ---------------------------------------------------------------------------
add_library(valinor_build_flags INTERFACE)
add_library(valinor::build_flags ALIAS valinor_build_flags)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        target_compile_options(valinor_build_flags INTERFACE /W4 /WX /utf-8)
    else()
        target_compile_options(valinor_build_flags INTERFACE
            -Wall
            -Wextra
            -Werror
            -Wpedantic
            -Wno-gnu-zero-variadic-macro-arguments
        )
    endif()
elseif(MSVC)
    target_compile_options(valinor_build_flags INTERFACE /W4 /WX /utf-8)
endif()

if(WIN32)
    target_compile_definitions(valinor_build_flags INTERFACE
        _CRT_SECURE_NO_WARNINGS
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
endif()

if(VALINOR_ENABLE_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "VALINOR_ENABLE_COVERAGE requires Clang (llvm-cov)")
    endif()
    target_compile_options(valinor_build_flags INTERFACE -fprofile-instr-generate -fcoverage-mapping)
    target_link_options(valinor_build_flags INTERFACE -fprofile-instr-generate -fcoverage-mapping)
    message(STATUS "[Valinor] Clang LLVM coverage instrumentation enabled")
endif()

if(VALINOR_SANITIZERS STREQUAL "ASAN_UBSAN")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(FATAL_ERROR "VALINOR_SANITIZERS=ASAN_UBSAN requires Clang or GCC")
    endif()
    target_compile_options(valinor_build_flags INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(valinor_build_flags INTERFACE -fsanitize=address,undefined)
    message(STATUS "[Valinor] Sanitizers enabled: ASAN + UBSAN")
elseif(VALINOR_SANITIZERS STREQUAL "TSAN")
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        message(FATAL_ERROR "VALINOR_SANITIZERS=TSAN requires Clang or GCC")
    endif()
    target_compile_options(valinor_build_flags INTERFACE -fsanitize=thread -fno-omit-frame-pointer)
    target_link_options(valinor_build_flags INTERFACE -fsanitize=thread)
    message(STATUS "[Valinor] Sanitizers enabled: TSAN")
elseif(NOT VALINOR_SANITIZERS STREQUAL "NONE")
    message(FATAL_ERROR "Unknown VALINOR_SANITIZERS='${VALINOR_SANITIZERS}' (expected NONE, ASAN_UBSAN, or TSAN)")
endif()

# ---------------------------------------------------------------------------
# Pinned Third-Party Dependencies via FetchContent (Exact 40-char Git SHAs)
# ---------------------------------------------------------------------------
if(VALINOR_DEPS_CACHE_DIR)
    set(FETCHCONTENT_BASE_DIR "${VALINOR_DEPS_CACHE_DIR}" CACHE PATH "" FORCE)
endif()

include(FetchContent)

# 1. doctest (MIT) — Layer 1-4 C++20 header-only test framework
FetchContent_Declare(
    doctest
    GIT_REPOSITORY https://github.com/doctest/doctest.git
    GIT_TAG        2d0a9359a60c51affe2a9bebb1be1dca47868151
    GIT_SHALLOW    FALSE
    SOURCE_SUBDIR  doctest
)

# 2. nlohmann_json (MIT) — Header-only JSON serialization
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        f19ae72ba9be6d51f0c360915228bfd52077f114
    GIT_SHALLOW    FALSE
    SOURCE_SUBDIR  single_include
)

# 3. cpp-httplib (MIT) — Header-only HTTP/SSE transport
set(HTTPLIB_TEST OFF CACHE BOOL "" FORCE)
set(HTTPLIB_COMPILE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_INSTALL OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
set(HTTPLIB_USE_ZSTD_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    cpp-httplib
    GIT_REPOSITORY https://github.com/yhirose/cpp-httplib.git
    GIT_TAG        ed77289bd395e72632b1b6870521cce2a590ad41
    GIT_SHALLOW    FALSE
)

# 4. google/minja (MIT) — Header-only Jinja2 chat template engine
FetchContent_Declare(
    minja
    GIT_REPOSITORY https://github.com/google/minja.git
    GIT_TAG        021c2293c187789ef13d56c6cfd89c9b134fd80f
    GIT_SHALLOW    FALSE
    SOURCE_SUBDIR  include
)

# 5. mlc-ai/xgrammar (Apache-2.0) — Standalone C++ structured-output bitmask engine
FetchContent_Declare(
    xgrammar
    GIT_REPOSITORY https://github.com/mlc-ai/xgrammar.git
    GIT_TAG        8f9a1279fdbed47739bd75b4099d1d059a1ce3e0
    GIT_SHALLOW    FALSE
    GIT_SUBMODULES "3rdparty/dlpack"
    SOURCE_SUBDIR  include
)

# 6. nothings/stb (MIT / Public Domain) — Header-only image decoding for vision
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        21866938dc8288aec83f31bb02e655a0d3847cd7
    GIT_SHALLOW    FALSE
)

FetchContent_MakeAvailable(
    doctest
    nlohmann_json
    cpp-httplib
    minja
    xgrammar
    stb
)

# Expose uniform SYSTEM-include interface wrappers so third-party headers never trigger -Werror
add_library(valinor_doctest INTERFACE)
add_library(valinor::doctest ALIAS valinor_doctest)
target_include_directories(valinor_doctest SYSTEM INTERFACE "${doctest_SOURCE_DIR}/doctest")

add_library(valinor_json INTERFACE)
add_library(valinor::json ALIAS valinor_json)
target_include_directories(valinor_json SYSTEM INTERFACE "${nlohmann_json_SOURCE_DIR}/single_include")
# ROCm 10.2 bundles an older nlohmann/json.hpp under <rocm>/include/nlohmann with the same
# ABI namespace; prepend our pinned FetchContent header BEFORE any ROCm SYSTEM include dir
# so every target under valinor/ sees a single consistent serializer layout (no ODR mismatch).
include_directories(BEFORE SYSTEM "${nlohmann_json_SOURCE_DIR}/single_include")

add_library(valinor_httplib INTERFACE)
add_library(valinor::httplib ALIAS valinor_httplib)
target_include_directories(valinor_httplib SYSTEM INTERFACE "${cpp-httplib_SOURCE_DIR}")

add_library(valinor_minja INTERFACE)
add_library(valinor::minja ALIAS valinor_minja)
target_include_directories(valinor_minja SYSTEM INTERFACE "${minja_SOURCE_DIR}/include")
target_link_libraries(valinor_minja INTERFACE valinor::json)

add_library(valinor_stb INTERFACE)
add_library(valinor::stb ALIAS valinor_stb)
target_include_directories(valinor_stb SYSTEM INTERFACE "${stb_SOURCE_DIR}")

# Dedicated third-party stb_image implementation TU (no -Werror, no llvm-cov instrumentation on stb_image.h)
add_library(valinor_stb_lib STATIC "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/vision/stb_image_impl.cpp")
target_compile_features(valinor_stb_lib PUBLIC cxx_std_20)
target_link_libraries(valinor_stb_lib PRIVATE valinor::stb)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(valinor_stb_lib PRIVATE -w)
endif()
add_library(valinor::stb_impl ALIAS valinor_stb_lib)

# Build standalone C++ static library for XGrammar (zero Python/tvm_ffi/CUDA deps)
file(GLOB_RECURSE _valinor_xgrammar_sources CONFIGURE_DEPENDS "${xgrammar_SOURCE_DIR}/cpp/*.cc")
list(FILTER _valinor_xgrammar_sources EXCLUDE REGEX "/cpp/tvm_ffi/.*\\.cc$")
add_library(valinor_xgrammar_lib STATIC ${_valinor_xgrammar_sources})
target_compile_features(valinor_xgrammar_lib PUBLIC cxx_std_17)
target_include_directories(valinor_xgrammar_lib SYSTEM PUBLIC
    "${xgrammar_SOURCE_DIR}/include"
    "${xgrammar_SOURCE_DIR}/3rdparty/picojson"
    "${xgrammar_SOURCE_DIR}/3rdparty/dlpack/include"
)
target_compile_definitions(valinor_xgrammar_lib
    PUBLIC
        XGRAMMAR_ENABLE_CPPTRACE=0
        XGRAMMAR_ENABLE_INTERNAL_CHECK=0
)
if(WIN32)
    target_compile_definitions(valinor_xgrammar_lib PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    target_compile_options(valinor_xgrammar_lib PRIVATE -w)
endif()

add_library(valinor_xgrammar INTERFACE)
add_library(valinor::xgrammar ALIAS valinor_xgrammar)
target_link_libraries(valinor_xgrammar INTERFACE valinor_xgrammar_lib)

# ---------------------------------------------------------------------------
# Subdirectories
# ---------------------------------------------------------------------------
add_subdirectory(core)
add_subdirectory(engine)
add_subdirectory(monitor)
add_subdirectory(server)

if(VALINOR_BUILD_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(tests)
endif()
