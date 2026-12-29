# valinor/monitor — Embedded zero-npm Web UI, Chat & Bench/Auto-Tune Control Surface (ADR-0007)

set(_monitor_web_dir "${CMAKE_CURRENT_SOURCE_DIR}/web")
set(_monitor_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_monitor_gen_hdr "${_monitor_gen_dir}/embedded_monitor_assets.hpp")

file(MAKE_DIRECTORY "${_monitor_gen_dir}")

add_custom_command(
    OUTPUT "${_monitor_gen_hdr}"
    COMMAND "${CMAKE_COMMAND}"
        "-DINPUT_DIR=${_monitor_web_dir}"
        "-DOUTPUT_HEADER=${_monitor_gen_hdr}"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_assets.cmake"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_assets.cmake"
        "${_monitor_web_dir}/index.html"
        "${_monitor_web_dir}/chat.html"
        "${_monitor_web_dir}/stats.html"
        "${_monitor_web_dir}/settings.html"
        "${_monitor_web_dir}/style.css"
        "${_monitor_web_dir}/common.js"
        "${_monitor_web_dir}/chat.js"
        "${_monitor_web_dir}/favicon.svg"
    COMMENT "[Valinor] Embedding zero-npm monitor web assets"
    VERBATIM
)

add_library(valinor_monitor STATIC
    src/assets.cpp
    "${_monitor_gen_hdr}"
)

add_library(valinor::monitor ALIAS valinor_monitor)

target_include_directories(valinor_monitor
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${_monitor_gen_dir}"
)

target_link_libraries(valinor_monitor
    PRIVATE
        valinor::build_flags
)
