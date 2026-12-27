# valinor/engine — Clean-room GPU & model execution engine (ADR-0002, ADR-0003)
# Links ONLY valinor::core and (when VALINOR_ENABLE_HIP=ON) valinor::amdhip64.

add_library(valinor_engine STATIC
    src/runtime/hip_raii.cpp
    src/runtime/vram_planner.cpp
    src/runtime/vram_allocator.cpp
    src/runtime/graph_cache.cpp
    src/runtime/tp_planner.cpp
    src/runtime/tp_world.cpp
)

add_library(valinor::engine ALIAS valinor_engine)

target_include_directories(valinor_engine
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(valinor_engine
    PUBLIC
        valinor::core
    PRIVATE
        valinor::build_flags
)

if(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(valinor_engine PRIVATE Threads::Threads)
endif()

if(VALINOR_ENABLE_HIP)
    target_link_libraries(valinor_engine PUBLIC valinor::amdhip64)
    valinor_add_hip_sources(valinor_engine PRIVATE
        src/runtime/tp_runtime_kernels.hip
    )
endif()
