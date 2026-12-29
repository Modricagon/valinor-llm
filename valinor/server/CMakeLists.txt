# valinor/server — Multi-Protocol HTTP/SSE Server & Control Plane (ADR-0007, ADR-0009)
# Cleanly split into testable `valinor_server_core` static lib + thin `valinor-server` binary.

add_library(valinor_server_core STATIC
    src/output_parser.cpp
    src/chat_template.cpp
    src/api_keys.cpp
    src/reconfigure.cpp
    src/memd_client.cpp
    src/conversation_cache.cpp
    src/protocol.cpp
    src/monitor_store.cpp
    src/scheduler.cpp
    src/http_server.cpp
)

add_library(valinor::server_core ALIAS valinor_server_core)

target_include_directories(valinor_server_core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(valinor_server_core
    PUBLIC
        valinor::engine
        valinor::core
        valinor::json
    PRIVATE
        valinor::monitor
        valinor::httplib
        valinor::minja
        valinor::build_flags
)

if(WIN32)
    target_link_libraries(valinor_server_core PUBLIC ws2_32)
elseif(UNIX)
    find_package(Threads REQUIRED)
    target_link_libraries(valinor_server_core PRIVATE Threads::Threads)
endif()

add_executable(valinor-server
    src/main.cpp
)

target_link_libraries(valinor-server
    PRIVATE
        valinor::server_core
        valinor::engine
        valinor::core
        valinor::json
        valinor::build_flags
)

if(WIN32)
    target_link_libraries(valinor-server PRIVATE winmm)
endif()
