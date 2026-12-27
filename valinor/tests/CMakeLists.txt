find_package(Python3 COMPONENTS Interpreter REQUIRED)

# ---------------------------------------------------------------------------
# Layer 1 — Pure CPU Host Unit Tests (valinor-test-unit)
# ---------------------------------------------------------------------------
add_executable(valinor-test-unit
    unit/test_main.cpp
    unit/test_log_result_fault.cpp
    unit/test_gguf.cpp
    unit/test_hw_probe.cpp
    unit/test_calibration.cpp
    unit/test_autopilot.cpp
    unit/test_valcache.cpp
)

target_link_libraries(valinor-test-unit
    PRIVATE
        valinor::core
        valinor::doctest
        valinor::json
        valinor::build_flags
)

add_test(NAME valinor-test-unit COMMAND valinor-test-unit)

# ---------------------------------------------------------------------------
# Third-Party Pinned Dependency Smoke Test (verifies all 6 FetchContent deps)
# ---------------------------------------------------------------------------
add_executable(valinor-test-deps
    unit/test_deps_smoke.cpp
)

target_link_libraries(valinor-test-deps
    PRIVATE
        valinor::doctest
        valinor::json
        valinor::httplib
        valinor::minja
        valinor::stb
        valinor::xgrammar
        valinor::build_flags
)

if(WIN32)
    target_link_libraries(valinor-test-deps PRIVATE ws2_32)
endif()

add_test(NAME valinor-test-deps COMMAND valinor-test-deps)

# ---------------------------------------------------------------------------
# ADR-0002 Firewall & ADR-0003 Zero-Spill Script Verification Gates
# ---------------------------------------------------------------------------
add_test(
    NAME check_firewall
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_firewall.py" --root "${CMAKE_SOURCE_DIR}"
)

add_test(
    NAME check_firewall_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_firewall.py" --self-test
)

add_test(
    NAME check_zero_spill_selftest
    COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/scripts/check_zero_spill.py" --self-test
)
