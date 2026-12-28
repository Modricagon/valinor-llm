#pragma once

#include <string_view>

namespace valinor::monitor {

// Embedded zero-npm Web UI assets compiled directly into valinor-server (ADR-0007).
[[nodiscard]] std::string_view index_html() noexcept;
[[nodiscard]] std::string_view style_css() noexcept;
[[nodiscard]] std::string_view app_js() noexcept;

} // namespace valinor::monitor
