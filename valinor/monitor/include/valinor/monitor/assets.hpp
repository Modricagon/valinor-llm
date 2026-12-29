#pragma once

#include <string_view>

namespace valinor::monitor {

// Embedded zero-npm Valinor Web UI assets compiled directly into valinor-server (ADR-0007).
[[nodiscard]] std::string_view index_html() noexcept;
[[nodiscard]] std::string_view chat_html() noexcept;
[[nodiscard]] std::string_view stats_html() noexcept;
[[nodiscard]] std::string_view settings_html() noexcept;
[[nodiscard]] std::string_view style_css() noexcept;
[[nodiscard]] std::string_view common_js() noexcept;
[[nodiscard]] std::string_view chat_js() noexcept;
[[nodiscard]] std::string_view favicon_svg() noexcept;

} // namespace valinor::monitor
