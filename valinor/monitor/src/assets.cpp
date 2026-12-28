#include "valinor/monitor/assets.hpp"

#include "embedded_monitor_assets.hpp"

namespace valinor::monitor {

std::string_view index_html() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kIndexHtml_data),
        detail::kIndexHtml_size);
}

std::string_view style_css() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kStyleCss_data),
        detail::kStyleCss_size);
}

std::string_view app_js() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kAppJs_data),
        detail::kAppJs_size);
}

} // namespace valinor::monitor
