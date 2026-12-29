#include "valinor/monitor/assets.hpp"

#include "embedded_monitor_assets.hpp"

namespace valinor::monitor {

std::string_view index_html() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kIndexHtml_data),
        detail::kIndexHtml_size);
}

std::string_view chat_html() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kChatHtml_data),
        detail::kChatHtml_size);
}

std::string_view stats_html() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kStatsHtml_data),
        detail::kStatsHtml_size);
}

std::string_view settings_html() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kSettingsHtml_data),
        detail::kSettingsHtml_size);
}

std::string_view style_css() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kStyleCss_data),
        detail::kStyleCss_size);
}

std::string_view common_js() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kCommonJs_data),
        detail::kCommonJs_size);
}

std::string_view chat_js() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kChatJs_data),
        detail::kChatJs_size);
}

std::string_view favicon_svg() noexcept {
    return std::string_view(
        reinterpret_cast<const char*>(detail::kFaviconSvg_data),
        detail::kFaviconSvg_size);
}

} // namespace valinor::monitor
