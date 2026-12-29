#include "gui/plot_shortcuts.h"
#include "fmt/core.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace TWIST::Gui
{
    namespace
    {
        constexpr double kLimitsRelTol = 1e-6;

        /// @brief Compute a clean "nice" major tick step for minor-grid subdivision.
        double nice_step(double span, int target_ticks)
        {
            if (!(span > 0.0) || !std::isfinite(span) || target_ticks <= 0) {
                return 1.0;
            }
            const double raw = span / (double)target_ticks;
            const double exp10 = std::pow(10.0, std::floor(std::log10(raw)));
            const double frac = raw / exp10;
            double nice = 1.0;
            if (frac < 1.5) {
                nice = 1.0;
            }
            else if (frac < 3.0) {
                nice = 2.0;
            }
            else if (frac < 7.0) {
                nice = 5.0;
            }
            else {
                nice = 10.0;
            }
            return nice * exp10;
        }

        /// @brief Append a little-endian 16-bit unsigned integer to a byte buffer.
        void append_le16(std::vector<uint8_t> &buf, uint16_t v)
        {
            buf.push_back((uint8_t)(v & 0xFFu));
            buf.push_back((uint8_t)((v >> 8) & 0xFFu));
        }

        /// @brief Append a little-endian 32-bit unsigned integer to a byte buffer.
        void append_le32(std::vector<uint8_t> &buf, uint32_t v)
        {
            buf.push_back((uint8_t)(v & 0xFFu));
            buf.push_back((uint8_t)((v >> 8) & 0xFFu));
            buf.push_back((uint8_t)((v >> 16) & 0xFFu));
            buf.push_back((uint8_t)((v >> 24) & 0xFFu));
        }

        /// @brief Append a big-endian 32-bit unsigned integer to a byte buffer.
        void append_be32(std::vector<uint8_t> &buf, uint32_t v)
        {
            buf.push_back((uint8_t)((v >> 24) & 0xFFu));
            buf.push_back((uint8_t)((v >> 16) & 0xFFu));
            buf.push_back((uint8_t)((v >> 8) & 0xFFu));
            buf.push_back((uint8_t)(v & 0xFFu));
        }

        /// @brief Compute IEEE 802.3 CRC32 for PNG chunk verification.
        uint32_t crc32_bytes(const uint8_t *data, size_t len)
        {
            static uint32_t table[256];
            static bool initialized = false;
            if (!initialized) {
                for (uint32_t i = 0; i < 256; i++) {
                    uint32_t c = i;
                    for (int k = 0; k < 8; k++) {
                        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                    }
                    table[i] = c;
                }
                initialized = true;
            }
            uint32_t crc = 0xFFFFFFFFu;
            for (size_t i = 0; i < len; i++) {
                crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
            }
            return crc ^ 0xFFFFFFFFu;
        }

        /// @brief Append a PNG chunk (length + 4-byte type + payload + CRC32).
        void append_png_chunk(std::vector<uint8_t> &out, const char type[4], const uint8_t *payload, size_t len)
        {
            append_be32(out, (uint32_t)len);
            const size_t type_offset = out.size();
            out.insert(out.end(), (const uint8_t *)type, (const uint8_t *)type + 4);
            if (len > 0 && payload) {
                out.insert(out.end(), payload, payload + len);
            }
            const uint32_t crc = crc32_bytes(&out[type_offset], 4 + len);
            append_be32(out, crc);
        }
    } // namespace

    bool PlotLimitsRect::approxEquals(const PlotLimitsRect &other) const
    {
        if (!valid || !other.valid) {
            return valid == other.valid;
        }
        const double sx = std::max(1e-12, std::abs(x_max - x_min));
        const double sy = std::max(1e-12, std::abs(y_max - y_min));
        return std::abs(x_min - other.x_min) <= kLimitsRelTol * sx && std::abs(x_max - other.x_max) <= kLimitsRelTol * sx && std::abs(y_min - other.y_min) <= kLimitsRelTol * sy && std::abs(y_max - other.y_max) <= kLimitsRelTol * sy;
    }

    void PlotViewController::configure(bool allow_pan_zoom, bool allow_log_scale)
    {
        m_allow_pan_zoom = allow_pan_zoom;
        m_allow_log_scale = allow_log_scale;
        if (!m_allow_pan_zoom) {
            m_mode = PlotInteractionMode::pan;
        }
        if (!m_allow_log_scale) {
            m_log_x = false;
            m_log_y = false;
        }
    }

    void PlotViewController::requestHome()
    {
        if (m_last_observed.valid) {
            pushHistory(m_last_observed);
        }
        m_fit_requested = true;
        m_apply_limits_requested = false;
        m_record_after_fit = true;
    }

    void PlotViewController::resetAll()
    {
        m_mode = PlotInteractionMode::pan;
        m_show_grid = true;
        m_show_minor_grid = false;
        m_log_x = false;
        m_log_y = false;
        m_apply_limits_requested = false;
        m_fit_requested = true;
        m_record_after_fit = true;
        clearHistory();
    }

    void PlotViewController::beginInputMap()
    {
        m_input_map_modified = false;
        if (!m_allow_pan_zoom) {
            return;
        }
        if (m_mode == PlotInteractionMode::zoom_rect) {
            ImPlotInputMap &imap = ImPlot::GetInputMap();
            m_saved_input_map = imap;
            imap.Select = ImGuiMouseButton_Left;
            imap.SelectCancel = ImGuiMouseButton_Right;
            imap.Pan = ImGuiMouseButton_Middle;
            m_input_map_modified = true;
        }
    }

    void PlotViewController::endInputMap()
    {
        if (m_input_map_modified) {
            ImPlot::GetInputMap() = m_saved_input_map;
            m_input_map_modified = false;
        }
    }

    void PlotViewController::setupAxes(const char *x_label, const char *y_label, bool extra_autofit, ImPlotAxisFlags extra_x_flags, ImPlotAxisFlags extra_y_flags)
    {
        ImPlotAxisFlags x_flags = extra_x_flags;
        ImPlotAxisFlags y_flags = extra_y_flags;

        if (!m_show_grid) {
            x_flags |= ImPlotAxisFlags_NoGridLines;
            y_flags |= ImPlotAxisFlags_NoGridLines;
        }

        // Matplotlib axis constraint: holding X locks Y during pan/zoom; holding Y locks X
        const ImGuiIO &io = ImGui::GetIO();
        if (m_allow_pan_zoom && !io.WantTextInput && !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) {
            const bool dragging = ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle);
            if (dragging) {
                if (ImGui::IsKeyDown(ImGuiKey_X) && !ImGui::IsKeyDown(ImGuiKey_Y)) {
                    y_flags |= ImPlotAxisFlags_Lock;
                }
                else if (ImGui::IsKeyDown(ImGuiKey_Y) && !ImGui::IsKeyDown(ImGuiKey_X)) {
                    x_flags |= ImPlotAxisFlags_Lock;
                }
            }
        }

        const bool do_fit = m_fit_requested || extra_autofit;
        if (do_fit) {
            x_flags |= ImPlotAxisFlags_AutoFit;
            y_flags |= ImPlotAxisFlags_AutoFit;
            m_fit_requested = false;
        }

        ImPlot::SetupAxes(x_label, y_label, x_flags, y_flags);

        if (m_allow_log_scale) {
            if (m_log_x) {
                ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
            }
            if (m_log_y) {
                ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
            }
        }

        if (m_apply_limits_requested && m_pending_limits.valid && !do_fit) {
            ImPlot::SetupAxesLimits(m_pending_limits.x_min, m_pending_limits.x_max, m_pending_limits.y_min, m_pending_limits.y_max, ImGuiCond_Always);
            m_apply_limits_requested = false;
        }
    }

    void PlotViewController::drawMinorGrid() const
    {
        if (!m_show_grid || !m_show_minor_grid) {
            return;
        }

        const ImPlotRect lim = ImPlot::GetPlotLimits();
        if (!std::isfinite(lim.X.Min) || !std::isfinite(lim.X.Max) || !std::isfinite(lim.Y.Min) || !std::isfinite(lim.Y.Max)) {
            return;
        }
        if (!(lim.X.Max > lim.X.Min) || !(lim.Y.Max > lim.Y.Min)) {
            return;
        }

        ImDrawList *dl = ImPlot::GetPlotDrawList();
        if (!dl) {
            return;
        }

        const ImVec2 p_min = ImPlot::GetPlotPos();
        const ImVec2 p_size = ImPlot::GetPlotSize();
        const ImVec2 p_max(p_min.x + p_size.x, p_min.y + p_size.y);
        const ImU32 minor_col = ImGui::GetColorU32(ImVec4(0.55f, 0.58f, 0.65f, 0.16f));

        ImPlot::PushPlotClipRect();

        // Vertical minor grid lines
        if (m_log_x && lim.X.Min > 0.0) {
            const int d_lo = (int)std::floor(std::log10(lim.X.Min));
            const int d_hi = (int)std::ceil(std::log10(lim.X.Max));
            if (d_hi - d_lo <= 12) {
                for (int d = d_lo; d <= d_hi; d++) {
                    const double base = std::pow(10.0, (double)d);
                    for (int m = 2; m <= 9; m++) {
                        const double xv = base * (double)m;
                        if (xv > lim.X.Min && xv < lim.X.Max) {
                            const float px = ImPlot::PlotToPixels(xv, lim.Y.Min).x;
                            dl->AddLine(ImVec2(px, p_min.y), ImVec2(px, p_max.y), minor_col, 1.0f);
                        }
                    }
                }
            }
        }
        else {
            const double major_x = nice_step(lim.X.Max - lim.X.Min, 6);
            const double minor_x = major_x * 0.2;
            if (minor_x > 0.0) {
                const double start = std::ceil(lim.X.Min / minor_x) * minor_x;
                int guard = 0;
                for (double xv = start; xv < lim.X.Max && guard < 120; xv += minor_x, guard++) {
                    const float px = ImPlot::PlotToPixels(xv, lim.Y.Min).x;
                    dl->AddLine(ImVec2(px, p_min.y), ImVec2(px, p_max.y), minor_col, 1.0f);
                }
            }
        }

        // Horizontal minor grid lines
        if (m_log_y && lim.Y.Min > 0.0) {
            const int d_lo = (int)std::floor(std::log10(lim.Y.Min));
            const int d_hi = (int)std::ceil(std::log10(lim.Y.Max));
            if (d_hi - d_lo <= 12) {
                for (int d = d_lo; d <= d_hi; d++) {
                    const double base = std::pow(10.0, (double)d);
                    for (int m = 2; m <= 9; m++) {
                        const double yv = base * (double)m;
                        if (yv > lim.Y.Min && yv < lim.Y.Max) {
                            const float py = ImPlot::PlotToPixels(lim.X.Min, yv).y;
                            dl->AddLine(ImVec2(p_min.x, py), ImVec2(p_max.x, py), minor_col, 1.0f);
                        }
                    }
                }
            }
        }
        else {
            const double major_y = nice_step(lim.Y.Max - lim.Y.Min, 5);
            const double minor_y = major_y * 0.2;
            if (minor_y > 0.0) {
                const double start = std::ceil(lim.Y.Min / minor_y) * minor_y;
                int guard = 0;
                for (double yv = start; yv < lim.Y.Max && guard < 120; yv += minor_y, guard++) {
                    const float py = ImPlot::PlotToPixels(lim.X.Min, yv).y;
                    dl->AddLine(ImVec2(p_min.x, py), ImVec2(p_max.x, py), minor_col, 1.0f);
                }
            }
        }

        ImPlot::PopPlotClipRect();
    }

    void PlotViewController::afterPlotItems(bool is_window_focused, PlotShortcutFrameState &frame_state)
    {
        const bool plot_hovered = ImPlot::IsPlotHovered();
        if (plot_hovered) {
            frame_state.any_plot_hovered = true;
        }

        // Track axis limits for view history (Back / Forward)
        if (m_allow_pan_zoom) {
            const ImPlotRect lim = ImPlot::GetPlotLimits();
            PlotLimitsRect cur;
            cur.x_min = lim.X.Min;
            cur.x_max = lim.X.Max;
            cur.y_min = lim.Y.Min;
            cur.y_max = lim.Y.Max;
            cur.valid = std::isfinite(cur.x_min) && std::isfinite(cur.x_max) && std::isfinite(cur.y_min) && std::isfinite(cur.y_max) && (cur.x_max > cur.x_min) && (cur.y_max > cur.y_min);

            if (cur.valid) {
                if (m_history.empty() || m_record_after_fit) {
                    pushHistory(cur);
                    m_record_after_fit = false;
                }

                const bool dragging = plot_hovered && (ImGui::IsMouseDragging(ImGuiMouseButton_Left) || ImGui::IsMouseDragging(ImGuiMouseButton_Right) || ImGui::IsMouseDragging(ImGuiMouseButton_Middle));

                // Commit a new history snapshot when drag / box-zoom finishes
                if (m_was_interacting && !dragging && !ImGui::IsMouseDown(ImGuiMouseButton_Left) && !ImGui::IsMouseDown(ImGuiMouseButton_Right) && !ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
                    pushHistory(cur);
                    m_was_interacting = false;
                }
                else if (dragging) {
                    m_was_interacting = true;
                }

                m_last_observed = cur;
            }
        }

        const ImGuiIO &io = ImGui::GetIO();
        if (io.WantTextInput || ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) {
            return;
        }

        const bool accept_keys = plot_hovered || (!frame_state.prev_any_plot_hovered && is_window_focused);
        if (!accept_keys) {
            return;
        }

        const bool mod = io.KeyCtrl || io.KeySuper;
        const bool shift = io.KeyShift;

        // Save figure: 's' or Ctrl/Cmd+S
        if ((ImGui::IsKeyPressed(ImGuiKey_S, false) && (!mod || io.KeyCtrl || io.KeySuper)) && !shift) {
            frame_state.request_save_figure = true;
            const ImVec2 wpos = ImGui::GetWindowPos();
            const ImVec2 wsize = ImGui::GetWindowSize();
            frame_state.capture_region.x = wpos.x;
            frame_state.capture_region.y = wpos.y;
            frame_state.capture_region.width = wsize.x;
            frame_state.capture_region.height = wsize.y;
            frame_state.capture_region.valid = (wsize.x > 1.0f && wsize.y > 1.0f);
        }

        if (mod) {
            return;
        }

        // Home / Reset view: 'h', 'r', or Home
        if (ImGui::IsKeyPressed(ImGuiKey_H, false) || ImGui::IsKeyPressed(ImGuiKey_R, false) || ImGui::IsKeyPressed(ImGuiKey_Home, false)) {
            requestHome();
        }

        // View history Back: 'c', Backspace, Mouse Back (button 3), or Left Arrow (when hovering plot)
        if (m_allow_pan_zoom) {
            const bool back_key = ImGui::IsKeyPressed(ImGuiKey_C, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false) || (plot_hovered && !shift && ImGui::IsKeyPressed(ImGuiKey_LeftArrow, false)) || (plot_hovered && ImGui::IsMouseClicked(3));
            if (back_key) {
                PlotLimitsRect target;
                if (stepBack(target)) {
                    m_pending_limits = target;
                    m_apply_limits_requested = true;
                }
            }

            // View history Forward: 'v', Mouse Forward (button 4), or Right Arrow (when hovering plot)
            const bool fwd_key = ImGui::IsKeyPressed(ImGuiKey_V, false) || (plot_hovered && !shift && ImGui::IsKeyPressed(ImGuiKey_RightArrow, false)) || (plot_hovered && ImGui::IsMouseClicked(4));
            if (fwd_key) {
                PlotLimitsRect target;
                if (stepForward(target)) {
                    m_pending_limits = target;
                    m_apply_limits_requested = true;
                }
            }

            // Toggle Pan ('p') and Zoom-to-Rect ('o') modes
            if (ImGui::IsKeyPressed(ImGuiKey_P, false)) {
                togglePanMode();
            }
            if (ImGui::IsKeyPressed(ImGuiKey_O, false)) {
                toggleZoomMode();
            }
        }

        // Major grid ('g') and Minor grid ('G' = Shift+g)
        if (ImGui::IsKeyPressed(ImGuiKey_G, false)) {
            if (shift) {
                toggleMinorGrid();
            }
            else {
                toggleGrid();
            }
        }

        // Axis log scale: 'l' toggles Y log; 'k' or 'L' (Shift+l) toggles X log
        if (m_allow_log_scale) {
            if (ImGui::IsKeyPressed(ImGuiKey_L, false)) {
                if (shift) {
                    toggleLogX();
                }
                else {
                    toggleLogY();
                }
            }
            else if (ImGui::IsKeyPressed(ImGuiKey_K, false)) {
                toggleLogX();
            }
        }
    }

    void PlotViewController::drawModeBadge() const
    {
        if (m_mode == PlotInteractionMode::zoom_rect) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.98f, 0.78f, 0.22f, 1.0f), "[Zoom]");
        }
        if (m_log_x) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.42f, 0.84f, 0.96f, 1.0f), "[LogX]");
        }
        if (m_log_y) {
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.42f, 0.84f, 0.96f, 1.0f), "[LogY]");
        }
    }

    void PlotViewController::pushHistory(const PlotLimitsRect &limits)
    {
        if (!limits.valid) {
            return;
        }
        if (m_history_cursor >= 0 && m_history_cursor < (int)m_history.size() && m_history[m_history_cursor].approxEquals(limits)) {
            return;
        }
        if (m_history_cursor + 1 < (int)m_history.size()) {
            m_history.resize((size_t)(m_history_cursor + 1));
        }
        m_history.push_back(limits);
        if (m_history.size() > kMaxHistory) {
            m_history.erase(m_history.begin());
        }
        m_history_cursor = (int)m_history.size() - 1;
    }

    bool PlotViewController::stepBack(PlotLimitsRect &out_limits)
    {
        if (!canGoBack()) {
            return false;
        }
        m_history_cursor--;
        out_limits = m_history[m_history_cursor];
        return true;
    }

    bool PlotViewController::stepForward(PlotLimitsRect &out_limits)
    {
        if (!canGoForward()) {
            return false;
        }
        m_history_cursor++;
        out_limits = m_history[m_history_cursor];
        return true;
    }

    bool PlotViewController::canGoBack() const
    {
        return m_history_cursor > 0 && m_history_cursor < (int)m_history.size();
    }

    bool PlotViewController::canGoForward() const
    {
        return m_history_cursor >= 0 && (m_history_cursor + 1) < (int)m_history.size();
    }

    void PlotViewController::clearHistory()
    {
        m_history.clear();
        m_history_cursor = -1;
        m_last_observed = PlotLimitsRect{};
        m_was_interacting = false;
    }

    void PlotViewController::togglePanMode()
    {
        if (!m_allow_pan_zoom) {
            return;
        }
        m_mode = PlotInteractionMode::pan;
    }

    void PlotViewController::toggleZoomMode()
    {
        if (!m_allow_pan_zoom) {
            return;
        }
        m_mode = (m_mode == PlotInteractionMode::zoom_rect) ? PlotInteractionMode::pan : PlotInteractionMode::zoom_rect;
    }

    void PlotViewController::toggleGrid()
    {
        m_show_grid = !m_show_grid;
    }

    void PlotViewController::toggleMinorGrid()
    {
        if (!m_show_grid) {
            m_show_grid = true;
            m_show_minor_grid = true;
        }
        else {
            m_show_minor_grid = !m_show_minor_grid;
        }
    }

    void PlotViewController::toggleLogX()
    {
        if (!m_allow_log_scale) {
            return;
        }
        m_log_x = !m_log_x;
        m_fit_requested = true;
        m_record_after_fit = true;
    }

    void PlotViewController::toggleLogY()
    {
        if (!m_allow_log_scale) {
            return;
        }
        m_log_y = !m_log_y;
        m_fit_requested = true;
        m_record_after_fit = true;
    }

    ImVec4 pinned_solution_color(int pin_index)
    {
        static const ImVec4 kPinPalette[] = {
            ImVec4(0.95f, 0.56f, 0.16f, 1.0f),
            ImVec4(0.28f, 0.82f, 0.48f, 1.0f),
            ImVec4(0.84f, 0.42f, 0.96f, 1.0f),
            ImVec4(0.22f, 0.82f, 0.88f, 1.0f),
            ImVec4(0.96f, 0.36f, 0.58f, 1.0f),
            ImVec4(0.92f, 0.84f, 0.24f, 1.0f),
            ImVec4(0.45f, 0.68f, 0.98f, 1.0f),
        };
        const int n = (int)(sizeof(kPinPalette) / sizeof(kPinPalette[0]));
        return kPinPalette[((pin_index % n) + n) % n];
    }

    bool write_rgba_png(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        if (width <= 0 || height <= 0 || !rgba_top_down) {
            if (err_out) {
                *err_out = "Invalid image dimensions or null pixel buffer.";
            }
            return false;
        }

        // Build raw PNG scanlines: filter byte (0 = None) + width*4 RGBA bytes per row
        const size_t row_bytes = 1 + (size_t)width * 4;
        const size_t raw_size = row_bytes * (size_t)height;
        std::vector<uint8_t> raw(raw_size);
        for (int y = 0; y < height; y++) {
            uint8_t *dst = &raw[(size_t)y * row_bytes];
            dst[0] = 0;
            memcpy(dst + 1, rgba_top_down + (size_t)y * (size_t)width * 4, (size_t)width * 4);
        }

        // Wrap raw scanlines in an uncompressed zlib stream (RFC 1950 + stored RFC 1951 blocks)
        std::vector<uint8_t> zlib_data;
        zlib_data.reserve(raw_size + (raw_size / 65535 + 1) * 5 + 6);
        zlib_data.push_back(0x78u); // CMF: deflate, 32K window
        zlib_data.push_back(0x01u); // FLG: check bits

        size_t pos = 0;
        while (pos < raw_size) {
            const size_t chunk = std::min<size_t>(65535, raw_size - pos);
            const bool is_last = (pos + chunk >= raw_size);
            zlib_data.push_back(is_last ? 0x01u : 0x00u);
            const uint16_t len = (uint16_t)chunk;
            const uint16_t nlen = (uint16_t)(~len);
            zlib_data.push_back((uint8_t)(len & 0xFFu));
            zlib_data.push_back((uint8_t)((len >> 8) & 0xFFu));
            zlib_data.push_back((uint8_t)(nlen & 0xFFu));
            zlib_data.push_back((uint8_t)((nlen >> 8) & 0xFFu));
            zlib_data.insert(zlib_data.end(), raw.data() + pos, raw.data() + pos + chunk);
            pos += chunk;
        }

        // Adler-32 checksum over raw scanline bytes
        uint32_t s1 = 1u;
        uint32_t s2 = 0u;
        for (size_t i = 0; i < raw_size; i++) {
            s1 = (s1 + raw[i]) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        append_be32(zlib_data, (s2 << 16) | s1);

        // Assemble final PNG byte stream
        std::vector<uint8_t> png;
        png.reserve(zlib_data.size() + 64);
        static const uint8_t kPngSig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
        png.insert(png.end(), kPngSig, kPngSig + 8);

        std::vector<uint8_t> ihdr;
        append_be32(ihdr, (uint32_t)width);
        append_be32(ihdr, (uint32_t)height);
        ihdr.push_back(8u); // bit depth
        ihdr.push_back(6u); // color type: RGBA
        ihdr.push_back(0u); // compression method
        ihdr.push_back(0u); // filter method
        ihdr.push_back(0u); // interlace method
        append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());
        append_png_chunk(png, "IDAT", zlib_data.data(), zlib_data.size());
        append_png_chunk(png, "IEND", nullptr, 0);

        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) {
            if (err_out) {
                *err_out = fmt::format("Failed to open '{}' for writing.", path);
            }
            return false;
        }
        const size_t written = fwrite(png.data(), 1, png.size(), fp);
        fclose(fp);
        if (written != png.size()) {
            if (err_out) {
                *err_out = fmt::format("Short write while saving '{}'.", path);
            }
            return false;
        }
        return true;
    }

    ImageExportFormat detect_image_export_format(const std::string &path)
    {
        std::string ext = std::filesystem::path(path).extension().string();
        for (char &c : ext) {
            c = (char)tolower((unsigned char)c);
        }
        if (ext == ".bmp") {
            return ImageExportFormat::bmp;
        }
        if (ext == ".tga") {
            return ImageExportFormat::tga;
        }
        if (ext == ".ppm") {
            return ImageExportFormat::ppm;
        }
        if (ext == ".pdf") {
            return ImageExportFormat::pdf;
        }
        return ImageExportFormat::png;
    }

    bool write_rgba_bmp(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        if (width <= 0 || height <= 0 || !rgba_top_down) {
            if (err_out) {
                *err_out = "Invalid image dimensions or null pixel buffer.";
            }
            return false;
        }

        const size_t row_stride = ((size_t)width * 3 + 3) & ~size_t(3);
        const size_t pixel_bytes = row_stride * (size_t)height;
        const size_t file_size = 54 + pixel_bytes;

        std::vector<uint8_t> bmp;
        bmp.reserve(file_size);
        // BITMAPFILEHEADER (14 bytes)
        bmp.push_back('B');
        bmp.push_back('M');
        append_le32(bmp, (uint32_t)file_size);
        append_le16(bmp, 0u);
        append_le16(bmp, 0u);
        append_le32(bmp, 54u);
        // BITMAPINFOHEADER (40 bytes)
        append_le32(bmp, 40u);
        append_le32(bmp, (uint32_t)width);
        append_le32(bmp, (uint32_t)height); // positive height = bottom-up rows
        append_le16(bmp, 1u);
        append_le16(bmp, 24u);
        append_le32(bmp, 0u);
        append_le32(bmp, (uint32_t)pixel_bytes);
        append_le32(bmp, 2835u); // 72 DPI
        append_le32(bmp, 2835u);
        append_le32(bmp, 0u);
        append_le32(bmp, 0u);

        const size_t pad = row_stride - (size_t)width * 3;
        for (int y = height - 1; y >= 0; y--) {
            const uint8_t *row = rgba_top_down + (size_t)y * (size_t)width * 4;
            for (int x = 0; x < width; x++) {
                bmp.push_back(row[(size_t)x * 4 + 2]); // B
                bmp.push_back(row[(size_t)x * 4 + 1]); // G
                bmp.push_back(row[(size_t)x * 4 + 0]); // R
            }
            for (size_t p = 0; p < pad; p++) {
                bmp.push_back(0u);
            }
        }

        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) {
            if (err_out) {
                *err_out = fmt::format("Failed to open '{}' for writing.", path);
            }
            return false;
        }
        const size_t written = fwrite(bmp.data(), 1, bmp.size(), fp);
        fclose(fp);
        if (written != bmp.size()) {
            if (err_out) {
                *err_out = fmt::format("Short write while saving '{}'.", path);
            }
            return false;
        }
        return true;
    }

    bool write_rgba_tga(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        if (width <= 0 || height <= 0 || !rgba_top_down) {
            if (err_out) {
                *err_out = "Invalid image dimensions or null pixel buffer.";
            }
            return false;
        }

        std::vector<uint8_t> tga;
        tga.reserve(18 + (size_t)width * (size_t)height * 4);
        // 18-byte uncompressed true-color TGA header (top-left origin)
        tga.push_back(0u); // ID length
        tga.push_back(0u); // Color map type
        tga.push_back(2u); // Image type: uncompressed RGB/RGBA
        for (int i = 0; i < 5; i++) {
            tga.push_back(0u); // Color map spec
        }
        append_le16(tga, 0u);
        append_le16(tga, 0u);
        append_le16(tga, (uint16_t)width);
        append_le16(tga, (uint16_t)height);
        tga.push_back(32u);   // Bits per pixel
        tga.push_back(0x28u); // Top-left origin + 8 alpha bits

        const size_t npix = (size_t)width * (size_t)height;
        for (size_t i = 0; i < npix; i++) {
            tga.push_back(rgba_top_down[i * 4 + 2]); // B
            tga.push_back(rgba_top_down[i * 4 + 1]); // G
            tga.push_back(rgba_top_down[i * 4 + 0]); // R
            tga.push_back(rgba_top_down[i * 4 + 3]); // A
        }

        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) {
            if (err_out) {
                *err_out = fmt::format("Failed to open '{}' for writing.", path);
            }
            return false;
        }
        const size_t written = fwrite(tga.data(), 1, tga.size(), fp);
        fclose(fp);
        if (written != tga.size()) {
            if (err_out) {
                *err_out = fmt::format("Short write while saving '{}'.", path);
            }
            return false;
        }
        return true;
    }

    bool write_rgba_ppm(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        if (width <= 0 || height <= 0 || !rgba_top_down) {
            if (err_out) {
                *err_out = "Invalid image dimensions or null pixel buffer.";
            }
            return false;
        }

        const std::string header = fmt::format("P6\n{} {}\n255\n", width, height);
        std::vector<uint8_t> rgb;
        rgb.reserve(header.size() + (size_t)width * (size_t)height * 3);
        rgb.insert(rgb.end(), header.begin(), header.end());

        const size_t npix = (size_t)width * (size_t)height;
        for (size_t i = 0; i < npix; i++) {
            rgb.push_back(rgba_top_down[i * 4 + 0]);
            rgb.push_back(rgba_top_down[i * 4 + 1]);
            rgb.push_back(rgba_top_down[i * 4 + 2]);
        }

        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) {
            if (err_out) {
                *err_out = fmt::format("Failed to open '{}' for writing.", path);
            }
            return false;
        }
        const size_t written = fwrite(rgb.data(), 1, rgb.size(), fp);
        fclose(fp);
        if (written != rgb.size()) {
            if (err_out) {
                *err_out = fmt::format("Short write while saving '{}'.", path);
            }
            return false;
        }
        return true;
    }

    bool write_rgba_pdf(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        if (width <= 0 || height <= 0 || !rgba_top_down) {
            if (err_out) {
                *err_out = "Invalid image dimensions or null pixel buffer.";
            }
            return false;
        }

        // Convert top-down RGBA to RGB bytes for PDF DeviceRGB image XObject
        const size_t npix = (size_t)width * (size_t)height;
        std::vector<uint8_t> rgb(npix * 3);
        for (size_t i = 0; i < npix; i++) {
            rgb[i * 3 + 0] = rgba_top_down[i * 4 + 0];
            rgb[i * 3 + 1] = rgba_top_down[i * 4 + 1];
            rgb[i * 3 + 2] = rgba_top_down[i * 4 + 2];
        }

        // Page dimensions in PDF points (72 pt/in, scaled so width is 612 pt)
        const double page_w = 612.0;
        const double page_h = page_w * ((double)height / (double)width);

        std::string pdf;
        pdf.reserve(rgb.size() + 2048);
        pdf += "%PDF-1.4\n%\xE2\xE3\xCF\xD3\n";

        size_t offsets[6] = { 0 };
        // Object 1: Catalog
        offsets[1] = pdf.size();
        pdf += "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n";

        // Object 2: Pages
        offsets[2] = pdf.size();
        pdf += "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n";

        // Object 3: Page
        offsets[3] = pdf.size();
        pdf += fmt::format("3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {:.2f} {:.2f}] /Resources << /XObject << /Im0 4 0 R >> >> /Contents 5 0 R >>\nendobj\n", page_w, page_h);

        // Object 4: Image XObject (uncompressed DeviceRGB raster)
        offsets[4] = pdf.size();
        pdf += fmt::format("4 0 obj\n<< /Type /XObject /Subtype /Image /Width {} /Height {} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length {} >>\nstream\n", width, height, rgb.size());
        pdf.append((const char *)rgb.data(), rgb.size());
        pdf += "\nendstream\nendobj\n";

        // Object 5: Page content stream placing Im0 across the full MediaBox
        const std::string content = fmt::format("q\n{:.2f} 0 0 {:.2f} 0 0 cm\n/Im0 Do\nQ\n", page_w, page_h);
        offsets[5] = pdf.size();
        pdf += fmt::format("5 0 obj\n<< /Length {} >>\nstream\n{}endstream\nendobj\n", content.size(), content);

        // Cross-reference table
        const size_t xref_offset = pdf.size();
        pdf += "xref\n0 6\n0000000000 65535 f \n";
        for (int obj = 1; obj <= 5; obj++) {
            pdf += fmt::format("{:010d} 00000 n \n", (int)offsets[obj]);
        }
        pdf += fmt::format("trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n", xref_offset);

        FILE *fp = fopen(path.c_str(), "wb");
        if (!fp) {
            if (err_out) {
                *err_out = fmt::format("Failed to open '{}' for writing.", path);
            }
            return false;
        }
        const size_t written = fwrite(pdf.data(), 1, pdf.size(), fp);
        fclose(fp);
        if (written != pdf.size()) {
            if (err_out) {
                *err_out = fmt::format("Short write while saving '{}'.", path);
            }
            return false;
        }
        return true;
    }

    bool write_rgba_image(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out)
    {
        switch (detect_image_export_format(path)) {
        case ImageExportFormat::bmp:
            return write_rgba_bmp(path, width, height, rgba_top_down, err_out);
        case ImageExportFormat::tga:
            return write_rgba_tga(path, width, height, rgba_top_down, err_out);
        case ImageExportFormat::ppm:
            return write_rgba_ppm(path, width, height, rgba_top_down, err_out);
        case ImageExportFormat::pdf:
            return write_rgba_pdf(path, width, height, rgba_top_down, err_out);
        case ImageExportFormat::png:
        default:
            return write_rgba_png(path, width, height, rgba_top_down, err_out);
        }
    }
} // namespace TWIST::Gui
