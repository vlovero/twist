#pragma once

#include "imgui.h"
#include "implot.h"
#include <cstdint>
#include <string>
#include <vector>

namespace TWIST::Gui
{
    /// @brief Active mouse interaction mode for an ImPlot canvas (mirrors matplotlib toolbar modes).
    enum class PlotInteractionMode : int
    {
        pan = 0,
        zoom_rect
    };

    /// @brief Axis limits snapshot stored in a plot's navigation history stack.
    struct PlotLimitsRect
    {
        double x_min = 0.0;
        double x_max = 1.0;
        double y_min = 0.0;
        double y_max = 1.0;
        bool valid = false;

        /// @brief Return true if two limit rectangles match within a small relative tolerance.
        bool approxEquals(const PlotLimitsRect &other) const;
    };

    /// @brief Screen-space rectangle (ImGui window coordinates) to capture when saving a figure.
    struct PlotCaptureRegion
    {
        float x = 0.0f;
        float y = 0.0f;
        float width = 0.0f;
        float height = 0.0f;
        bool valid = false;
    };

    /// @brief Per-frame coordination state shared between GuiApp and plot panels.
    struct PlotShortcutFrameState
    {
        bool any_plot_hovered = false;
        bool prev_any_plot_hovered = false;
        bool request_save_figure = false;
        PlotCaptureRegion capture_region;
    };

    /// @brief Reusable per-plot controller implementing matplotlib-compatible keyboard shortcuts and view history.
    ///
    /// Supported shortcuts when the plot is hovered (or its window is focused and no other plot is hovered):
    /// - `h`, `r`, `Home`: Reset view to auto-fit (Home)
    /// - `Left`, `c`, `Backspace`, Mouse Back: Back to previous view
    /// - `Right`, `v`, Mouse Forward: Forward to next view
    /// - `p`: Toggle Pan mode (left-drag pans; hold `x` or `y` to constrain axis)
    /// - `o`: Toggle Zoom-to-Rectangle mode (left-drag zooms to box; hold `x` or `y` to constrain axis)
    /// - `g`: Toggle major grid lines
    /// - `G` (`Shift+g`): Toggle minor grid lines
    /// - `l`: Toggle Y-axis logarithmic scale
    /// - `k`, `L` (`Shift+l`): Toggle X-axis logarithmic scale
    /// - `s`, `Ctrl/Cmd+S`: Save plot figure as PNG
    class PlotViewController
    {
    public:
        static constexpr size_t kMaxHistory = 64;

        PlotViewController() = default;

        /// @brief Configure whether pan/zoom and log-scale toggles are permitted on this plot.
        void configure(bool allow_pan_zoom, bool allow_log_scale);

        /// @brief Request a one-shot auto-fit (Home) on the next rendered frame.
        void requestHome();

        /// @brief Reset interaction mode, grid, log scales, and view history, then request Home.
        void resetAll();

        /// @brief Configure ImPlot's input map before BeginPlot() for the active interaction mode.
        void beginInputMap();

        /// @brief Restore ImPlot's input map after EndPlot().
        void endInputMap();

        /// @brief Call ImPlot::SetupAxes / SetupAxisScale / SetupAxesLimits with current grid, scale, and history state.
        void setupAxes(const char *x_label, const char *y_label, bool extra_autofit, ImPlotAxisFlags extra_x_flags = ImPlotAxisFlags_None, ImPlotAxisFlags extra_y_flags = ImPlotAxisFlags_None);

        /// @brief Draw subtle minor grid subdivisions when both major and minor grids are enabled.
        void drawMinorGrid() const;

        /// @brief Update view history and process per-plot matplotlib keyboard shortcuts inside BeginPlot()/EndPlot().
        void afterPlotItems(bool is_window_focused, PlotShortcutFrameState &frame_state);

        /// @brief Draw compact inline status badges (e.g. [Zoom], [Log X], [Log Y]) in a panel toolbar.
        void drawModeBadge() const;

        // State queries
        PlotInteractionMode mode() const
        {
            return m_mode;
        }
        bool isZoomRectMode() const
        {
            return m_mode == PlotInteractionMode::zoom_rect;
        }
        bool showGrid() const
        {
            return m_show_grid;
        }
        bool showMinorGrid() const
        {
            return m_show_minor_grid;
        }
        bool logX() const
        {
            return m_log_x;
        }
        bool logY() const
        {
            return m_log_y;
        }

        // Pure-logic history and toggle helpers (also used by unit tests)
        void pushHistory(const PlotLimitsRect &limits);
        bool stepBack(PlotLimitsRect &out_limits);
        bool stepForward(PlotLimitsRect &out_limits);
        bool canGoBack() const;
        bool canGoForward() const;
        size_t historySize() const
        {
            return m_history.size();
        }
        int historyCursor() const
        {
            return m_history_cursor;
        }
        void clearHistory();

        void togglePanMode();
        void toggleZoomMode();
        void toggleGrid();
        void toggleMinorGrid();
        void toggleLogX();
        void toggleLogY();

    private:
        bool m_allow_pan_zoom = true;
        bool m_allow_log_scale = true;
        PlotInteractionMode m_mode = PlotInteractionMode::pan;
        bool m_show_grid = true;
        bool m_show_minor_grid = false;
        bool m_log_x = false;
        bool m_log_y = false;

        bool m_fit_requested = false;
        bool m_apply_limits_requested = false;
        PlotLimitsRect m_pending_limits;

        std::vector<PlotLimitsRect> m_history;
        int m_history_cursor = -1;
        PlotLimitsRect m_last_observed;
        bool m_was_interacting = false;
        bool m_record_after_fit = false;

        ImPlotInputMap m_saved_input_map;
        bool m_input_map_modified = false;
    };

    /// @brief Supported raster image formats for saving plot figures.
    enum class ImageExportFormat : int
    {
        png = 0,
        bmp,
        tga,
        ppm,
        pdf
    };

    /// @brief Return a high-contrast cycle color for Tab-pinned solution overlays.
    ImVec4 pinned_solution_color(int pin_index);

    /// @brief Infer the export format from a file path's extension (defaults to PNG).
    ImageExportFormat detect_image_export_format(const std::string &path);

    /// @brief Write a top-down RGBA8 image buffer to a standard PNG file without external dependencies.
    bool write_rgba_png(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);

    /// @brief Write a top-down RGBA8 image buffer to a 24-bit Windows BMP file.
    bool write_rgba_bmp(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);

    /// @brief Write a top-down RGBA8 image buffer to an uncompressed 32-bit TGA file.
    bool write_rgba_tga(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);

    /// @brief Write a top-down RGBA8 image buffer to a binary P6 PPM file.
    bool write_rgba_ppm(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);

    /// @brief Write a top-down RGBA8 image buffer as a single-page raster-embedded PDF 1.4 file.
    bool write_rgba_pdf(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);

    /// @brief Write a top-down RGBA8 image buffer using the format inferred from @p path's extension.
    bool write_rgba_image(const std::string &path, int width, int height, const uint8_t *rgba_top_down, std::string *err_out = nullptr);
} // namespace TWIST::Gui
