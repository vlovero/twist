#pragma once

#include "gui/gui_types.h"
#include <deque>
#include <string>

namespace TWIST::Gui
{
    /// @brief Bottom-dock job progress bar, live telemetry banner, and scrollable console log.
    class ConsolePanel
    {
    public:
        ConsolePanel() = default;

        /// @brief Append a log entry, keeping the buffer bounded.
        void addLog(const std::string &text, bool is_error = false);

        /// @brief Render the Progress & Console panel. Returns true if the user clicked Stop.
        bool draw(JobState state, JobKind kind, const ProgressEvent &progress, double elapsed_seconds);

        void clear()
        {
            m_logs.clear();
        }

    private:
        static constexpr size_t kMaxLogEntries = 2000;
        std::deque<LogEntry> m_logs;
        bool m_auto_scroll = true;
        bool m_scroll_to_bottom = false;
    };
} // namespace TWIST::Gui
