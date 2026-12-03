// Debug log: %TEMP%\ProNoise.log. Always written for start-up and errors; one
// line per rendered frame only with "Write debug log" on.
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#include "ProNoiseParams.h"

#include <cstdarg>
#include <cstdio>
#include <mutex>
#include <string>

namespace pn
{
namespace
{
std::mutex gLogMutex;
int gLogLines = 0;
constexpr int kMaxLogLines = 5000;

std::wstring LogPath()
{
    wchar_t dir[MAX_PATH + 1] = {0};
    const DWORD n = GetTempPathW(MAX_PATH + 1, dir);
    if (n == 0 || n > MAX_PATH)
        return {};
    return std::wstring(dir) + L"ProNoise.log";
}
} // namespace

void Log(const char* fmt, ...)
{
    std::lock_guard<std::mutex> lock(gLogMutex);
    if (gLogLines > kMaxLogLines)
        return;
    static const std::wstring path = LogPath();
    if (path.empty())
        return;
    FILE* f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"a") != 0 || !f)
        return;
    SYSTEMTIME st;
    GetLocalTime(&st);
    fprintf(f, "%02d:%02d:%02d.%03d [t%05lu] ", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds,
            GetCurrentThreadId() % 100000);
    if (gLogLines == kMaxLogLines)
        // say so, rather than leave a log that just ends
        fprintf(f, "log limit reached (%d lines this session): nothing more is written until the host restarts",
                kMaxLogLines);
    else
    {
        va_list ap;
        va_start(ap, fmt);
        vfprintf(f, fmt, ap);
        va_end(ap);
    }
    fputc('\n', f);
    fclose(f);
    ++gLogLines;
}

} // namespace pn
