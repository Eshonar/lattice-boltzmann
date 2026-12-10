// Error text of the calling thread, behind fxk_last_error(). Host only.
#pragma once

#include <cstdarg>
#include <cstdio>

namespace fxk {

inline char* error_buffer() {
    thread_local char text[256] = "";
    return text;
}

// Stores the formatted text and returns `code`.
inline int set_error(int code, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error_buffer(), 256, fmt, args);
    va_end(args);
    return code;
}

} // namespace fxk
