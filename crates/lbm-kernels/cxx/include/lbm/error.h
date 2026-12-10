// Per-thread error message behind lbm_last_error(). Host only.
#pragma once

#include <cstdarg>
#include <cstdio>

namespace lbm {

inline char* error_buffer() {
    static thread_local char buf[512] = {0};
    return buf;
}

inline int set_error(int code, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error_buffer(), 512, fmt, args);
    va_end(args);
    return code;
}

} // namespace lbm
