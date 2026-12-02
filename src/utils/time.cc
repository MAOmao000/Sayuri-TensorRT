#include "utils/time.h"

#include <cstdio>
#include <cstring>
#include <ctime>
#include <iostream>
#include <random>

const std::string CurrentDateTime() {
    time_t now = time(0);
    struct tm tstruct {};
    char buf[80];
#ifdef WIN32
    localtime_s(&tstruct, &now);
#else
    localtime_r(&now, &tstruct);
#endif
    strftime(buf, sizeof(buf), "%Y-%m-%d-%X", &tstruct);

    return buf;
}

std::uint64_t GetTimeHash() {
    const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::high_resolution_clock::now().time_since_epoch())
                            .count();
    std::random_device rd;
    const std::uint64_t seed = static_cast<std::uint64_t>(now_ns) ^
                               (static_cast<std::uint64_t>(rd()) << 32) ^
                               static_cast<std::uint64_t>(rd());
    return std::hash<std::uint64_t>{}(seed);
}

Timer::Timer() {
    Clock();
}

void Timer::Clock() {
    clock_time_ = std::chrono::steady_clock::now();
}

int Timer::GetDurationSeconds() const {
    const auto end_time = std::chrono::steady_clock::now();
    const auto seconds =
        std::chrono::duration_cast<std::chrono::seconds>(end_time - clock_time_).count();
    return seconds;
}

int Timer::GetDurationMilliseconds() const {
    const auto end_time = std::chrono::steady_clock::now();
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(end_time - clock_time_).count();
    return milliseconds;
}

int Timer::GetDurationMicroseconds() const {
    const auto end_time = std::chrono::steady_clock::now();
    const auto microseconds =
        std::chrono::duration_cast<std::chrono::microseconds>(end_time - clock_time_).count();
    return microseconds;
}

float Timer::GetDuration() const {
    const auto seconds = GetDurationSeconds();
    const auto milliseconds = GetDurationMilliseconds();
    if (seconds == (milliseconds / 1000)) {
        return static_cast<float>(milliseconds) / 1000.f;
    } else {
        return static_cast<float>(seconds);
    }
}
