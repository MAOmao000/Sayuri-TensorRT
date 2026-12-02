#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

// Get current date/time, format is YYYY-MM-DD-HH:mm:ss
const std::string CurrentDateTime();

// Return a unique time-based hash.
std::uint64_t GetTimeHash();

class Timer {
public:
    Timer();
    void Clock();

    int GetDurationSeconds() const;
    int GetDurationMilliseconds() const;
    int GetDurationMicroseconds() const;

    float GetDuration() const;

private:
    std::chrono::steady_clock::time_point clock_time_;
};
