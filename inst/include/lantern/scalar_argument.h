#pragma once

#include <cstddef>
#include <cstdint>

// Optional versioned ABI for primitive scalar arguments. The caller supplies
// aligned storage; Lantern owns the C++ type and its construction/destruction.
namespace lantern_scalar_argument {
enum class Kind : std::int32_t { Integer, Double, Logical };
using Construct = bool (*)(void*, std::size_t, Kind, std::int64_t, double);
using Destroy = void (*)(void*);
}  // namespace lantern_scalar_argument
