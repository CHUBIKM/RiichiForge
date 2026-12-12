#pragma once

#include <cstdint>
#include <span>

namespace riichi {
// Base-5 codes for nine suited ranks and seven honors; then the two small
// convolution tables. Only the standard 4-player inventory is represented.
inline constexpr std::size_t kSuitedCodes = 1953125;
inline constexpr std::size_t kHonorCodes = 78125;
inline constexpr std::size_t kDiscardTableSize = kSuitedCodes + kHonorCodes + 50 + 9;
void fill_discard_tables(std::span<std::uint64_t, kDiscardTableSize> out);
}
