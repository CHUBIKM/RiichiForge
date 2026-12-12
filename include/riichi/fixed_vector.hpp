#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <utility>

namespace riichi {

// A bounded container keeps hot rule paths allocation-free and cache-friendly.
template <typename T, std::size_t Capacity>
class FixedVector {
public:
    [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
    [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

    constexpr void clear() noexcept { size_ = 0; }

    [[nodiscard]] constexpr bool push_back(const T& value) noexcept {
        if (size_ == Capacity) {
            return false;
        }
        values_[size_++] = value;
        return true;
    }

    [[nodiscard]] constexpr bool push_back(T&& value) noexcept {
        if (size_ == Capacity) {
            return false;
        }
        values_[size_++] = static_cast<T&&>(value);
        return true;
    }

    [[nodiscard]] constexpr bool erase_at(std::size_t index) noexcept {
        if (index >= size_) {
            return false;
        }
        for (std::size_t current = index + 1; current < size_; ++current) {
            values_[current - 1] = static_cast<T&&>(values_[current]);
        }
        --size_;
        return true;
    }

    [[nodiscard]] constexpr T& operator[](std::size_t index) noexcept { return values_[index]; }
    [[nodiscard]] constexpr const T& operator[](std::size_t index) const noexcept { return values_[index]; }
    [[nodiscard]] constexpr T& back() noexcept { return values_[size_ - 1]; }
    [[nodiscard]] constexpr const T& back() const noexcept { return values_[size_ - 1]; }

    [[nodiscard]] constexpr std::span<T> span() noexcept { return {values_.data(), size_}; }
    [[nodiscard]] constexpr std::span<const T> span() const noexcept { return {values_.data(), size_}; }

    [[nodiscard]] constexpr T* begin() noexcept { return values_.data(); }
    [[nodiscard]] constexpr const T* begin() const noexcept { return values_.data(); }
    [[nodiscard]] constexpr T* end() noexcept { return values_.data() + size_; }
    [[nodiscard]] constexpr const T* end() const noexcept { return values_.data() + size_; }

private:
    std::array<T, Capacity> values_{};
    std::size_t size_ = 0;
};

}  // namespace riichi
