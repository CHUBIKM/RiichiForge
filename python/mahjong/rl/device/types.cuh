// Small, allocation-free vocabulary for the shared C++ rules in NVRTC.
// No declarations are added to the C++ standard namespace.
#pragma once
namespace riichi::gpu_types {
using uint8_t = unsigned char;
using int8_t = signed char;
using uint16_t = unsigned short;
using uint32_t = unsigned int;
using int32_t = int;
using int64_t = long long;
using uint64_t = unsigned long long;
using size_t = ::size_t;

template <class T, size_t N> struct array {
    T values[N];
    constexpr T *data() { return values; }
    constexpr const T *data() const { return values; }
    constexpr T *begin() { return data(); }
    constexpr T *end() { return data() + N; }
    constexpr const T *begin() const { return data(); }
    constexpr const T *end() const { return data() + N; }
    constexpr size_t size() const { return N; }
    constexpr T &operator[](size_t i) { return values[i]; }
    constexpr const T &operator[](size_t i) const { return values[i]; }
    constexpr void fill(const T &v) {
        for (auto &x : values)
            x = v;
    }
    constexpr bool operator==(const array &) const = default;
};

template <class T, size_t Extent = 0> struct span {
    T *p;
    size_t n;
    constexpr span(T *ptr, size_t count) : p(ptr), n(count) {}
    constexpr span() : p(nullptr), n(0) {}
    template <class U> constexpr span(span<U> other) : p(other.p), n(other.n) {}
    constexpr T *begin() const { return p; }
    constexpr T *end() const { return p + n; }
    constexpr T &operator[](size_t i) const { return p[i]; }
    constexpr size_t size() const { return n; }
    constexpr bool empty() const { return !n; }
};

struct empty_t {};
constexpr empty_t nullopt{};
template <class T> struct optional {
    T val{};
    bool present = false;
    constexpr optional() = default;
    constexpr optional(empty_t) {}
    constexpr optional(T t) : val(t), present(true) {}
    constexpr explicit operator bool() const { return present; }
    constexpr bool has_value() const { return present; }
    constexpr const T &operator*() const { return val; }
    constexpr const T &value() const { return val; }
    constexpr const T *operator->() const { return &val; }
};

template <size_t N> struct bitset {
    static_assert(N <= 64);
    uint64_t bits = 0;
    void reset() { bits = 0; }
    void set(size_t i) { bits |= 1ULL << i; }
    bool test(size_t i) const { return (bits >> i) & 1ULL; }
    bool any() const { return bits != 0; }
    bool operator==(const bitset &) const = default;
};

template <class T> void swap(T &a, T &b) {
    T t = a;
    a = b;
    b = t;
}
template <class I, class V> I find(I p, I end, const V &v) {
    while (p != end && !(*p == v))
        ++p;
    return p;
}
template <class I, class F> bool any_of(I p, I end, F f) {
    for (; p != end; ++p)
        if (f(*p))
            return true;
    return false;
}
template <class I, class F> bool none_of(I p, I end, F f) { return !any_of(p, end, f); }
template <class I, class F> bool all_of(I p, I end, F f) {
    for (; p != end; ++p)
        if (!f(*p))
            return false;
    return true;
}
template <class I, class F> void sort(I begin, I end, F before) {
    for (I p = begin; p != end; ++p)
        for (I q = p; q != begin && before(*q, *(q - 1)); --q)
            swap(*q, *(q - 1));
}
} // namespace riichi::gpu_types
namespace riichi {
namespace std = gpu_types;
}
