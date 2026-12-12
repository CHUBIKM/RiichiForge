#pragma once

#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace riichi::test {

using TestFunction = void (*)();

struct TestCase {
    std::string name;
    TestFunction function = nullptr;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* name, TestFunction function) {
        registry().push_back(TestCase{.name = name, .function = function});
    }
};

inline int run_all() {
    std::size_t failures = 0;
    for (const auto& test : registry()) {
        try {
            test.function();
            std::cout << "[PASS] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << test.name << ": " << error.what() << '\n';
        }
    }
    std::cout << registry().size() << " tests, " << failures << " failures\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace riichi::test

#define RIICHI_TEST(name)                                       \
    static void name();                                         \
    static ::riichi::test::Registrar name##_registrar{#name, name}; \
    static void name()

#define RIICHI_REQUIRE(condition)                                                      \
    do {                                                                               \
        if (!(condition)) {                                                            \
            throw std::runtime_error(std::string{"requirement failed: "} + #condition); \
        }                                                                              \
    } while (false)

#define RIICHI_REQUIRE_EQ(left, right) RIICHI_REQUIRE((left) == (right))
