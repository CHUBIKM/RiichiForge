#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <thread>
#include <vector>

#include "riichi/game.hpp"

namespace {

struct RunStats {
    std::uint64_t hands = 0;
    std::uint64_t decisions = 0;
    bool failed = false;
};

bool parse_unsigned(const char* argument, std::uint64_t& value) {
    const std::string_view text{argument};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    return result.ec == std::errc{} && result.ptr == text.data() + text.size();
}

RunStats run_hand(const riichi::RuleProfile& profile, std::uint64_t seed) {
    riichi::Game game{profile};
    game.reset_match(seed);
    RunStats stats{};
    for (std::uint16_t step = 0; step < 256 && game.phase() != riichi::Phase::Finished; ++step) {
        if (game.phase() == riichi::Phase::Discard) {
            const auto actions = game.legal_turn_actions();
            const auto discard = std::find_if(actions.begin(), actions.end(), [](const riichi::TurnAction& action) {
                return action.kind == riichi::TurnActionKind::Discard;
            });
            if (discard == actions.end() || !game.apply_turn_action(game.current_player(), *discard)) {
                stats.failed = true;
                return stats;
            }
            ++stats.decisions;
        } else {
            if (!game.resolve_reactions({})) {
                stats.failed = true;
                return stats;
            }
        }
    }
    stats.hands = game.phase() == riichi::Phase::Finished ? 1 : 0;
    stats.failed = stats.hands == 0;
    return stats;
}

}  // namespace

int main(int argc, char** argv) {
    constexpr std::uint64_t max_workers = 256;
    if (argc == 2 && std::string_view{argv[1]} == "--help") {
        std::cout << "Usage: riichi_bench [hands (>0)] [workers (0=auto, 1..256)]\n"
                     "Even hand indices use four-player rules; odd indices use three-player rules.\n";
        return 0;
    }
    std::uint64_t hands = 1000;
    std::uint64_t requested_workers = 0;
    if (argc > 3 || (argc > 1 && !parse_unsigned(argv[1], hands)) || hands == 0 ||
        (argc > 2 && !parse_unsigned(argv[2], requested_workers)) || requested_workers > max_workers) {
        std::cerr << "Invalid arguments. Usage: riichi_bench [hands (>0)] [workers (0=auto, 1..256)]\n";
        return 2;
    }
    const auto hardware_workers = std::thread::hardware_concurrency();
    const auto worker_count = static_cast<std::uint32_t>(
        std::min(hands, requested_workers == 0
                            ? std::min(max_workers, static_cast<std::uint64_t>(hardware_workers == 0 ? 1U : hardware_workers))
                            : requested_workers));

    std::atomic<std::uint64_t> next_hand{0};
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> decisions{0};
    std::atomic<std::uint64_t> four_player_hands{0};
    std::atomic<std::uint64_t> three_player_hands{0};
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve(worker_count);

    const auto started = std::chrono::steady_clock::now();
    for (std::uint32_t worker = 0; worker < worker_count; ++worker) {
        workers.emplace_back([hands, &next_hand, &completed, &decisions, &four_player_hands, &three_player_hands, &failed] {
            while (true) {
                const auto index = next_hand.fetch_add(1, std::memory_order_relaxed);
                if (index >= hands) {
                    return;
                }
                // Assign rules to the sample, so thread scheduling cannot change the workload.
                const auto profile = index % 2 == 0 ? riichi::RuleProfile::mahjong_soul_four_player()
                                                   : riichi::RuleProfile::mahjong_soul_three_player();
                const auto stats = run_hand(profile, 0x9E3779B97F4A7C15ULL + index);
                if (stats.failed) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
                completed.fetch_add(stats.hands, std::memory_order_relaxed);
                decisions.fetch_add(stats.decisions, std::memory_order_relaxed);
                (index % 2 == 0 ? four_player_hands : three_player_hands)
                    .fetch_add(stats.hands, std::memory_order_relaxed);
            }
        });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const auto hand_rate = static_cast<double>(completed.load()) / elapsed;
    const auto decision_rate = static_cast<double>(decisions.load()) / elapsed;

    std::cout << "hands=" << completed.load() << " decisions=" << decisions.load() << " workers=" << worker_count
              << " four_player_hands=" << four_player_hands.load() << " three_player_hands=" << three_player_hands.load()
              << " seconds=" << elapsed << " hands_per_second=" << hand_rate
              << " decisions_per_second=" << decision_rate << '\n';
    return failed.load() || completed.load() != hands ? 1 : 0;
}
