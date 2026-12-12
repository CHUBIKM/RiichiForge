// Privileged interfaces deliberately live outside the public mahjong_core module.
#include <algorithm>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include "riichi/game.hpp"

namespace py = pybind11;

PYBIND11_MODULE(mahjong_training, m) {
    py::module_::import("mahjong_core");
    m.attr("ORACLE_VERSION") = 1;
    m.def("get_oracle_matrix", [](const riichi::Game& game, py::array out, std::uint8_t seat) {
        if (seat >= game.profile().player_count || !game.profile().is_valid()) {
            throw py::value_error("invalid oracle seat/profile");
        }
        if (!out.dtype().is(py::dtype::of<float>()) || out.ndim() != 2 ||
            out.shape(0) != 16 || out.shape(1) != 34 || !out.writeable() ||
            !(out.flags() & py::array::c_style)) {
            throw py::value_error("oracle out must be writable C-contiguous native float32 [16,34]");
        }
        auto* ptr = static_cast<float*>(out.mutable_data());
        if (reinterpret_cast<std::uintptr_t>(ptr) % alignof(float)) {
            throw py::value_error("unaligned oracle buffer");
        }
        std::fill(ptr, ptr + 16*34, 0.0F);
        for (std::uint8_t relative = 1; relative < game.profile().player_count; ++relative) {
            const auto player = static_cast<std::uint8_t>((seat + relative) % game.profile().player_count);
            const auto counts = riichi::tile_counts(game.player(player).concealed.span());
            for (int k = 0; k < 4; ++k) {
                for (int tile = 0; tile < 34; ++tile) {
                    ptr[((relative-1)*4+k)*34+tile] = counts[static_cast<std::size_t>(tile)] > k ? 1.0F : 0.0F;
                }
            }
        }
        const auto wall = game.wall().training_live_counts();
        for (int k = 0; k < 4; ++k) {
            for (int tile = 0; tile < 34; ++tile) {
                ptr[(12+k)*34+tile] = wall[static_cast<std::size_t>(tile)] > k ? 1.0F : 0.0F;
            }
        }
        return out;
    }, py::arg("game"), py::arg("out").noconvert(), py::arg("seat"));
}
