#pragma once
#include "device/vector.cuh"

namespace riichi_py {
namespace py = pybind11;

template <typename T> const T *input(const py::array &a, py::ssize_t n, int width = 0) {
    if (!a.dtype().is(py::dtype::of<T>()) || !(a.flags() & py::array::c_style) ||
        a.ndim() != (width ? 2 : 1) || a.shape(0) != n || (width && a.shape(1) != width) ||
        reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T))
        throw py::value_error("invalid batch input dtype, shape or layout");
    return static_cast<const T *>(a.data());
}

class CpuBatch {
    using Lane = riichi::MahjaxLane;
    std::vector<Lane> lanes_;
    int n_, workers_, soul_, length_;

    template <typename F> py::tuple output(F change) {
        py::array_t<int> frames({n_, 96}), stats({n_, 32});
        auto *f = reinterpret_cast<unsigned *>(frames.mutable_data());
        auto *s = stats.mutable_data();
        {
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers_) if (workers_ > 1) schedule(static)
#endif
            for (int i = 0; i < n_; ++i) {
                change(lanes_[i], i);
                riichi::public_row(lanes_[i], f + 96 * i, s + 32 * i);
            }
        }
        return py::make_tuple(frames, stats);
    }

  public:
    CpuBatch(int n, int workers, bool soul, int length)
        : n_(n), workers_(workers), soul_(soul), length_(length) {
        if (n < 1 || n > 65536 || workers < 1 || workers > 256 || (length != 1 && length != 4 && length != 8))
            throw py::value_error("bad batch configuration");
        lanes_.resize(n_);
        for (int i = 0; i < n_; ++i)
            riichi::start_lane(lanes_[i], i, n_, 0, false, soul_, length_, nullptr, nullptr);
    }
    py::tuple reset(std::uint64_t seed, bool advance, py::array mask, std::optional<py::array> deck,
                    std::optional<py::array> dealer) {
        auto *m = input<bool>(mask, n_);
        auto *d = deck ? input<signed char>(*deck, n_, 136) : nullptr;
        auto *p = dealer ? input<int>(*dealer, n_) : nullptr;
        for (int i = 0; i < n_; ++i) {
            if (p && (p[i] < 0 || p[i] > 3))
                throw py::value_error("invalid dealer");
            if (!d)
                continue;
            int counts[37] = {};
            for (int j = 0; j < 136; ++j) {
                int k = d[i * 136 + j];
                if (k < 0 || k > 36)
                    throw py::value_error("invalid tile");
                ++counts[k];
            }
            for (int k = 0; k < 37; ++k)
                if (counts[k] != (k >= 34 ? 1 : k == 4 || k == 13 || k == 22 ? 3 : 4))
                    throw py::value_error("invalid deck inventory");
        }
        return output([&](Lane &l, int i) {
            if (m[i])
                riichi::start_lane(l, i, n_, seed, advance, soul_, length_, d, p);
        });
    }
    py::tuple step(py::array actions, int limit) {
        auto *a = input<std::int64_t>(actions, n_);
        return output([&](Lane &l, int i) { riichi::step_lane(l, a[i], limit); });
    }
    py::array_t<int> privileged() const {
        py::array_t<int> x({n_, 182});
        for (int i = 0; i < n_; ++i)
            riichi::privileged_row(lanes_[i], x.mutable_data() + 182 * i);
        return x;
    }
    py::array_t<float> policy_observation() const {
        py::array_t<float> x({n_, 34, 64});
        float *dst = x.mutable_data();
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers_) if (workers_ > 1) schedule(static)
#endif
        for (int i = 0; i < n_; ++i) {
            const auto &l = lanes_[i];
            auto *ptr = dst + i * riichi::kObservationSize;
            if (l.error || l.match.finished()) {
                std::fill_n(ptr, riichi::kObservationSize, 0.f);
                continue;
            }
            auto v = riichi::observe_seat(l.match.game(), l.seat);
            riichi::encode_observation(
                v, std::span<float, riichi::kObservationSize>{ptr, riichi::kObservationSize}, true);
        }
        return x;
    }
    CpuBatch snapshot() const { return *this; }
    py::tuple observe() {
        return output([](Lane &, int) {});
    }
};

inline void bind_vector(py::module_ &m) {
    py::class_<CpuBatch>(m, "_CpuBatch")
        .def(py::init<int, int, bool, int>())
        .def("reset", &CpuBatch::reset)
        .def("step", &CpuBatch::step)
        .def("observe", &CpuBatch::observe)
        .def("policy_observation", &CpuBatch::policy_observation)
        .def("snapshot", &CpuBatch::snapshot)
        .def("privileged", &CpuBatch::privileged);
}
} // namespace riichi_py
