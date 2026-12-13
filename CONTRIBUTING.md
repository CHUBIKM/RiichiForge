# Contributing

[Architecture](docs/architecture.md) · [Performance guide](docs/performance.md)

Build from a source checkout with Python 3.10+, CMake 3.20+ and a C++20 compiler.

```bash
python -m pip install -e '.[rl,test]'
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
python -m pytest -q
python tools/export_public.py
python bench/figures/build.py --check
```

Rebuild the extension after changing native sources. The [CPU workflow](.github/workflows/ci.yml) tests the files listed in [the public manifest](release/public-files.txt). Add new source and test paths there in sorted order. Keep local datasets, credentials, checkpoints and generated binaries out of changes.

### Licensing and data

Submit work you can contribute under the [MIT license](LICENSE). Identify any third-party material, its source, license and changes. Preserve required notices and update [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE) where applicable. Use synthetic fixtures in tests. Keep game records, indices, player identifiers, weights and private trajectories out of commits, issues and CI logs. See [Tenhou data use](docs/data-usage.md).

### Rule changes

Specify the profile and provide a minimal hand or deterministic seed. Include the acting seat, legal actions, chosen action and expected outcome. Add a regression test for the affected profile and check the default profile. If CPU and CUDA diverge, report the first mismatching field and step.

### Performance changes

Report the device, precision, batch size, rule profile, policy, warm-up, repetitions and counted decisions. Separate environment, rollout and learner costs. Include a correctness check and mention skipped hardware tests. For a shared learner comparison, attach the trajectory and post-update hashes.

Keep a pull request focused on one reviewable change. For a bug report, remove user names, local paths and unrelated game history from logs.
