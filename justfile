# Brahe Build System
# Usage: just <recipe> [args...]
#
# Every recipe runs on Linux, macOS and Windows. Recipes run in `sh` on Unix
# and PowerShell on Windows, so recipe lines stick to plain commands that both
# shells parse the same way: no `&&`/`||`, `VAR=value cmd` prefixes, globbing
# or shell builtins. Platform differences are handled by just itself
# (`os_family()`, `[env]`, `require()`, `path_exists()`), and anything that
# needs real logic lives in a Python script under scripts/.
# Requires just >= 1.51.

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Use .venv python by default for script commands. Virtualenv executables live
# in .venv/Scripts (with an .exe suffix) on Windows and .venv/bin elsewhere.
scripts_dir := "scripts"
venv_bin := if os_family() == "windows" { ".venv/Scripts" } else { ".venv/bin" }
exe := if os_family() == "windows" { ".exe" } else { "" }
python := venv_bin + "/python" + exe

# Halt if uv is not on PATH. require() does the lookup inside just (its error
# names the missing executable; install uv from https://docs.astral.sh/uv/).
# The line evaluates to nothing, so no shell command runs.
_require-uv:
    @{{ if require("uv") == "" { "" } else { "" } }}

# Ensure uv is installed and .venv exists (the sync line is empty, and skipped,
# once .venv exists)
_setup: _require-uv
    @{{ if path_exists(justfile_directory() / ".venv") == "true" { "" } else { "uv sync --group dev --all-extras" } }}

# ───── Testing ─────

# Run all tests (Rust + Python) with coverage
test *flags: test-rust test-python

# Run all tests (Rust + Python) without coverage — fast iteration
test-fast *flags: test-rust-fast test-python-fast

# Update Rust crates locally
_update-rust:
    cargo update

# Mirrors test_rust.yml: instrument the core `brahe` crate → lcov.info, then
# print a terminal summary from the same profdata.

# Run Rust tests with coverage (mirrors CI test_rust.yml)
test-rust *flags: _update-rust
    cargo llvm-cov -p brahe {{flags}} --lcov --output-path lcov.info
    @cargo llvm-cov report -p brahe
    @cargo llvm-cov report -p brahe --html
    @echo "Rust coverage → lcov.info + target/llvm-cov/html/index.html"

# Run Rust tests without coverage — fast iteration
test-rust-fast *flags: _update-rust
    cargo test {{flags}}

# Mirrors test_python.yml's coverage job: instrument Rust via cargo-llvm-cov,
# rebuild with maturin, run pytest --cov → python-coverage.xml +
# python-rust-coverage.lcov. The steps share cargo-llvm-cov's environment, so
# they run in scripts/test_python_coverage.py rather than as recipe lines.

# Run Python tests with combined Python+Rust coverage (mirrors CI test_python.yml)
test-python *flags: _setup
    {{python}} {{scripts_dir}}/test_python_coverage.py {{flags}}

# Run Python tests without coverage — fast iteration
test-python-fast *flags: _setup
    uv pip install -e . --quiet
    {{python}} -m pytest tests/ -n auto --dist loadscope {{flags}}

# Run the Python examples embedded in docstrings (mirrors `cargo test --doc`)
test-python-docs *flags: _setup
    uv pip install -e . --quiet
    {{python}} -m pytest tests/test_docstring_examples.py -m docstring_examples -n auto {{flags}}

# Run integration (network) tests — Rust + Python (needs TEST_SPACETRACK_USER/PASS)
test-integration: test-integration-rust test-integration-python

# Run Rust integration tests. TEST_SPACETRACK_BASE_URL defaults to the
# for-testing endpoint (the SpaceTrack client tests `.expect()` it); override by
# exporting it yourself. TEST_SPACETRACK_USER/PASS must be set in your environment.
[env("TEST_SPACETRACK_BASE_URL", env("TEST_SPACETRACK_BASE_URL", "https://for-testing-only.space-track.org"))]
test-integration-rust *flags:
    cargo test -p brahe --features integration {{flags}}

# Run Python integration tests. Installs the `all` extra so the plot integration
# tests (matplotlib/plotly/pillow/httpx) can be collected, matching CI's --all-extras.
test-integration-python *flags: _setup
    uv pip install -e ".[all]" --quiet
    {{python}} -m pytest tests/ -v -m integration {{flags}}

# Warm every network resource the examples and plots read, once, serially.
# `setup` runs it for a fresh checkout and the CI example, plot, and docs jobs
# run it before their offline steps; run it again after editing
# .github/brahe-data-manifest.txt. Idempotent: each downloader fast-paths if
# its resource is cached, so the parallel example/plot pools never race a
# cold download.
# Pre-download network resources (Natural Earth texture, land basemap, cartopy)
[env("PYTHONPATH", scripts_dir)]
download-resources: _setup
    @{{python}} -c "from brahe.plots.texture_utils import download_natural_earth_texture; download_natural_earth_texture('50m')"
    @{{python}} -c "from brahe.plots.texture_utils import download_planet_texture; [download_planet_texture(b) for b in ('moon', 'mars', 'ceres')]"
    @{{python}} -c "from brahe.plots.basemap import get_natural_earth_land_shapefile; get_natural_earth_land_shapefile()"
    @{{python}} {{scripts_dir}}/warm_cartopy.py
    @{{python}} -c "import brahe as bh; bh.load_common_spice_kernels()"
    @{{python}} -c "import brahe as bh; bh.load_spice_kernel('mar099s')"
    @{{python}} -c "import brahe as bh; obj=bh.datasets.sbdb.SBDBClient().lookup('Ceres'); bh.load_spice_kernel('de440s'); t0=bh.Epoch.from_datetime(2015,12,1,0,0,0.0,0.0,bh.TimeSystem.TDB); t1=bh.Epoch.from_datetime(2016,3,1,0,0,0.0,0.0,bh.TimeSystem.TDB); bh.datasets.horizons.HorizonsClient().get_spk(bh.datasets.horizons.HorizonsSPKRequest.for_spkid(obj.naif_id(), t0, t1))"
    @{{python}} -c "import brahe as bh; bh.datasets.star_catalogs.get_fk5(); bh.datasets.star_catalogs.get_hipparcos()"
    @{{python}} -c "import brahe as bh; bh.datasets.icgem.download_model('moon', 'GRGM660PRIM'); bh.datasets.icgem.download_model('mars', 'ggm2bc80')"
    @{{python}} {{scripts_dir}}/seed_celestrak_cache.py

# Kept out of download-resources because it would replace a live Starlink
# manifest with the five-entry fixture; the script refuses that without --force.
# Install the committed Starlink fixtures into the brahe cache for offline examples and docs
[env("PYTHONPATH", scripts_dir)]
seed-starlink-cache *args: _setup
    @{{python}} {{scripts_dir}}/seed_starlink_cache.py {{args}}

# Refresh the committed Celestrak GP snapshots in test_assets/celestrak from
# the live API. Run when the snapshots should track current orbital data; the
# groups fetched come from .github/brahe-data-manifest.txt.
refresh-celestrak-snapshots *args: _setup
    @{{python}} {{scripts_dir}}/refresh_celestrak_snapshots.py {{args}}

# Test all documentation examples (delegates to scripts/test_examples.py)
[env("PYTHONPATH", scripts_dir)]
test-examples *args: _setup
    @{{python}} {{scripts_dir}}/test_examples.py {{args}}

# Test a specific example (delegates to scripts/test_example.py)
[env("PYTHONPATH", scripts_dir)]
test-example *args: _setup
    @{{python}} {{scripts_dir}}/test_example.py {{args}}

# ───── Coverage ─────

# No Rust instrumentation — faster than `test-python` when you only need `.py`
# line coverage.

# Run Python tests with Python-only coverage (no Rust instrumentation)
coverage-python: _setup
    uv pip install -e . --quiet
    {{python}} -m pytest tests/ --cov=brahe --cov-report=html --cov-report=xml:python-coverage.xml --cov-report=term

# ───── Profiling ─────

# One-time local development setup: uv venv (Python 3.14) + dev deps and all extras,
# pre-commit hooks, and the major SPICE kernels tests expect to be cached
# (de440s, moon_pa_de440, mar099s). Idempotent: kernel downloads fast-path
# when already cached.
setup: _require-uv
    uv venv --python 3.14 --allow-existing
    uv sync --group dev --all-extras
    uv pip install -e . --quiet
    {{venv_bin}}/pre-commit{{exe}} install
    @just download-resources
    @echo "✓ Setup complete (.venv ready, pre-commit hooks installed, data cached)"

# ───── Code Quality ─────

# Format all code (Rust + Python)
format: _setup
    cargo fmt
    uv run ruff format

# Check formatting without changes
format-check: _setup
    cargo fmt -- --check
    uv run ruff format --check

# Run linters (clippy + ruff + test labels)
lint: _setup
    cargo clippy --workspace --all-targets --all-features -- -D warnings
    uv run ruff check
    uv run scripts/check_test_labels.py

# Run linters with auto-fix
lint-fix: _setup
    cargo clippy --workspace --all-targets --all-features --fix --allow-dirty -- -D warnings
    uv run ruff check --fix
    uv run scripts/check_test_labels.py

# Check every Rust test carries #[serial] or #[parallel]
check-test-labels: _setup
    uv run scripts/check_test_labels.py

# ───── Documentation ─────

# Build documentation
docs: stubs
    uv run zensical build

# Serve documentation locally
docs-serve: stubs
    uv run zensical serve

# ───── Plots & Figures ─────

# Generate all documentation plots (delegates to scripts/make_plots.py)
[env("PYTHONPATH", scripts_dir)]
make-plots *args: _setup
    @{{python}} {{scripts_dir}}/make_plots.py {{args}}

# Generate a specific plot (delegates to scripts/make_plot.py)
[env("PYTHONPATH", scripts_dir)]
make-plot *args: _setup
    @{{python}} {{scripts_dir}}/make_plot.py {{args}}

# ───── Build & Package ─────

# Build packages for distribution (delegates to scripts/build_packages.py)
[env("PYTHONPATH", scripts_dir)]
build *args: _setup
    @{{python}} {{scripts_dir}}/build_packages.py {{args}}

# Install Python extension in development mode
install: _setup
    uv pip install -e .

# Same steps as scripts/generate_stubs.sh (which CI calls directly), written as
# recipe lines so they also run on Windows.
# Generate type stubs
stubs: _setup
    {{venv_bin}}/pyo3-stubgen{{exe}} brahe._brahe .
    {{python}} {{scripts_dir}}/add_stub_annotations.py

# ───── LSP Support ─────

# Set up LSP support (install + generate stubs)
setup-lsp: install stubs
    @echo "LSP support ready. Restart your editor/LSP server to pick up changes."

# ───── Utilities ─────

# Clean build artifacts
clean:
    cargo clean
    uv run --no-project {{scripts_dir}}/clean.py

# List all examples (delegates to scripts/list_examples.py)
[env("PYTHONPATH", scripts_dir)]
list-examples *args: _setup
    @{{python}} {{scripts_dir}}/list_examples.py {{args}}

# List all plots (delegates to scripts/list_plots.py)
[env("PYTHONPATH", scripts_dir)]
list-plots *args: _setup
    @{{python}} {{scripts_dir}}/list_plots.py {{args}}

# Show statistics about examples and plots (delegates to scripts/stats.py)
[env("PYTHONPATH", scripts_dir)]
stats: _setup
    @{{python}} {{scripts_dir}}/stats.py

# ───── Release ─────

# Set the workspace version in Cargo.toml (single source of truth for all crates)
# and mirror it into CITATION.cff
set-version version:
    uv run --no-project {{scripts_dir}}/set_version.py {{version}}
    cargo update --workspace --quiet
    @echo "✓ Set workspace version to {{version}} (Cargo.toml, Cargo.lock, CITATION.cff)"

# Regenerate the CHANGELOG.md entry for an upcoming release.
# Defaults: version from Cargo.toml, prev-tag from `git describe --tags`.
generate-changelog version="" prev_tag="":
    uv run --no-project {{scripts_dir}}/generate_changelog.py --version={{version}} --prev-tag={{prev_tag}}

# ───── Full Quality Check ─────

# Run full quality check (test + lint + format + stubs + docs)
check: test test-python-docs lint format-check stubs docs
    @echo "✓ All quality checks passed!"
