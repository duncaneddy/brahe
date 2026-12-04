# Brahe Development Guidelines

You are a principal scientist and software engineer working on the Brahe astrodynamics library. Do not give time estimates. Complete tasks thoroughly.
Check src/* for existing code patterns and functions before writing new code. Bindings for other languages (e.g., Python) are 1:1 mirrors of the Rust core. Do not add legacy layers or abstractions.

## Critical Rules
- **NEVER remove/change tests without asking** — discuss with user first
- **Use `just` commands for ALL build/test/quality tasks** — run `just --list` for all recipes
- **Minimize public API** — every design, spec and plan must list the public API it adds or changes (Rust `pub` items and trait methods, Python classes, functions and arguments) so it is approved explicitly. Add only what is strictly necessary: agreed features and convenience methods are fine, but anything that can be `pub(crate)` or private must be. Do not expose types, functions or trait methods just to connect internal pieces; prefer crate-internal code paths, including for what the Python bindings call.
- Run `just check` after changes (tests + lint + format-check + stubs + docs)
- After making breaking API changes test rust, python, examples, and plots.
- When creating a PR use the exact format in .github/pull_request_template.md. Remove any sections that do not apply. Do not add any additional sections. Use continuous lines for bullets, don't wrap or use line breaks.

## Key `just` Commands
| Command | Purpose |
|---|---|
| `just setup` | Install development dependencies and download required data files |
| `just test` | Run all Rust + Python tests with coverage (mirrors CI) |
| `just test-fast` | Run all Rust + Python tests without coverage (fast iteration) |
| `just test-rust` / `just test-python` | Run language-specific tests with coverage (mirrors CI) |
| `just test-rust-fast` / `just test-python-fast` | Run language-specific tests without coverage |
| `just test-examples` | Test all standalone doc examples |
| `just test-python-docs` | Run the Python examples embedded in docstrings |
| `just test-integration` | Run all (network-dependent) integration tests |
| `just test-example <topic>/<name> --lang python\|rust` | Test a single example |
| `just lint` / `just format` | Clippy + ruff check / format all code |
| `just docs` | Generate stubs + build documentation |
| `just docs-serve` | Serve docs locally |
| `just make-plots` / `just make-plot <name>` | Generate all / specific doc plots |
| `just stubs` | Regenerate Python type stubs |
| `just check` | Full quality gate (test + lint + format + stubs + docs) |

## Architecture (Key Principles)
- Rust core provides all functionality; Python bindings are **1:1 mirrors** (no legacy layers)
- SI base units throughout: **meters, m/s, seconds** in all public APIs (never km)
- All imports in `pymodule/mod.rs` (PyO3 constraint); exports in `mod.rs` + `brahe/*.py` `__all__`

## Code Conventions
- **Orbital elements**: `[a, e, i, raan, argp, mean_anomaly]` — meters, degrees (or randians with angle_format::RADIANS), but generally prefer degrees for tests/docs/examples
- **Geodetic order**: `(longitude, latitude, altitude)` — degrees for `PointLocation`/`PolygonLocation`
- Prefer existing library functions (`time::conversions`, `coordinates`, `orbits::keplerian`, `frames`)
- Imports always at top of file or top of module (e.g. mod tests { ... }), avoid importing at function level unless necessary.
- Fully capitalize acronyms in names (e.g., `EOP`, `TLE`, `ECI`, `ECEF`, `LLA`, `RAAN`, `ARGP`) in names with proper allow-attributes for clippy.

## Testing
- **Naming**: `test_<functionality>` or `test_<Struct>_<Trait>_<Method>`
- **Parity**: Every Rust test needs a corresponding Python test mirroring module structure
- **Tools**: `assert_abs_diff_eq!` / `pytest.approx()`, `rstest` for parameterized, `setup_global_test_eop()` for EOP
- **Integration tests**: #[cfg_attr(not(feature = "integration"), ignore)] or `@pytest.mark.integration` for tests that require network access or external API calls
- **CI-gated**: `#[cfg_attr(not(feature = "ci"), ignore)]` (Rust), `@pytest.mark.ci` (Python) for tests that require long runtimes or external API calls
- Check `conftest.py` for existing fixtures before creating new ones
- Apply `#[parallel]` or `#[serial]` to all rust tests to ensure whether they execute in parallel or serial is determined based on the testing need. Fix tests without explicit labels when found.
- Before submitting a PR run coverage tests check the generated coverage report to ensure that all new code and patch chages are covered by tests.

## Docstrings (CRITICAL)
Every new/modified function MUST have complete docs:
- **Rust**: rustdoc with `# Arguments` (include units), `# Returns`, `# Examples`. For crate-internal items (`pub(crate)` or private), `# Examples` is encouraged but not required
- **Python bindings** (`src/pymodule/*.rs`): Google-style with `Args`, `Returns`, `Example`
- **CRITICAL return type format**: Must be `Type: Description` — parser breaks without type prefix
- **Examples are executed**: every ```` ```python ```` block in a docstring runs under `just test-python-docs`; fence examples that need network access, credentials, or user-supplied files as ```` ```python {.no_run} ```` (compiled, not executed)

## Documentation (Diataxis Framework)
- **Getting Started** (`docs/getting_started/`): Simple, direct explanations of core concepts. Ref: `docs/getting_started/first_script.md`
- **Learn** (`docs/learn/`): Bottom-Line-Up-Front explanations of functionality of each module, and sub-components. Focus on how to use them. No subjective recommendations. Ref: `docs/learn/time/epoch.md`
- **Examples** (`docs/examples/`): How-to guides. Ref: `docs/examples/ground_contacts.md`
- **Library API** (`docs/library_api/`): Only `::: brahe.ClassName` directives + "See Also"
- **Standalone examples** (`examples/<topic>/`): One runnable file each (Python `# /// script` / Rust `//! ```cargo` header). Include via `--8<--` (Python `:8`, Rust `:4`). Output auto-captured by `just test-examples`
- Use library constants (`bh.R_EARTH + 500e3`), SI units, LaTeX (`$\mu$`) over Unicode in docs
- Write in bottom-line-up-front style. Avoid subjective language ("best", "easy"). Focus on explaining concepts and how to use the library, in particular for concrete problems.
- Avoid bullet points, pithy AI statements, and AI generated language tells.

## Development Process
- **PRs**: Use stacked PRs for large changes (if possible). Each PR should be a single logical change. Avoid mixing unrelated changes in a single PR.
- **Don't Commit CHANGELOG.md**: The changelog is generated automatically from PRs text bodies. Do not manually edit it. Use the PR template to provide a clear description of changes, and the changelog will be updated accordingly.
- **Submit PRs with template description**: Use the exact format in .github/pull_request_template.md. Remove any sections that do not apply. Do not add any additional sections. Use continuous lines for bullets, don't wrap or use line breaks. Do not attribute users in changelog (it's automatically generated from PRs). Do not use emojis in changelog. Use imperative verbs in PR titles. Add the description at creation time, not after opening so that PR validation can check format.
- **Write Succinct Changelog Entries**: Each PR changelog entry is one short sentence stating what changed for a user of the library, not how it was implemented. Name the public API it affects and start with an imperative verb (Add, Rename, Remove, Fix) or with the API name, for example ``Add `PrecomputeTable` to share precomputed force-model inputs between propagators.`` or ``Fix `Epoch.from_gps_nanoseconds` dropping the sub-second part of inputs below one second.`` Leave out internal types and helpers, refactors, tests, CI, and contributor tooling unless they change what users get, and do not list Rust and Python bindings separately for the same change. Keep **Added** sparse: one entry per user-facing feature, and in a PR stack only the PR that completes the feature gets the Added entry. A PR with no user-facing change (internal plumbing, CI, or tooling) gets no entries and the `no-changelog` label instead. **Changed**, **Deprecated**, **Removed**, and **Fixed** carry more detail: give each user-visible behavior change, breaking change, removal, or bug its own entry with what users need to act on (old and new names, the new default, the replacement API, what was wrong), and prefix breaking changes with `**Breaking:**`.
