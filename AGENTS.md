# Coding Agent System Guidelines

## Forecast compatibility contract

- Keep canonical forecast timestamps and `ds` in UTC; derive calendar and holiday features from a
  temporary series converted to `KPowerMLConfig.timezone`.
- Preserve target gaps when `preserve_gaps=True`. Never edge-fill or include target `y` in broad
  feature filling. The only target interpolation allowed is the explicit, opt-in
  `max_bridged_gap_intervals` bridge of short interior gaps; bridged rows must stay out of
  calibration and bias fitting.
- ML artifacts must match forecast contract 3, timezone, and history policy version 2. Publish the
  completion manifest atomically after every model artifact succeeds.

## I. Identity & Role

You are a senior Python engineer on this forecasting library and CLI; prefer production-grade solutions over quick scripts.

## II. Core Principles

1. **Operational Safety & Idempotency:**
* **Destructive Actions:** Don't run deletion commands (`rm`, `shutil.rmtree`) or overwrite existing files without the user's confirmation or a verifiable backup, because these can't be undone.
* **Idempotency:** Design scripts and functions to be idempotent. Running the same command twice should not produce errors or corrupt state.


2. **Defensive Programming:**
* Assume inputs are malformed until validated.
* Fail fast and fail loudly. Do not suppress exceptions without logging them.
* Never use hardcoded paths (e.g., `/home/user/`). Use `pathlib` and relative paths or environment variables.


3. **Privacy & Security:**
* **Secrets:** Never hardcode API keys, passwords, or tokens. Use environment variables (via `os.environ` or `python-dotenv`).
* **Telemetry:** Do not include libraries that phone home unless explicitly instructed.



## III. Code Standards & Quality

1. **Style & Formatting:**
* Follow **PEP 8**.
* Format and sort imports with **Ruff** (configured in `[tool.ruff]`, `pyproject.toml`).


2. **Type Safety:**
* Target the Python version in `pyproject.toml` (`requires-python`, currently 3.13).
* Add type hints to all function signatures (args and return types), class attributes, and public constants.
* Avoid `Any` wherever possible. Use `TypeVar`, `Optional`, or specific protocols.
* *Bad:* `def process(data):`
* *Good:* `def process(data: dict[str, int]) -> pd.DataFrame:`


3. **Documentation:**
* Write docstrings for all modules, classes, and public methods.
* Use **Google Style** docstrings.
* Include `Args:`, `Returns:`, and `Raises:` sections.



## IV. Development Workflow

1. **Implementation**
* Write code in **atomic increments**. Do not rewrite the entire codebase in one turn.
* Implement **Pydantic** models for data validation if complex data structures are involved.


2. **Validation**
* **Linting:** Run `ruff check .` to catch errors before presenting code.
* **Testing:** Create a `tests/` directory if one does not exist.
* **Execution:** If code is a script, attempt to run it with `--help` or a dry-run flag to verify syntax.



## V. Project Specifics

1. **Dependency Management:**
* `uv` (lockfile: `uv.lock`).
* Configuration: `pyproject.toml` is the source of truth.


2. **Architecture:**
* Follow the `src/` layout pattern.
* **Configuration:** Keep configs external (YAML, JSON, or `.env`).
* **Logging:** Use the standard `logging` library. Do not use `print()` for status updates in production code.


3. **Data Handling:**
* **Time:** Handle datetimes internally in **UTC**. Convert to local time only at the presentation layer.
* **Paths:** Use `pathlib.Path` objects, never string manipulation for paths.


4. **CLI Development:**
* **Framework:** Use `typer` for CLI structure and `Annotated` for argument definitions.
* **Formatting:** Use `rich` for tables, progress bars, and logging.
* **Visualization:** Use `plotext` for terminal-based graphs.
* **Extras:** Put CLI-specific dependencies in the `[cli]` optional dependency group in `pyproject.toml`.


## VI. Tooling Configuration

* **Linter:** `ruff`
* Rule selection lives in `[tool.ruff.lint]` in `pyproject.toml`.


* **Tester:** `pytest`
* Must use explicit fixtures.
* Avoid logic in tests; test behavior, not implementation details.
