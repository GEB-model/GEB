## Context

If needed, you can find full documentation about the geb model specific for llms here:

navigatable version: https://docs.geb.sh/llms.txt
full version (requires large context window): https://docs.geb.sh/llms-full.txt

## Checklist (requirements to satisfy)
- Type annotations: Also annotate variables within functions (ruff only enforces signatures).
- Variable naming: Use clear, descriptive names understandable by a non-domain expert (e.g., `drainage_rate_m_per_s` instead of `r`). If domain terms are needed, add a brief docstring note explaining them.
- Units: Document units for parameters and return values in the docstring, e.g. `(meters)`, unless they are standard SI defaults (e.g., hydrology in meters).
- Monetary units: All monetary amounts are nominal USD for the stated year; indicate the year when appropriate, e.g. `(USD, nominal 2020)`.
- Errors: Raise explicit exceptions for invalid inputs. Use `assert` only for internal invariants, not for validating user input.
- When a new config options is added, a default configuration must be added to `geb/reasonable_default_config.yml`.
- When a new config is added, or removed, ensure that the config schema `geb/config_schema.py` is updated accordingly.
- When configs are read from the model, never use fallbacks. Simply use config["keys"]. Configs must exist.
- Do not use .raster accessor from hydromt; use .rio accessor from rioxarray instead.
- Do not add extensive "-------" or similar in comments.
- When a new feature is added or a bug is fixed, the changelog in `CHANGELOG.md` must be updated accordingly.
- When adding a new feature that requires user documentation, the relevant documentation files must be updated accordingly.
- When adding or removing authors, ensure that pyproject.toml and docs/about/developers.md are synchronized.
- When a user needs to make new updates to input files to support the new version, the necessary updates must be added to `geb/build/version_updates.py`, and the version of the package must be raised to trigger the warning for users with old versions of the input data.
- Tests: When changing behavior, add or update pytest tests under `tests/` covering the happy path and at least one edge case (invalid input or boundary), following the existing test naming patterns. If there are no tests, suggest to the user to make those tests.

## Docstring template (Google style)

Use this template for new functions and substantial edits (do not include types in the docstring, as they are already in the function signature):

"""
Short one-line description of the function.

Longer description if necessary.

Notes:
    Important notes about the function's behavior, assumptions, or edge cases.

Args:
    param_name: Description of param_name (meters). Explain units here.
    other_param: Description. State any valid ranges.

Returns:
    Description of the return value (m).

Raises:
    ValueError: If input is invalid.

"""

## PR / Commit message guidance

- In the PR description, list which checklist items you satisfied and reference updated test files.
- If behavior changed, include a short note on migration or user-facing impact (units, default values, monetary-year assumptions).

## Commands

- Run code with uv, e.g. `uv run script.py`. If python is not found, activate the environment with `source .venv/bin/activate`.
- Never run the tests in `tests/test_model.py` unless explicitly requested by the user. A bare `uv run pytest` includes them, so run specific files (`uv run pytest tests/path/to/test_x.py`) or pass `--ignore=tests/test_model.py`.
- Lint and format with `uv run ruff check` and `uv run ruff format`; type check with `uv run ty check`.
