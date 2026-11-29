---
trigger: always_on
description: Permanent architecture rules and guardrails for news-auto pipeline agents, stages, error handling, and separation of concerns.
---

# Pipeline Architecture & Guardrail Rules

## 1. Stage Isolation (Strict)
- Agents in `src/agents/` must **NEVER** import from another `src/agents/*` module (the only allowed exception is `src.agents.base`).
- All cross-stage communication happens strictly via JSON/file contracts defined in `contracts/` and tracked in `manifest.json`.
- Downstream stages must never import full editor validation suites from `src.utils.editor_validator`; approval gates and fingerprint verification must be imported from `src.utils.approval_gate`.

## 2. Size & Complexity Ceilings
- For new or refactored code:
  - Keep agent entrypoint files in `src/agents/` under **400 LOC**. Heavy domain logic must be delegated to dedicated utility modules in `src/utils/`.
  - Keep new and refactored functions under **80 LOC**.
  - Maintain function cyclomatic complexity **<= 20**.

## 3. Explicit Error Handling
- **Never add bare `except:` or silent `except Exception:` blocks** that swallow errors into degraded state or hide root causes.
- Always catch specific exception classes and distinguish retryable transient errors (e.g. network timeouts) from fatal contract or configuration failures.
- When catching exceptions for logging or cleanup, re-raise or emit clear contextual errors.

## 4. Separation of UI & Pipeline
- HTML/JS/CSS generation and web server handlers belong exclusively in `web_office/`.
- Never embed UI presentation, browser HTML generators, or web route handlers inside `src/agents/` or `src/utils/`.

## 5. Verification Gate (Mandatory)
- After any structural change, refactoring, or new agent logic, always execute:
  1. `python tools/validate_schemas_and_configs.py`
  2. `python tools/check_architecture.py`
  3. `pytest`
- Fix any detected architectural regressions or lint failures before declaring completion.
