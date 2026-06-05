# AGNT - Desktop AI Coding Workspace

AGNT is a PyQt5 desktop AI workspace for local/cloud coding assistance with a deterministic editing engine.

## Purpose

- Chat with local Ollama models or stronger remote-compatible models.
- Run a coding agent that can analyze, edit, and validate project files safely.
- Support weak local models through structured deterministic operations.
- Provide a professional project creation workflow (plan -> scaffold -> generate -> validate -> fix).

## Requirements

- Python 3.10+
- Ollama (for local model usage) running on `http://localhost:11434`
- One or more models installed (`ollama list`)

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional test dependencies:

```bash
pip install -r requirements-dev.txt
```

## Run

```bash
python main.py
```

## Model Providers

AGNT supports two model providers behind one interface:

- `ollama`: local or cloud Ollama-compatible endpoint.
- `claude`: Claude Code / Anthropic-compatible endpoint.

Create a `.env` file in the project root to choose providers:

```env
MODEL_PROVIDER=ollama
FALLBACK_PROVIDER=claude
ENABLE_PROVIDER_FALLBACK=1

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama2-ar
OLLAMA_CODE_MODEL=codellama

CLAUDE_MODEL=sonnet
CLAUDE_BASE_URL=http://localhost:8082
CLAUDE_API_KEY=freecc
ANTHROPIC_AUTH_TOKEN=freecc
ANTHROPIC_BASE_URL=http://localhost:8082
CLAUDE_PROVIDER_MODE=assistant
CLAUDE_STRICT_AGENT_FORMAT=true
CLAUDE_FALLBACK_TO_FINAL_ANSWER=true
```

If the primary provider fails or times out, AGNT automatically tries the configured fallback provider. The active provider can also be changed from the provider dropdown in the right-side chat/agent controls.

## Core Modes

- `Assistant`: normal chat.
- `Agent`: tool-using coding loop.

### Effort Modes (Agent)

- `Economy`: single-file, minimal context, deterministic structured editing.
- `Balanced`: default mixed strategy.
- `Pro`: larger context, deeper planning, multi-file refactor support.
- `Auto`: picks mode based on model capability + task/project complexity.

## Key Internal Engines

- `src/language_engine/`
  - `language_parser.py`: tree-sitter parsing with fallback mode.
  - `structure_analyzer.py`: functions/classes/imports/sections/selectors extraction.
  - `symbol_index.py`: maintains `project_index.json` (symbol/dependency index).
- `src/edit_engine/`
  - `structured_editor.py`: hybrid strategy selection + deterministic structured edits.
  - `operation_executor.py`: deterministic operation execution.
  - `edit_validator.py`: post-edit verification + syntax validation bridge.
- `src/project_builder/`
  - `project_planner.py`, `scaffold_generator.py`, `code_generator.py`, `validation_runner.py`.
- `src/validators/`
  - `syntax_validator.py` for Python/JSON/HTML/JS/CSS checks.

## Agent Editing Workflow

1. `SCAN` project files.
2. `READ` target file.
3. `ANALYZE` file structure and symbols.
4. `PLAN` edit operations.
5. `EDIT` via hybrid strategy:
   - `structured_edit` for deterministic small/medium changes.
   - `apply_patch` for clean moderate patchable changes.
   - `replace_file_safely` fallback for complex/repeated failures.
6. `VERIFY` content-level checks.
7. `TEST/VALIDATE` syntax/runtime checks.
8. `DONE` only after validation passes.

## Safety Model

- Canonical path validation keeps edits inside selected project root.
- Blocked by default:
  - `.git`, `.venv`, `node_modules`, `__pycache__`, `.agnt_backups`, cache/build folders.
  - `.env*`, `project_index.json`, backup/temp/diff artifacts (`*.bak`, `*.tmp`, `*.patch`, `*.diff`, `*.log`).
- Binary files are rejected for edit/read tools.
- `replace_file_safely` writes atomically and creates backup-once.

## Logging and Timeline Events

The timeline/console includes structured events such as:

- `MODE_SELECTED`
- `LANGUAGE_PARSED`
- `STRUCTURE_FOUND`
- `EDIT_METHOD_SELECTED`
- `EDIT_OPERATION`
- `VALIDATION_RESULT`
- `FALLBACK_EDIT`
- `DONE` / `ERROR`

Logs are written to:

- `logs/app.log`

## Running Tests

```bash
python -m pytest -q
```

## Troubleshooting

- Ollama unreachable:
  - run `ollama serve`
  - verify `http://localhost:11434`
- Missing model:
  - `ollama pull <model>`
- Weak model instability:
  - use `Economy` or `Auto` mode.
  - split task into smaller file-scoped edits.
