# AGNT Architecture

## 1. High-Level Layers

1. UI Layer
   - `src/gui.py`
   - `src/widgets/chat_widget2.py`
2. Orchestration Layer
   - `src/ollama_client.py` (`ModelOrchestrator`)
   - `src/providers/*` (`ProviderManager`, `OllamaProvider`, `ClaudeProvider`)
3. Agent Layer
   - `src/agent/agent_loop.py`
   - `src/agent/tools.py`
4. Language Intelligence Layer
   - `src/language_engine/*`
5. Edit Engine Layer
   - `src/edit_engine/*`
6. Validation Layer
   - `src/validators/*`
7. Project Builder Layer
   - `src/project_builder/*`

## 2. Diagram (Text)

```mermaid
flowchart LR
    UI["PyQt UI (gui + chat_widget2)"] --> ORCH["ModelOrchestrator"]
    ORCH --> AGENT["CodingAgent Loop"]
    AGENT --> TOOLS["AgentTools"]

    TOOLS --> LANG["Language Engine\n(parser + analyzer + symbol index)"]
    TOOLS --> EDIT["Edit Engine\n(structured + hybrid strategy)"]
    TOOLS --> VAL["Validation Engine"]

    ORCH --> BUILDER["Project Builder\n(plan -> scaffold -> generate -> validate -> fix)"]
    BUILDER --> VAL

    TOOLS --> FS["Safe Filesystem"]
    ORCH --> PM["ProviderManager"]
    PM --> OLLAMA["Ollama Provider"]
    PM --> CLAUDE["Claude Provider"]
```

## 2.1 Model Provider Layer

`src/providers/` gives AGNT a provider-neutral model interface:

- `BaseModelProvider`
  - shared `generate_response`, `generate_response_stream`, `get_models`, and `is_running` contract.
- `OllamaProvider`
  - calls Ollama-compatible `/api/generate` and `/api/tags`.
- `ClaudeProvider`
  - calls Claude Code / Anthropic-compatible `/v1/messages`.
  - reads `CLAUDE_API_KEY` or `ANTHROPIC_AUTH_TOKEN`.
  - reads `CLAUDE_BASE_URL` or `ANTHROPIC_BASE_URL`.
- `ProviderManager`
  - selects `MODEL_PROVIDER`.
  - falls back to `FALLBACK_PROVIDER` when enabled.
  - logs `provider` and `model` for each request.

Provider selection is configured through `.env` and can be changed from the right-side provider selector in the UI.

## 3. Language Intelligence Layer

`src/language_engine/` introduces:

- `language_parser.py`
  - Tree-sitter runtime + language bindings detection.
  - Fallback parsing when parsers are unavailable.
- `structure_analyzer.py`
  - Extracts:
    - functions
    - classes
    - imports/dependencies
    - HTML sections/blocks
    - CSS selectors
    - JSON keys
- `symbol_index.py`
  - Maintains `project_index.json`.
  - Stores per-file symbols and dependency hints.
  - Updates on scan/edit operations.

## 4. Structured + Hybrid Editing

`src/edit_engine/` provides deterministic editing support:

- `operation_executor.py`: executes structured operations deterministically.
- `edit_validator.py`: verifies expected/forbidden snippets and syntax checks.
- `structured_editor.py`:
  - chooses strategy:
    - `structured_operation`
    - `patch`
    - `safe_replace`
  - computes diff metadata and validation output.

Agent tool methods enforce read-before-edit and safe fallback behavior.

## 5. Effort Modes

Defined in `CodingAgent`:

- `economy`
  - single-file edit scope
  - reduced token/file/read budgets
  - local-safe behavior
- `balanced`
  - default mixed strategy
- `pro`
  - higher budgets and deeper multi-file context
- `auto`
  - resolves by model capability + task complexity + project size

State fields:
- `effort_mode`
- `model_capability`
- `local_safe_mode`
- `primary_edit_target` (economy guard)

## 6. Project Builder Workflow

`src/project_builder/` pipeline:

1. `ProjectPlanner` generates file plan.
2. `ScaffoldGenerator` creates folder/file skeleton.
3. `CodeGenerator` generates each file independently.
4. `ProjectValidationRunner` validates generated files.
5. One automatic fix pass on failed files.
6. Finalization for `README.md` and baseline `requirements.txt` if missing.

Integrated into `ModelOrchestrator.generate_project` with fallback to legacy block-based generation.

## 7. Token and Stability Controls

- Relevant-file context filtering.
- File-content caching by hash.
- Observation deduplication.
- Retry caps and per-file failure memory.
- Deterministic fallback to `replace_file_safely`.
- Backup/temp artifacts excluded from scanning/context/edit.

## 8. Timeline/Observability Events

Agent emits structured lifecycle events:

- `MODE_SELECTED`
- `LANGUAGE_PARSED`
- `STRUCTURE_FOUND`
- `EDIT_METHOD_SELECTED`
- `EDIT_OPERATION`
- `VALIDATION_RESULT`
- `FALLBACK_EDIT`
- `DONE` / `ERROR`

These are displayed in the live timeline and console panels.

## 9. Known Limits

- Tree-sitter binding availability depends on installed packages.
- HTML/CSS layout checks are heuristic (not full visual rendering checks).
- JS validation uses `node --check` only when Node is available.
