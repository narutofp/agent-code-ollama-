# AGNT - AI Desktop Coding Workspace

AGNT is a modular PyQt-based AI coding workspace designed for intelligent code generation, structured editing, and automated project building using local and cloud LLM providers.

Purpose
Chat with local Ollama models or remote-compatible LLM providers.
Run an autonomous coding agent capable of analyzing, editing, and validating projects safely.
Support weak and strong models using deterministic structured editing strategies.
Provide a full project generation pipeline (plan → scaffold → generate → validate → fix).
Requirements
Python 3.10+
Ollama installed and running (http://localhost:11434)
At least one installed model (ollama list)
Optional: Claude-compatible API endpoint for remote models
Installation
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

Optional development dependencies:

pip install -r requirements-dev.txt
Run
python main.py
Model Providers

AGNT supports multiple AI providers through a unified interface:

ollama → local or networked Ollama models.
claude → Claude / Anthropic-compatible API.

Create a .env file in the project root:

MODEL_PROVIDER=ollama
FALLBACK_PROVIDER=claude
ENABLE_PROVIDER_FALLBACK=1

OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama2
OLLAMA_CODE_MODEL=codellama

CLAUDE_MODEL=sonnet
CLAUDE_BASE_URL=http://localhost:8082
CLAUDE_API_KEY=your_key
ANTHROPIC_AUTH_TOKEN=your_token
CLAUDE_PROVIDER_MODE=assistant
CLAUDE_STRICT_AGENT_FORMAT=true

If the primary provider fails, AGNT automatically switches to fallback provider if enabled.

Core Modes
Assistant → conversational AI chat mode.
Agent → autonomous coding and tool execution mode.
Effort Modes (Agent)
Economy → fast, single-file edits, minimal context usage.
Balanced → default intelligent mixed strategy.
Pro → deep multi-file reasoning and refactoring.
Auto → dynamic selection based on task complexity and model capability.
Architecture Overview

AGNT is built on layered architecture:

UI Layer → PyQt interface (gui.py, chat widgets)
Orchestration Layer → Model routing and provider management
Agent Layer → autonomous coding loop + tools execution
Language Intelligence → parsing, AST analysis, symbol indexing
Edit Engine → structured + hybrid editing system
Validation Layer → syntax + logic validation
Project Builder → full project generation pipeline
Agent Workflow
Scan project directory
Read target files
Analyze structure (functions, classes, imports)
Plan required changes
Execute edits using:
structured operations (safe deterministic edits)
patch-based updates
fallback full replacement (safe mode)
Validate results
Run syntax/runtime checks
Confirm completion
Safety Model
Restricts editing to project root only.
Blocks system and sensitive folders:
.git, .venv, node_modules, __pycache__
.env*, cache, logs, backups
Prevents modification of binary files.
Automatic backup before critical file changes.
Logging & Events

AGNT emits structured events for tracking:

MODE_SELECTED
LANGUAGE_PARSED
STRUCTURE_FOUND
EDIT_METHOD_SELECTED
EDIT_OPERATION
VALIDATION_RESULT
FALLBACK_EDIT
DONE
ERROR

Logs are stored in:

logs/app.log
Troubleshooting

Ollama not working:

ollama serve

Missing model:

ollama pull llama2
Weak model issues:
Switch to Economy mode
Reduce task size
Use file-level editing instead of full project edits
License

MIT License
