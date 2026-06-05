from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set


@dataclass
class ToolCall:
    name: str
    args: Dict[str, Any]
    observation: str


@dataclass
class AgentState:
    """Persistent state passed through the agent loop."""

    goal: str
    project_dir: str

    reasoning_history: List[str] = field(default_factory=list)
    tool_history: List[ToolCall] = field(default_factory=list)
    project_structure: List[str] = field(default_factory=list)
    selected_files: List[str] = field(default_factory=list)
    last_changes: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    repo_summary: List[str] = field(default_factory=list)

    # Loop/performance guards
    read_once_paths: Set[str] = field(default_factory=set)
    duplicate_read_skips: int = 0
    no_progress_cycles: int = 0
    list_files_calls: int = 0

    # Per-file edit failure tracking (keyed by normalized rel path)
    patch_failures: Dict[str, int] = field(default_factory=dict)
    replace_in_file_failures: Dict[str, int] = field(default_factory=dict)
    replace_file_attempts: Dict[str, int] = field(default_factory=dict)
    structured_edit_failures: Dict[str, int] = field(default_factory=dict)
    edit_failures: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    analyzed_paths: Set[str] = field(default_factory=set)
    total_edit_attempts: int = 0
    total_retries: int = 0
    validation_failures: int = 0
    validation_failures_by_file: Dict[str, int] = field(default_factory=dict)
    validation_performed: bool = False

    # Context/token optimization
    file_context_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # path -> {"sha256": str, "sent_tokens": int}
    import_related_paths: Set[str] = field(default_factory=set)
    previous_steps_summary: str = ""
    conversation_summary: str = ""
    project_continuation_context: str = ""
    deduplicated_observations: int = 0
    last_observation_digest: Optional[str] = None

    # Token usage metrics (estimated)
    total_input_tokens_est: int = 0
    total_output_tokens_est: int = 0
    total_context_tokens_est: int = 0
    per_file_tokens_est: Dict[str, int] = field(default_factory=dict)
    model_usage_counts: Dict[str, int] = field(default_factory=dict)
    model_capability: str = "unknown"
    local_safe_mode: bool = False
    effort_mode: str = "balanced"
    primary_edit_target: Optional[str] = None
    project_mode: str = "edit"  # create | edit
    project_template: Optional[str] = None
    project_creation_mode: bool = False
    required_project_files: List[str] = field(default_factory=list)
    detected_entrypoint: Optional[str] = None
    entrypoint_type: Optional[str] = None
    requested_outcomes: List[str] = field(default_factory=list)
    web_visibility_verified: bool = False
    visibility_fix_attempts: int = 0
    done_gate_passed: bool = False
    done_gate_reason: str = ""
    scan_counter: int = 0
    scaffold_retries: int = 0

    step: int = 0
    last_observation: Optional[str] = None
