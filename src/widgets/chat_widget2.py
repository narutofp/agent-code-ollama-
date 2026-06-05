import json
import os
import re
from datetime import datetime

from PyQt5.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QGraphicsOpacityEffect,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import MODELS_CONFIG
from src.app_logging import get_logger
from src.ollama_client import ModelOrchestrator
from src.worker import WorkerThread


ACTION_COLORS = {
    "TASK": "#6e7681",
    "TASK_SUMMARY": "#d29922",
    "SCAN": "#1f6feb",
    "READ": "#3fb950",
    "PLAN": "#d29922",
    "ANALYZE": "#7c3aed",
    "MODE_SELECTED": "#d29922",
    "LANGUAGE_PARSED": "#7c3aed",
    "EDIT": "#22d3ee",
    "EDIT_METHOD_SELECTED": "#22d3ee",
    "STRUCTURE_FOUND": "#7c3aed",
    "EDIT_OPERATION": "#22d3ee",
    "OPERATION_EXECUTED": "#22d3ee",
    "PATCH_FAILED": "#f85149",
    "FALLBACK_EDIT": "#22d3ee",
    "FALLBACK_USED": "#22d3ee",
    "VERIFY": "#7c3aed",
    "VERIFY_SUCCESS": "#3fb950",
    "VERIFY_FAILED": "#f85149",
    "TEST": "#f85149",
    "VALIDATION_RESULT": "#f85149",
    "DONE": "#3fb950",
    "DONE_WITH_WARNINGS": "#d29922",
    "ERROR": "#f85149",
    "NO_CHANGE": "#6e7681",
    "LOG": "#6e7681",
}

ACTION_ICONS = {
    "TASK": "*",
    "TASK_SUMMARY": "#",
    "SCAN": "S",
    "READ": "R",
    "PLAN": "P",
    "ANALYZE": "A",
    "MODE_SELECTED": "M",
    "LANGUAGE_PARSED": "L",
    "EDIT": "E",
    "EDIT_METHOD_SELECTED": "E",
    "STRUCTURE_FOUND": "F",
    "EDIT_OPERATION": "O",
    "OPERATION_EXECUTED": "V",
    "PATCH_FAILED": "!",
    "FALLBACK_EDIT": "F",
    "FALLBACK_USED": "F",
    "VERIFY": "V",
    "VERIFY_SUCCESS": "V",
    "VERIFY_FAILED": "X",
    "TEST": "T",
    "VALIDATION_RESULT": "R",
    "DONE": "D",
    "DONE_WITH_WARNINGS": "W",
    "ERROR": "X",
    "NO_CHANGE": "N",
    "LOG": "-",
}


def _clip(text: str, limit: int = 120) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: limit - 3] + "..."


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


class ChatBubble(QFrame):
    def __init__(self, role: str, text: str, *, title: str = ""):
        super().__init__()
        self.role = str(role or "assistant").lower()
        self.setObjectName("ChatBubble")
        self.setProperty("bubbleRole", self.role)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(6)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(6)
        self.meta_label = QLabel(title or self._default_title())
        self.meta_label.setObjectName("ChatBubbleMeta")
        self.time_label = QLabel(_now())
        self.time_label.setObjectName("ChatBubbleTime")
        meta_row.addWidget(self.meta_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.time_label)
        outer.addLayout(meta_row)

        self.body_label = QLabel(text or "")
        self.body_label.setObjectName("ChatBubbleBody")
        self.body_label.setWordWrap(True)
        self.body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        outer.addWidget(self.body_label)

    def _default_title(self) -> str:
        if self.role == "user":
            return "You"
        if self.role == "summary":
            return "Task Summary"
        return "Assistant"

    def set_text(self, text: str):
        self.body_label.setText(str(text or ""))
        self.time_label.setText(_now())


class TimelineRow(QFrame):
    def __init__(self, action: str, message: str, *, timestamp: str = "", status: str = ""):
        super().__init__()
        self.setObjectName("TimelineRow")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        self.action = (action or "LOG").upper()
        self._details_text = ""
        self._accent_color = ACTION_COLORS.get(self.action, "#6e7681")
        self._apply_row_style()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(5)

        row = QHBoxLayout()
        row.setSpacing(8)

        self.time_label = QLabel(timestamp or _now())
        self.time_label.setObjectName("TimelineTime")
        self.time_label.setMinimumWidth(62)

        self.icon_label = QLabel(ACTION_ICONS.get(self.action, "-"))
        self.icon_label.setObjectName("TimelineIcon")
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.icon_label.setMinimumWidth(16)

        self.badge = QLabel(self.action)
        self.badge.setObjectName("TimelineBadge")
        self.badge.setAlignment(Qt.AlignCenter)
        self.badge.setMinimumWidth(72)
        self.badge.setProperty("badgeColor", self._accent_color)

        self.message_label = QLabel(_clip(message, 100))
        self.message_label.setObjectName("TimelineMessage")
        self.message_label.setWordWrap(False)
        self.message_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.message_label.setToolTip(message or "")

        self.status_label = QLabel(status or "")
        self.status_label.setObjectName("TimelineStatus")
        self.status_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_label.setMinimumWidth(56)

        self.details_button = QToolButton()
        self.details_button.setObjectName("TimelineActionButton")
        self.details_button.setText("Details")
        self.details_button.setCheckable(True)
        self.details_button.setVisible(False)
        self.details_button.toggled.connect(self._toggle_details)

        row.addWidget(self.time_label)
        row.addWidget(self.icon_label)
        row.addWidget(self.badge)
        row.addWidget(self.message_label, 1)
        row.addWidget(self.status_label)
        row.addWidget(self.details_button)
        layout.addLayout(row)

        self.file_label = QLabel("")
        self.file_label.setObjectName("TimelineFile")
        self.file_label.setVisible(False)
        self.file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.file_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setObjectName("TimelineProgress")
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(6)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setTextVisible(False)
        layout.addWidget(self.progress_bar)

        self.details_textbox = QPlainTextEdit()
        self.details_textbox.setObjectName("TimelineDetails")
        self.details_textbox.setReadOnly(True)
        self.details_textbox.setVisible(False)
        self.details_textbox.setMaximumHeight(120)
        layout.addWidget(self.details_textbox)

    def set_status(self, status: str):
        self.status_label.setText(status or "")

    def set_message(self, message: str):
        self.message_label.setText(_clip(message, 100))
        self.message_label.setToolTip(message or "")

    def set_file(self, file_name: str):
        safe_file = str(file_name or "").strip()
        if safe_file:
            self.file_label.setText(_clip(safe_file, 120))
            self.file_label.setToolTip(safe_file)
            self.file_label.setVisible(True)
        else:
            self.file_label.setVisible(False)
            self.file_label.clear()
            self.file_label.setToolTip("")

    def set_progress(self, value: int):
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(max(0, min(100, int(value))))

    def clear_progress(self):
        self.progress_bar.setVisible(False)

    def set_details(self, text: str, button_text: str = "Details"):
        self._details_text = str(text or "").strip()
        self.details_button.setText(button_text)
        self.details_button.setVisible(bool(self._details_text))
        self.details_textbox.setPlainText(self._details_text)

    def _toggle_details(self, checked: bool):
        self.details_textbox.setVisible(bool(checked and self._details_text))

    def _apply_row_style(self):
        self.setStyleSheet(
            (
                "QFrame#TimelineRow {"
                "background: #101722;"
                "border: 1px solid #30363D;"
                f"border-left: 3px solid {self._accent_color};"
                "border-radius: 6px;"
                "}"
            )
        )

    @property
    def details_text(self) -> str:
        return self._details_text


class ChatWidget(QWidget):
    activity_log = pyqtSignal(str)
    activity_event = pyqtSignal(dict)
    file_blocks = pyqtSignal(str)

    def __init__(self, orchestrator: ModelOrchestrator):
        super().__init__()
        self.logger = get_logger("ai_agnt.chat_widget")
        self.model_type = "chat"
        self.orchestrator = orchestrator

        self.current_worker = None
        self.project_dir = None
        self._sending = False
        self._is_streaming = False
        self._active_mode = "chat"

        self._auto_save_handler = None
        self._mode_getter = None
        self._selected_files_provider = None

        self._stream_row = None
        self._pending_edit_rows = {}
        self._timeline_rows = []
        self._max_timeline_rows = 350
        self._agent_state = "Idle"
        self._saw_task_summary_event = False

        self._chat_rows = []
        self._stream_bubble = None
        self._stream_buffer = ""
        self._summary_report_text = ""
        self._summary_status = ""
        self._summary_added_to_chat = False
        self._animations = []
        self._typing_timers = []

        self.setup_ui()

    def setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        header_row = QHBoxLayout()
        header_row.setSpacing(8)
        self.chat_title = QLabel("Live Coding Agent")
        self.chat_title.setObjectName("PanelTitle")
        self.chat_title.setFont(QFont("Segoe UI", 11, QFont.Bold))
        header_row.addWidget(self.chat_title)
        header_row.addStretch(1)
        root.addLayout(header_row)

        self.content_tabs = QTabWidget()
        self.content_tabs.setObjectName("RightTabs")
        self.content_tabs.addTab(self._build_chat_tab(), "Chat")
        self.content_tabs.addTab(self._build_activity_tab(), "Activity")
        self.content_tabs.addTab(self._build_summary_tab(), "Summary")
        root.addWidget(self.content_tabs, 1)

        input_frame = QFrame()
        input_frame.setObjectName("ChatInputFrame")
        input_layout = QVBoxLayout(input_frame)
        input_layout.setContentsMargins(10, 10, 10, 10)
        input_layout.setSpacing(8)

        self.input_text = QTextEdit()
        self.input_text.setObjectName("ChatInput")
        self.input_text.setFixedHeight(92)
        self.input_text.setFont(QFont("Consolas", 10))
        self.input_text.setPlaceholderText("Ask the assistant or agent...")
        input_layout.addWidget(self.input_text)

        controls = QHBoxLayout()
        controls.setSpacing(8)

        self.mode_inline = QComboBox()
        self.mode_inline.setObjectName("AgentModeSelector")
        self.mode_inline.addItem("Assistant", "chat")
        self.mode_inline.addItem("Agent", "agent")
        self.mode_inline.setFixedWidth(120)
        controls.addWidget(self.mode_inline)

        self.provider_inline = QComboBox()
        self.provider_inline.setObjectName("AgentProviderSelector")
        self.provider_inline.addItem("Ollama", "ollama")
        self.provider_inline.setFixedWidth(135)
        self.provider_inline.setEnabled(False)
        controls.addWidget(self.provider_inline)

        self.model_inline = QComboBox()
        self.model_inline.setObjectName("AgentModelSelector")
        self.model_inline.setFixedWidth(190)
        controls.addWidget(self.model_inline)

        self.effort_inline = QComboBox()
        self.effort_inline.setObjectName("AgentEffortSelector")
        self.effort_inline.addItem("Auto", "auto")
        self.effort_inline.addItem("Economy", "economy")
        self.effort_inline.addItem("Balanced", "balanced")
        self.effort_inline.addItem("Pro", "pro")
        self.effort_inline.setFixedWidth(120)
        controls.addWidget(self.effort_inline)

        controls.addStretch(1)

        self.stop_button = QPushButton("Stop")
        self.stop_button.setObjectName("StopButton")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_model)
        controls.addWidget(self.stop_button)

        self.send_button = QPushButton("Send")
        self.send_button.setObjectName("SendButton")
        self.send_button.clicked.connect(self.send_message)
        controls.addWidget(self.send_button)

        input_layout.addLayout(controls)
        root.addWidget(input_frame)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 0)
        root.addWidget(self.progress)

        self._set_agent_state("Idle")

    def _build_chat_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(6, 6, 6, 6)
        self.chat_layout.setSpacing(8)

        self.chat_empty_label = QLabel("Conversation will appear here.")
        self.chat_empty_label.setObjectName("MutedText")
        self.chat_empty_label.setWordWrap(True)
        self.chat_layout.addWidget(self.chat_empty_label)
        self.chat_layout.addStretch(1)

        self.chat_scroll.setWidget(self.chat_container)
        layout.addWidget(self.chat_scroll, 1)
        return panel

    def _build_activity_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        state_row = QHBoxLayout()
        state_row.setSpacing(8)
        state_label = QLabel("Agent State")
        state_label.setObjectName("MutedText")
        state_row.addWidget(state_label)

        self.agent_status_dot = QFrame()
        self.agent_status_dot.setObjectName("AgentStateDot")
        self.agent_status_dot.setFixedSize(10, 10)
        state_row.addWidget(self.agent_status_dot)

        self.agent_status_value = QLabel("Idle")
        self.agent_status_value.setObjectName("AgentStateText")
        state_row.addWidget(self.agent_status_value)
        state_row.addStretch(1)

        self.step_filter = QComboBox()
        self.step_filter.setFixedWidth(130)
        self.step_filter.addItem("All Steps", "ALL")
        for action in (
            "SCAN",
            "READ",
            "ANALYZE",
            "PLAN",
            "EDIT",
            "TEST",
            "DONE",
            "ERROR",
            "LOG",
        ):
            self.step_filter.addItem(action.title(), action)
        self.step_filter.currentIndexChanged.connect(self._apply_step_filter)
        state_row.addWidget(self.step_filter)
        layout.addLayout(state_row)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self.timeline_container = QWidget()
        self.timeline_layout = QVBoxLayout(self.timeline_container)
        self.timeline_layout.setContentsMargins(4, 4, 4, 4)
        self.timeline_layout.setSpacing(6)

        self.empty_timeline_label = QLabel("Agent activity will appear here.")
        self.empty_timeline_label.setObjectName("MutedText")
        self.empty_timeline_label.setWordWrap(True)
        self.timeline_layout.addWidget(self.empty_timeline_label)
        self.timeline_layout.addStretch(1)

        self.scroll.setWidget(self.timeline_container)
        layout.addWidget(self.scroll, 1)
        return panel

    def _build_summary_tab(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.summary_status_label = QLabel("No summary yet.")
        self.summary_status_label.setObjectName("MutedText")
        layout.addWidget(self.summary_status_label)

        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setObjectName("SummaryText")
        self.summary_text.setPlainText("Task summary will appear here after completion.")
        layout.addWidget(self.summary_text, 1)
        return panel

    def send_message(self):
        if self._sending:
            return

        message = self.input_text.toPlainText().strip()
        if not message:
            return

        mode = self._current_mode()
        self._active_mode = mode
        self._stream_row = None
        self._pending_edit_rows = {}
        self._saw_task_summary_event = False
        self._summary_added_to_chat = False
        self._stream_bubble = None
        self._stream_buffer = ""

        self.input_text.clear()
        self._add_chat_message("user", message, title="You")

        if mode == "agent":
            self._set_agent_state("Thinking")
            self.content_tabs.setCurrentIndex(1)

            prompt_row = self._add_row("TASK", "I will inspect and execute the requested agent task.", status="RUN")
            prompt_row.set_details(f"User Prompt:\n{message}", "Prompt")
            self._emit_activity_event("TASK", "User submitted an agent task", status="RUNNING")

            self.orchestrator.conversation_history.setdefault("agent", []).append({"role": "user", "content": message})

            if not self.project_dir:
                inferred = self._extract_project_dir_from_message(message)
                if inferred:
                    self.project_dir = inferred

            if not self.project_dir:
                QMessageBox.warning(self, "Project", "Select a project folder first.")
                self._finish_send_state()
                self._set_agent_state("Idle")
                return

            worker = WorkerThread(
                self.orchestrator.run_coding_agent,
                message,
                self.project_dir,
                selected_files=[],
                effort_mode=str(self.effort_inline.currentData() or "auto"),
            )
            self._is_streaming = False
        else:
            self._set_agent_state("Working")
            self.content_tabs.setCurrentIndex(0)
            self._stream_bubble = self._add_chat_message("assistant", "...", title="Assistant")
            worker = WorkerThread(self.orchestrator.chat_with_model, self.model_type, message)
            self._is_streaming = True

        self._auto_save()
        self.progress.setVisible(True)
        self.send_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._sending = True

        self.current_worker = worker
        worker.response_ready.connect(self.on_response_ready)
        worker.error_occurred.connect(self.on_error)
        worker.finished.connect(self.on_finished)
        worker.finished.connect(lambda: setattr(self, "current_worker", None))
        worker.progress.connect(self.on_stream_chunk)
        worker.start()

    def on_response_ready(self, response: object):
        text = "" if response is None else str(response)

        if self._active_mode != "agent" and self._is_streaming:
            if text and not self._stream_buffer and self._stream_bubble:
                self._start_typewriter(self._stream_bubble, text)
                self._stream_buffer = text
            elif text and self._stream_bubble and text != self._stream_buffer:
                self._stream_buffer = text
                self._stream_bubble.set_text(text)
            if not text and not self._stream_buffer and self._stream_bubble:
                self._stream_bubble.set_text("No response.")
            self._is_streaming = False
            self._set_agent_state("Idle")
            self._auto_save()
            return

        if self._active_mode == "agent":
            self.orchestrator.conversation_history.setdefault("agent", []).append({"role": "assistant", "content": text})

            if text.strip():
                self._add_chat_message("assistant", text, title="Agent")

            if not self._saw_task_summary_event:
                fallback = "DONE WITH WARNINGS: final report was not emitted by the agent."
                report = f"{fallback}\n\n{text}" if text.strip() else fallback
                self._set_summary_report(report, status="DONE WITH WARNINGS")
                self._add_summary_card_to_chat(report)
                row = self._add_row("DONE_WITH_WARNINGS", "Task completed with warnings", status="WARN")
                row.set_details(report, "View Report")
                self._emit_activity_event("DONE_WITH_WARNINGS", fallback, status="WARN")
            else:
                if self._summary_report_text and not self._summary_added_to_chat:
                    self._add_summary_card_to_chat(self._summary_report_text)

            self._emit_file_blocks_if_present(text)
            self._set_agent_state("Completed")
            self.content_tabs.setCurrentIndex(2)
        else:
            if text.strip():
                self._add_chat_message("assistant", text, title="Assistant")
            self._set_agent_state("Idle")

        self._auto_save()

    def on_error(self, error: str):
        lowered = str(error or "").strip().lower()
        if lowered == "cancelled":
            message = "Cancelled by user"
            self._add_row("LOG", message, status="RUN")
            self._add_chat_message("assistant", message, title="System")
            self._emit_activity_event("ERROR", message, status="CANCELLED")
            self._set_agent_state("Idle")
            self._auto_save()
            return

        full = f"Error: {error}"
        if self._active_mode == "agent":
            self.orchestrator.conversation_history.setdefault("agent", []).append({"role": "assistant", "content": full})

        row = self._add_row("ERROR", _clip(full, 100), status="ERR")
        row.set_details(full, "Details")
        self._add_chat_message("assistant", full, title="System")
        self._emit_activity_event("ERROR", _clip(full, 120), status="FAILED")
        self._set_agent_state("Error")
        self._auto_save()

    def _fallback_event_from_text(self, text: str):
        if text.startswith("Agent: scanned project structure"):
            return {"event": "agent_step", "action": "SCAN", "message": "Scanning project structure"}
        if text.startswith("Agent step"):
            tool = text.split(":", 1)[1].strip() if ":" in text else ""
            action_map = {
                "list_files": "SCAN",
                "read_file": "READ",
                "get_project_symbols": "ANALYZE",
                "analyze_file_structure": "ANALYZE",
                "choose_hybrid_edit_strategy": "PLAN",
                "structured_edit": "EDIT",
                "apply_patch": "EDIT",
                "replace_in_file": "EDIT",
                "replace_file_safely": "EDIT",
                "search_code": "ANALYZE",
                "create_file": "EDIT",
                "delete_file": "EDIT",
                "run_tests": "TEST",
                "run_project": "TEST",
            }
            action = action_map.get(tool, "PLAN")
            return {"event": "agent_step", "action": action, "message": f"{action.title()} step"}
        if text.startswith("Agent: completed"):
            return {"event": "status_change", "state": "Completed"}
        return {"event": "system_log", "message": text}

    def _parse_event_payload(self, payload):
        if isinstance(payload, dict):
            return payload if payload.get("event") else None

        text = str(payload or "").strip()
        if not text:
            return None

        if text.startswith("{") and text.endswith("}"):
            try:
                data = json.loads(text)
            except Exception:
                data = None
            if isinstance(data, dict) and data.get("event"):
                return data

        return self._fallback_event_from_text(text)

    def _status_display(self, status: str, progress):
        if isinstance(progress, int):
            return f"{max(0, min(100, progress))}%"
        key = str(status or "").lower()
        if key in {"ok", "success", "completed", "done"}:
            return "OK"
        if key in {"error", "failed"}:
            return "ERR"
        if key in {"running", "in_progress", "working"}:
            return "RUN"
        return status or ""

    def _emit_activity_event(self, action: str, message: str, status: str = "", file_name: str = ""):
        self.activity_log.emit(f"{action}: {message}")
        self.activity_event.emit(
            {"time": _now(), "action": action, "message": message, "status": status, "file": file_name}
        )

    def _summarize_step(self, action: str, message: str, path: str = "") -> str:
        action_key = (action or "").upper()
        safe_path = str(path or "").strip()
        msg = " ".join(str(message or "").split())

        if action_key == "SCAN":
            return "I am scanning project files."
        if action_key == "READ":
            return f"I am reading: {os.path.basename(safe_path) or safe_path or 'source'}"
        if action_key == "MODE_SELECTED":
            return _clip(msg or "I selected an effort mode.", 100)
        if action_key == "TASK_SUMMARY":
            return "I prepared the final task summary."
        if action_key == "LANGUAGE_PARSED":
            return _clip(msg or "I parsed the language structure.", 100)
        if action_key == "EDIT":
            return f"I am updating {os.path.basename(safe_path) or safe_path or 'file'}."
        if action_key == "EDIT_METHOD_SELECTED":
            return _clip(msg or "I selected an edit method.", 100)
        if action_key == "STRUCTURE_FOUND":
            return f"I found structure in {os.path.basename(safe_path) or safe_path or 'file'}."
        if action_key == "EDIT_OPERATION":
            return _clip(msg or "I am executing a structured edit operation.", 100)
        if action_key == "OPERATION_EXECUTED":
            return _clip(msg or "I executed an edit operation.", 100)
        if action_key == "FALLBACK_USED":
            return f"I used safe fallback edit for {os.path.basename(safe_path) or safe_path or 'file'}."
        if action_key == "TEST":
            return "I am running validation/tests."
        if action_key == "VALIDATION_RESULT":
            return _clip(msg or "I received validation results.", 100)
        if action_key == "PLAN":
            return "I am planning required modifications."
        if action_key == "ANALYZE":
            return "I am analyzing the codebase context."
        if action_key == "VERIFY_SUCCESS":
            return f"I verified changes in {os.path.basename(safe_path) or safe_path or 'file'}."
        if action_key == "VERIFY_FAILED":
            return _clip(msg or "Verification failed.", 100)
        if action_key == "DONE":
            return "Task completed successfully."
        if action_key == "DONE_WITH_WARNINGS":
            return "Task completed with warnings."
        if action_key == "ERROR":
            return _clip(msg or "Operation failed.", 100)
        if safe_path:
            return _clip(f"{msg} ({safe_path})", 100)
        return _clip(msg or f"{action_key.title()} step", 100)

    def _event_details_text(self, event: dict) -> str:
        lines = []
        for key in ("action", "path", "status", "progress", "tool", "command"):
            value = event.get(key)
            if value is None or value == "":
                continue
            lines.append(f"- {key}: {value}")

        message = str(event.get("message") or "").strip()
        if message:
            lines.append("- message: " + message)

        if not lines:
            try:
                lines.append(json.dumps(event, ensure_ascii=False, indent=2))
            except Exception:
                lines.append(str(event))
        return "\n".join(lines)

    def _handle_event(self, event: dict):
        event_type = event.get("event")

        if event_type == "status_change":
            state = str(event.get("state") or "Idle")
            self._set_agent_state(state)
            self._emit_activity_event("LOG", f"Agent state: {state}", status=state)
            return

        if event_type == "agent_step":
            action = str(event.get("action") or "PLAN").upper()
            path = str(event.get("path") or "")
            status = str(event.get("status") or "")
            progress = event.get("progress")
            message = self._summarize_step(action, str(event.get("message") or ""), path)

            row = self._add_row(action, message, status=self._status_display(status, progress))
            if path:
                row.set_file(path)
            if isinstance(progress, int):
                row.set_progress(progress)
            row.set_details(self._event_details_text(event), "Details")
            if path and action == "EDIT":
                self._pending_edit_rows[path] = row

            self._emit_activity_event(action, message, status=status or "RUNNING", file_name=path)
            return

        if event_type == "task_summary":
            self._saw_task_summary_event = True
            title = str(event.get("title") or "Task Summary")
            status_value = str(event.get("status") or "completed")
            report_text = str(event.get("report_text") or "")
            if not report_text:
                report_lines = [
                    title,
                    f"Project status: {status_value}",
                    "",
                    "Completed Work:",
                    *[f"- {item}" for item in (event.get("completed_work") or [])],
                    "",
                    "Files Changed:",
                    *[f"- {item}" for item in (event.get("files_changed") or [])],
                    "",
                    "How to Run:",
                    *[f"{idx + 1}. {item}" for idx, item in enumerate(event.get("run_steps") or [])],
                    "",
                    "How to Test:",
                    *[f"{idx + 1}. {item}" for idx, item in enumerate(event.get("test_steps") or [])],
                    "",
                    "Notes:",
                    *[f"- {item}" for item in (event.get("notes") or [])],
                ]
                report_text = "\n".join([str(line) for line in report_lines if str(line).strip()])

            row = self._add_row(
                "TASK_SUMMARY",
                "I prepared the final task summary.",
                status="OK" if status_value.strip().lower() == "completed" else "WARN",
            )
            row.set_details(report_text, "View Report")
            self._emit_activity_event("TASK_SUMMARY", f"Task Summary ({status_value})", status=status_value.upper())

            self._set_summary_report(report_text, status=status_value)
            self._add_summary_card_to_chat(report_text)
            return

        if event_type == "file_edit":
            action = str(event.get("action") or "EDIT").upper()
            path = str(event.get("path") or "")
            status = str(event.get("status") or "OK")
            preview = str(event.get("preview") or "")
            message = self._summarize_step(action, str(event.get("message") or ""), path)

            row = self._pending_edit_rows.get(path)
            if row is None:
                row = self._add_row(action, message, status=self._status_display(status, None))
            else:
                row.set_message(message)
                row.set_status(self._status_display(status, None))
            row.set_file(path)
            row.clear_progress()

            details = self._event_details_text(event)
            if preview:
                details = details + "\n\nDiff Preview:\n" + preview
                row.set_details(details, "View Diff")
            else:
                row.set_details(details, "Details")
            if path:
                self._pending_edit_rows[path] = row

            self._emit_activity_event(action, message, status=status, file_name=path)
            return

        if event_type == "diff_update":
            path = str(event.get("path") or "")
            preview = str(event.get("preview") or "")
            row = self._pending_edit_rows.get(path)
            if row is None:
                row = self._add_row("EDIT", self._summarize_step("EDIT", "Prepared diff", path), status="OK")
                row.set_file(path)
                if path:
                    self._pending_edit_rows[path] = row
            if preview:
                row.set_details(preview, "View Diff")
            self._emit_activity_event("EDIT", f"Diff prepared for {os.path.basename(path) or path}", status="OK", file_name=path)
            return

        if event_type == "system_log":
            message = str(event.get("message") or "")
            if message:
                log_message = _clip(message, 120)
                row = self._add_row("LOG", log_message, status="RUN")
                if message != log_message:
                    row.set_details(message, "Details")
                self._emit_activity_event("LOG", log_message, status="INFO")
            return

        if event_type == "error":
            message = str(event.get("message") or "Unknown error")
            row = self._add_row("ERROR", _clip(message, 110), status="ERR")
            row.set_details(message, "Details")
            self._set_agent_state("Error")
            self._emit_activity_event("ERROR", _clip(message, 120), status="FAILED")
            return

    def on_stream_chunk(self, chunk):
        if self._is_streaming and self._active_mode != "agent":
            text = str(chunk or "")
            if not text:
                return
            self._stream_buffer += text
            if self._stream_bubble is None:
                self._stream_bubble = self._add_chat_message("assistant", "", title="Assistant")
            self._stream_bubble.set_text(self._stream_buffer)
            self._scroll_chat_to_bottom()
            return

        event = self._parse_event_payload(chunk)
        if not event:
            return
        self._handle_event(event)
        self._scroll_activity_to_bottom()

    def on_finished(self):
        self._is_streaming = False
        self._finish_send_state()
        if self._agent_state.lower() not in {"completed", "error"}:
            self._set_agent_state("Idle")

    def _finish_send_state(self):
        self._sending = False
        self.progress.setVisible(False)
        self.send_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def _add_chat_message(self, role: str, text: str, *, title: str = ""):
        if self.chat_layout.count() > 0:
            self.chat_layout.takeAt(self.chat_layout.count() - 1)

        self.chat_empty_label.setVisible(False)

        bubble = ChatBubble(role, text, title=title)
        bubble.setMaximumWidth(520)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        role_key = str(role or "assistant").lower()
        if role_key == "user":
            row.addStretch(1)
            row.addWidget(bubble)
        elif role_key == "summary":
            row.addWidget(bubble)
            row.addStretch(1)
        else:
            row.addWidget(bubble)
            row.addStretch(1)

        self.chat_layout.addLayout(row)
        self.chat_layout.addStretch(1)
        self._animate_widget_entry(bubble)
        self._chat_rows.append((row, bubble))
        if len(self._chat_rows) > 400:
            old_row, old_bubble = self._chat_rows.pop(0)
            old_bubble.deleteLater()
            while old_row.count():
                item = old_row.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()

        self._scroll_chat_to_bottom()
        return bubble

    def _clear_chat_messages(self):
        self._chat_rows = []
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.chat_empty_label = QLabel("Conversation will appear here.")
        self.chat_empty_label.setObjectName("MutedText")
        self.chat_empty_label.setWordWrap(True)
        self.chat_layout.addWidget(self.chat_empty_label)
        self.chat_layout.addStretch(1)

    def _add_summary_card_to_chat(self, report_text: str):
        if not report_text:
            return
        self._summary_added_to_chat = True
        self._add_chat_message("summary", report_text, title="Task Summary")

    def _set_summary_report(self, report_text: str, *, status: str = ""):
        self._summary_report_text = str(report_text or "")
        self._summary_status = str(status or "").strip()

        if not self._summary_report_text and not self._summary_status:
            self.summary_status_label.setText("No summary yet.")
            self.summary_text.setPlainText("Task summary will appear here after completion.")
            return

        if self._summary_status:
            self.summary_status_label.setText(f"Status: {self._summary_status}")
        else:
            self.summary_status_label.setText("Status: completed")

        self.summary_text.setPlainText(self._summary_report_text or "No summary report was generated.")

    def _add_row(self, action: str, message: str, *, status: str = "") -> TimelineRow:
        if self.timeline_layout.count() > 0:
            self.timeline_layout.takeAt(self.timeline_layout.count() - 1)

        self.empty_timeline_label.setVisible(False)

        row = TimelineRow(action, message, status=status)
        self.timeline_layout.addWidget(row)
        self.timeline_layout.addStretch(1)
        self._animate_widget_entry(row)
        self._timeline_rows.append(row)

        if len(self._timeline_rows) > self._max_timeline_rows:
            old = self._timeline_rows.pop(0)
            self.timeline_layout.removeWidget(old)
            old.deleteLater()

        self._apply_step_filter()
        self._scroll_activity_to_bottom()
        return row

    def _apply_step_filter(self):
        if not hasattr(self, "step_filter"):
            return
        selected = str(self.step_filter.currentData() or "ALL").upper()
        for row in self._timeline_rows:
            if selected == "ALL":
                row.setVisible(True)
            else:
                row.setVisible(str(getattr(row, "action", "")).upper() == selected)

    def _set_agent_state(self, state: str):
        self._agent_state = state or "Idle"
        self.agent_status_value.setText(self._agent_state)

        state_key = self._agent_state.lower()
        color = "#6e7681"
        if state_key in {"working", "completed"}:
            color = "#3fb950"
        elif state_key in {"thinking", "cancelling"}:
            color = "#d29922"
        elif state_key == "error":
            color = "#f85149"

        self.agent_status_dot.setProperty("dotColor", color)
        self.agent_status_dot.style().unpolish(self.agent_status_dot)
        self.agent_status_dot.style().polish(self.agent_status_dot)

    def _scroll_activity_to_bottom(self):
        QTimer.singleShot(0, lambda: self.scroll.verticalScrollBar().setValue(self.scroll.verticalScrollBar().maximum()))

    def _scroll_chat_to_bottom(self):
        QTimer.singleShot(
            0,
            lambda: self.chat_scroll.verticalScrollBar().setValue(self.chat_scroll.verticalScrollBar().maximum()),
        )

    def _animate_widget_entry(self, widget: QWidget):
        if widget is None:
            return
        try:
            effect = QGraphicsOpacityEffect(widget)
            widget.setGraphicsEffect(effect)
            animation = QPropertyAnimation(effect, b"opacity", widget)
            animation.setDuration(220)
            animation.setStartValue(0.0)
            animation.setEndValue(1.0)
            animation.setEasingCurve(QEasingCurve.OutCubic)
            self._animations.append(animation)

            def _on_finished():
                widget.setGraphicsEffect(None)
                if animation in self._animations:
                    self._animations.remove(animation)

            animation.finished.connect(_on_finished)
            animation.start()
        except Exception:
            return

    def _start_typewriter(self, bubble: ChatBubble, text: str):
        if bubble is None:
            return
        value = str(text or "")
        if not value:
            bubble.set_text("")
            return

        if len(value) <= 120:
            step = 2
            interval_ms = 12
        elif len(value) <= 600:
            step = 4
            interval_ms = 8
        else:
            step = 8
            interval_ms = 5

        bubble.set_text("")
        state = {"idx": 0}
        timer = QTimer(self)
        self._typing_timers.append(timer)

        def _tick():
            if state["idx"] >= len(value):
                bubble.set_text(value)
                timer.stop()
                if timer in self._typing_timers:
                    self._typing_timers.remove(timer)
                timer.deleteLater()
                return
            state["idx"] = min(len(value), state["idx"] + step)
            bubble.set_text(value[: state["idx"]])
            self._scroll_chat_to_bottom()

        timer.timeout.connect(_tick)
        timer.start(interval_ms)

    def stop_model(self):
        try:
            if self.current_worker and self.current_worker.isRunning():
                self.current_worker.cancel()
                self.logger.info("Cancellation requested by user")
        except Exception:
            self.logger.exception("Failed to request cancellation")

        self._add_row("LOG", "Cancellation requested", status="RUN")
        self._emit_activity_event("LOG", "Cancellation requested", status="RUNNING")
        self._set_agent_state("Thinking")

    def _current_mode(self) -> str:
        if self._mode_getter is not None:
            try:
                return str(self._mode_getter() or "chat")
            except Exception:
                pass
        return str(self.mode_inline.currentData() or "chat")

    def set_mode_getter(self, getter):
        self._mode_getter = getter

    def set_selected_files_provider(self, provider):
        self._selected_files_provider = provider

    def _extract_project_dir_from_message(self, message: str):
        try:
            matches = re.findall(r"[A-Za-z]:[^\s]+", message)
            for candidate in matches:
                path = os.path.normpath(candidate)
                if os.path.isdir(path):
                    return path
        except Exception:
            pass
        return None

    def clear_chat(self):
        self._clear_timeline()
        self._clear_chat_messages()
        self._set_summary_report("", status="")
        self.input_text.clear()
        self.orchestrator.clear_history(self.model_type)
        self._set_agent_state("Idle")
        self._auto_save()

    def set_auto_save_handler(self, handler):
        self._auto_save_handler = handler

    def _auto_save(self):
        try:
            if self._auto_save_handler:
                self._auto_save_handler(self.orchestrator.export_state())
        except Exception:
            self.logger.exception("Auto-save handler failed")

    def reset_chat_view(self):
        self._clear_timeline()
        self._clear_chat_messages()
        self._set_summary_report("", status="")
        self.input_text.clear()
        self._set_agent_state("Idle")

    def _clear_timeline(self):
        self._pending_edit_rows = {}
        self._timeline_rows = []
        self._saw_task_summary_event = False
        while self.timeline_layout.count():
            item = self.timeline_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.empty_timeline_label = QLabel("Agent activity will appear here.")
        self.empty_timeline_label.setObjectName("MutedText")
        self.empty_timeline_label.setWordWrap(True)
        self.timeline_layout.addWidget(self.empty_timeline_label)
        self.timeline_layout.addStretch(1)

    def _render_chat_from_history(self):
        self._clear_chat_messages()
        try:
            rendered_any = False
            for bucket_name in ("chat", "agent"):
                entries = self.orchestrator.conversation_history.get(bucket_name, []) or []
                if not entries:
                    continue
                for item in entries[-80:]:
                    if not isinstance(item, dict):
                        continue
                    role = str(item.get("role") or "").strip().lower()
                    if role not in {"user", "assistant"}:
                        continue
                    content = str(item.get("content") or "").strip()
                    if not content:
                        continue
                    title = "You" if role == "user" else "Assistant"
                    self._add_chat_message(role, content, title=title)
                    rendered_any = True
            if not rendered_any:
                self._clear_chat_messages()
        except Exception:
            self._clear_chat_messages()

    def update_language(self, _lang: str):
        try:
            config = MODELS_CONFIG.get(self.model_type, {})
            self.chat_title.setText(config.get("description", "Live Coding Agent"))
        except Exception:
            self.chat_title.setText("Live Coding Agent")

    def _summarize_agent_result(self, text: str) -> str:
        payload = str(text or "")
        if "===file:" in payload and "===endfile===" in payload:
            file_count = payload.count("===file:")
            return f"Agent generated {file_count} file block(s)"
        return "Project updated successfully" if payload.strip() else "Agent completed"

    def _emit_file_blocks_if_present(self, text: str):
        if text and "===file:" in text and "===endfile===" in text:
            self.file_blocks.emit(text)
