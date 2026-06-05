import json
import os
import re
import shutil
import sys
from hashlib import sha1
from datetime import datetime

from PyQt5.QtCore import QFileInfo, QRect, QSize, Qt, QSortFilterProxyModel, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QStandardItem, QStandardItemModel, QTextFormat
from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QComboBox,
    QFileDialog,
    QFileIconProvider,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QInputDialog,
    QMenu,
    QPushButton,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QStatusBar,
    QToolButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from config.settings import GUI_CONFIG, MODEL_PROVIDER, MODELS_CONFIG
from src.app_logging import get_logger
from src.file_blocks import apply_file_blocks_to_project
from src.ollama_client import ModelOrchestrator
from src.path_safety import is_safe_project_path
from src.project_context import ProjectContextIndexer, ProjectFileWatcher, ProjectScanDiff
from src.widgets.chat_widget2 import ChatWidget


CONTEXT_MARKER = "PROJECT_CONTEXT_V2"
CONTEXT_BUDGET_BYTES = 1_500_000

ACTION_COLORS = {
    "TASK": "#6e7681",
    "TASK_SUMMARY": "#d29922",
    "SCAN": "#1f6feb",
    "READ": "#3fb950",
    "ANALYZE": "#7c3aed",
    "PLAN": "#d29922",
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


class LineNumberArea(QWidget):
    def __init__(self, editor):
        super().__init__(editor)
        self.code_editor = editor
        self.setObjectName("LineNumberArea")

    def sizeHint(self):
        return QSize(self.code_editor.line_number_area_width(), 0)

    def paintEvent(self, event):
        self.code_editor.line_number_area_paint_event(event)


class CodeEditor(QPlainTextEdit):
    cursor_info_changed = pyqtSignal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.line_number_area = LineNumberArea(self)
        self.blockCountChanged.connect(self.update_line_number_area_width)
        self.updateRequest.connect(self.update_line_number_area)
        self.cursorPositionChanged.connect(self._emit_cursor_info)
        self.cursorPositionChanged.connect(self.highlight_current_line)

        self.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.setFont(QFont("Consolas", 10))
        self.update_line_number_area_width(0)
        self.highlight_current_line()

    def line_number_area_width(self):
        digits = 1
        max_blocks = max(1, self.blockCount())
        while max_blocks >= 10:
            max_blocks //= 10
            digits += 1
        return 10 + self.fontMetrics().horizontalAdvance("9") * digits

    def update_line_number_area_width(self, _):
        self.setViewportMargins(self.line_number_area_width(), 0, 0, 0)

    def update_line_number_area(self, rect, dy):
        if dy:
            self.line_number_area.scroll(0, dy)
        else:
            self.line_number_area.update(0, rect.y(), self.line_number_area.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self.update_line_number_area_width(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        content_rect = self.contentsRect()
        self.line_number_area.setGeometry(
            QRect(content_rect.left(), content_rect.top(), self.line_number_area_width(), content_rect.height())
        )

    def line_number_area_paint_event(self, event):
        painter = QPainter(self.line_number_area)
        painter.fillRect(event.rect(), QColor("#0F1724"))

        block = self.firstVisibleBlock()
        block_number = block.blockNumber()
        top = int(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        bottom = top + int(self.blockBoundingRect(block).height())

        while block.isValid() and top <= event.rect().bottom():
            if block.isVisible() and bottom >= event.rect().top():
                number = str(block_number + 1)
                painter.setPen(QColor("#8B949E"))
                painter.drawText(
                    0,
                    top,
                    self.line_number_area.width() - 6,
                    self.fontMetrics().height(),
                    Qt.AlignRight | Qt.AlignVCenter,
                    number,
                )
            block = block.next()
            top = bottom
            bottom = top + int(self.blockBoundingRect(block).height())
            block_number += 1

    def highlight_current_line(self):
        extra = []
        if not self.isReadOnly():
            selection = QTextEdit.ExtraSelection()
            selection.format.setBackground(QColor("#121C2A"))
            selection.format.setProperty(QTextFormat.FullWidthSelection, True)
            selection.cursor = self.textCursor()
            selection.cursor.clearSelection()
            extra.append(selection)
        self.setExtraSelections(extra)

    def _emit_cursor_info(self):
        cursor = self.textCursor()
        self.cursor_info_changed.emit(cursor.blockNumber() + 1, cursor.columnNumber() + 1)


class ActivityButton(QPushButton):
    def __init__(self, icon_text: str, label: str, key: str):
        super().__init__(f"{icon_text}\n{label}")
        self.key = key
        self.setObjectName("ActivityButton")
        self.setCheckable(True)
        self.setMinimumHeight(62)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.logger = get_logger("ai_agnt.gui")
        self.orchestrator = ModelOrchestrator()
        self.project_dir = None

        self._open_file_tabs = {}
        self._context_cache = {}

        self.project_indexer = None
        self.project_watcher = None
        self._scan_in_progress = False

        self.global_chat_store_dir = os.path.join(os.getcwd(), "chats", "global")
        self.projects_chat_root_dir = os.path.join(os.getcwd(), "chats", "projects")
        os.makedirs(self.global_chat_store_dir, exist_ok=True)
        os.makedirs(self.projects_chat_root_dir, exist_ok=True)

        self.chat_store_dir = self.global_chat_store_dir
        self.current_chat_store_dir = self.chat_store_dir
        self.current_chat_path = None
        self.current_chat_created_at = None
        self.current_chat_title = None
        self.chat_list = None
        self.chat_list_secondary = None
        self.current_project_entry = None

        self.agnt_state_dir = os.path.join(os.getcwd(), ".agnt")
        self.projects_registry_path = os.path.join(self.agnt_state_dir, "projects.json")
        self.projects_registry = {"projects": []}
        self._projects_table_block = False

        self.setWindowTitle("AGNT - AI Coding Workspace")
        self.resize(GUI_CONFIG.get("window_width", 1500), GUI_CONFIG.get("window_height", 900))

        self.setup_ui()
        self._load_projects_registry()
        self._refresh_projects_manager()
        self.setup_models()
        self.create_new_chat()
        self.update_chat_list()
        self.check_ollama_connection()
        self._clear_console_startup()
        self.logger.info("Main window initialized")

    # ---------------------------- UI setup ---------------------------- #

    def setup_ui(self):
        root = QWidget()
        self.setCentralWidget(root)

        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 0)
        layout.setSpacing(8)

        # Build status bar early because editor widgets can emit cursor/language
        # updates during initialization.
        self._setup_status_bar()

        layout.addWidget(self._build_top_toolbar())

        self.main_splitter = QSplitter(Qt.Horizontal)
        self.main_splitter.setObjectName("MainSplitter")
        self.main_splitter.setHandleWidth(1)
        layout.addWidget(self.main_splitter, 1)

        self.main_splitter.addWidget(self._build_left_shell())
        self.main_splitter.addWidget(self._build_center_panel())
        self.main_splitter.addWidget(self._build_chat_panel())
        self.main_splitter.setSizes([360, 930, 430])

        self.menuBar().setVisible(False)

    def _build_top_toolbar(self) -> QWidget:
        toolbar = QFrame()
        toolbar.setObjectName("TopToolbar")

        row = QHBoxLayout(toolbar)
        row.setContentsMargins(12, 8, 12, 8)
        row.setSpacing(8)

        self.quick_actions_button = QToolButton()
        self.quick_actions_button.setObjectName("QuickActionsButton")
        self.quick_actions_button.setText("Workspace")
        self.quick_actions_button.setPopupMode(QToolButton.InstantPopup)
        actions_menu = QMenu(self.quick_actions_button)
        actions_menu.addAction("New File", self.create_new_file)
        actions_menu.addAction("Open Folder", self.select_project_folder)
        actions_menu.addAction("Settings", self.open_settings_tab)
        self.quick_actions_button.setMenu(actions_menu)
        row.addWidget(self.quick_actions_button)

        row.addSpacing(8)

        self.ollama_indicator = QLabel("● Ollama: Checking...")
        self.ollama_indicator.setObjectName("OllamaIndicator")
        self.ollama_indicator.setProperty("connected", False)
        row.addWidget(self.ollama_indicator)

        row.addStretch(1)

        self.run_agent_button = QPushButton("Run Agent")
        self.run_agent_button.setObjectName("RunAgentButton")
        self.run_agent_button.clicked.connect(self.run_agent_from_toolbar)
        row.addWidget(self.run_agent_button)

        return toolbar

    def _build_left_shell(self) -> QWidget:
        shell = QFrame()
        shell.setObjectName("LeftShell")
        shell_layout = QHBoxLayout(shell)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)

        self.activity_bar = self._build_activity_bar()
        shell_layout.addWidget(self.activity_bar)

        self.left_stack = QStackedWidget()
        self.left_stack.setObjectName("LeftStack")
        self.left_stack.addWidget(self._build_left_panel())
        self.left_stack.addWidget(self._build_projects_panel())
        self.left_stack.addWidget(self._build_search_panel())
        self.left_stack.addWidget(self._build_git_panel())
        self.left_stack.addWidget(self._build_chats_panel())
        self.left_stack.addWidget(self._build_tools_panel())
        shell_layout.addWidget(self.left_stack, 1)

        self._set_activity("explorer")
        return shell

    def _build_activity_bar(self) -> QWidget:
        panel = QFrame()
        panel.setObjectName("ActivityBar")
        panel.setFixedWidth(84)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 10, 8, 10)
        layout.setSpacing(8)

        self.activity_buttons = {}
        items = [
            ("E", "Explorer", "explorer"),
            ("P", "Projects", "projects"),
            ("S", "Search", "search"),
            ("G", "Git", "git"),
            ("C", "Chats", "chats"),
            ("T", "Tools", "tools"),
        ]
        for icon_text, label, key in items:
            btn = ActivityButton(icon_text, label, key)
            btn.clicked.connect(lambda _checked=False, k=key: self._set_activity(k))
            layout.addWidget(btn)
            self.activity_buttons[key] = btn

        layout.addStretch(1)
        return panel

    def _set_activity(self, key: str):
        mapping = {
            "explorer": 0,
            "projects": 1,
            "search": 2,
            "git": 3,
            "chats": 4,
            "tools": 5,
        }
        idx = mapping.get(key, 0)
        self.left_stack.setCurrentIndex(idx)
        for name, btn in self.activity_buttons.items():
            btn.setChecked(name == key)

    def _build_left_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        panel.setMinimumWidth(270)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.setSpacing(8)
        explorer_title = QLabel("Project Explorer")
        explorer_title.setObjectName("PanelTitle")
        header.addWidget(explorer_title)
        header.addStretch(1)
        self.add_explorer_item_button = QPushButton("＋")
        self.add_explorer_item_button.setObjectName("IconButton")
        self.add_explorer_item_button.setToolTip("Refresh")
        self.add_explorer_item_button.clicked.connect(self.populate_project_tree)
        header.addWidget(self.add_explorer_item_button)
        layout.addLayout(header)

        self.project_name_label = QLabel("No Project")
        self.project_name_label.setObjectName("ProjectName")
        layout.addWidget(self.project_name_label)

        self.project_path_label = QLabel("Select a project folder to start")
        self.project_path_label.setWordWrap(True)
        self.project_path_label.setObjectName("MutedText")
        layout.addWidget(self.project_path_label)

        self.project_search = QLineEdit()
        self.project_search.setPlaceholderText("Search files...")
        self.project_search.textChanged.connect(self.on_project_filter_changed)
        layout.addWidget(self.project_search)

        self.project_tree_model = QStandardItemModel()
        self.project_tree_model.setHorizontalHeaderLabels(["Name"])

        self.project_tree_proxy = QSortFilterProxyModel(self)
        self.project_tree_proxy.setSourceModel(self.project_tree_model)
        self.project_tree_proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.project_tree_proxy.setFilterKeyColumn(0)
        try:
            self.project_tree_proxy.setRecursiveFilteringEnabled(True)
        except Exception:
            pass

        self.project_tree = QTreeView()
        self.project_tree.setModel(self.project_tree_proxy)
        self.project_tree.setHeaderHidden(True)
        self.project_tree.clicked.connect(self.open_file_from_tree_index)
        self.project_tree.doubleClicked.connect(self.open_file_from_tree_index)
        self.project_tree.setAlternatingRowColors(True)
        layout.addWidget(self.project_tree, 1)

        chats_header = QHBoxLayout()
        chats_title = QLabel("Previous Chats")
        chats_title.setObjectName("PanelTitle")
        chats_header.addWidget(chats_title)
        chats_header.addStretch(1)
        self.new_chat_sidebar_button = QPushButton("New")
        self.new_chat_sidebar_button.setObjectName("IconButton")
        self.new_chat_sidebar_button.clicked.connect(self.create_new_chat)
        chats_header.addWidget(self.new_chat_sidebar_button)
        layout.addLayout(chats_header)

        self.chat_list = QListWidget()
        self.chat_list.setObjectName("ChatHistoryList")
        self.chat_list.setMaximumHeight(190)
        self.chat_list.itemClicked.connect(self.open_chat_from_list)
        layout.addWidget(self.chat_list)

        return panel

    def _build_center_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("WorkspacePanel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.center_splitter = QSplitter(Qt.Vertical)
        self.center_splitter.setObjectName("CenterSplitter")
        self.center_splitter.setHandleWidth(1)

        self.editor_tabs = QTabWidget()
        self.editor_tabs.setDocumentMode(True)
        self.editor_tabs.setTabsClosable(True)
        self.editor_tabs.tabCloseRequested.connect(self.close_editor_tab)
        self.editor_tabs.currentChanged.connect(self.on_editor_tab_changed)

        self.editor_placeholder = CodeEditor()
        self.editor_placeholder.setReadOnly(True)
        self.editor_placeholder.cursor_info_changed.connect(self._update_cursor_status)
        self.editor_placeholder.setPlainText("Open a file from Project Explorer to start editing context.")
        self.editor_tabs.addTab(self.editor_placeholder, "Welcome")

        self.console_tabs = QTabWidget()
        self.console_tabs.setObjectName("ConsoleTabs")
        self.console_tabs.setDocumentMode(True)

        self.console_table = QTableWidget(0, 3)
        self.console_table.setHorizontalHeaderLabels(["Time", "Type", "Message"])
        self.console_table.verticalHeader().setVisible(False)
        self.console_table.setShowGrid(False)
        self.console_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.console_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.console_table.horizontalHeader().setStretchLastSection(True)
        self.console_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.console_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.console_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.console_table.setWordWrap(False)
        self.console_tabs.addTab(self.console_table, "Console")

        self.terminal_output = QPlainTextEdit()
        self.terminal_output.setReadOnly(True)
        self.terminal_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console_tabs.addTab(self.terminal_output, "Terminal")

        self.problems_output = QPlainTextEdit()
        self.problems_output.setReadOnly(True)
        self.problems_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console_tabs.addTab(self.problems_output, "Problems")

        self.output_output = QPlainTextEdit()
        self.output_output.setReadOnly(True)
        self.output_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console_tabs.addTab(self.output_output, "Output")

        self.git_output = QPlainTextEdit()
        self.git_output.setReadOnly(True)
        self.git_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console_tabs.addTab(self.git_output, "Git")

        self.debug_output = QPlainTextEdit()
        self.debug_output.setReadOnly(True)
        self.debug_output.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console_tabs.addTab(self.debug_output, "Debug")

        self.center_splitter.addWidget(self.editor_tabs)
        self.center_splitter.addWidget(self.console_tabs)
        self.center_splitter.setStretchFactor(0, 3)
        self.center_splitter.setStretchFactor(1, 1)
        self.center_splitter.setSizes([650, 220])

        layout.addWidget(self.center_splitter, 1)
        return panel

    def _create_model_selector(self):
        combo = QComboBox()
        combo.setFixedWidth(250)
        combo.currentIndexChanged.connect(self.on_model_selector_changed)
        return combo

    def _build_chat_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("ChatPanel")

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(0)

        self.chat_widget = ChatWidget(self.orchestrator)
        self.chat_widget.set_auto_save_handler(self.auto_save_current_chat)
        self.chat_widget.activity_log.connect(self.on_agent_activity)
        self.chat_widget.activity_event.connect(self.on_agent_activity_event)
        self.chat_widget.file_blocks.connect(self.on_model_file_blocks)
        layout.addWidget(self.chat_widget)

        return panel

    def _build_projects_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        title = QLabel("Projects Manager")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)

        self.projects_filter_input = QLineEdit()
        self.projects_filter_input.setPlaceholderText("Search projects by name or path...")
        self.projects_filter_input.textChanged.connect(self._refresh_projects_manager)
        layout.addWidget(self.projects_filter_input)

        self.projects_table = QTableWidget(0, 4)
        self.projects_table.setHorizontalHeaderLabels(["Project", "Path", "Last Opened", "Chats"])
        self.projects_table.verticalHeader().setVisible(False)
        self.projects_table.setShowGrid(False)
        self.projects_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.projects_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.projects_table.setSelectionMode(QTableWidget.SingleSelection)
        self.projects_table.horizontalHeader().setStretchLastSection(False)
        self.projects_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.projects_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.projects_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.projects_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.projects_table.itemSelectionChanged.connect(self._on_projects_selection_changed)
        self.projects_table.doubleClicked.connect(self.open_selected_project_from_manager)
        layout.addWidget(self.projects_table, 1)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.projects_open_button = QPushButton("Open Project")
        self.projects_open_button.clicked.connect(self.open_selected_project_from_manager)
        actions.addWidget(self.projects_open_button)

        self.projects_remove_button = QPushButton("Remove from List")
        self.projects_remove_button.clicked.connect(self.remove_selected_project_from_registry)
        actions.addWidget(self.projects_remove_button)

        self.projects_delete_folder_button = QPushButton("Delete Project Folder")
        self.projects_delete_folder_button.clicked.connect(self.delete_selected_project_folder)
        actions.addWidget(self.projects_delete_folder_button)
        layout.addLayout(actions)

        chats_title = QLabel("Project Chats")
        chats_title.setObjectName("PanelTitle")
        layout.addWidget(chats_title)

        self.projects_chat_scope_label = QLabel("No project selected")
        self.projects_chat_scope_label.setObjectName("MutedText")
        self.projects_chat_scope_label.setWordWrap(True)
        layout.addWidget(self.projects_chat_scope_label)

        self.projects_chat_search = QLineEdit()
        self.projects_chat_search.setPlaceholderText("Search chats in selected project...")
        self.projects_chat_search.textChanged.connect(self._refresh_project_chats_manager_list)
        layout.addWidget(self.projects_chat_search)

        self.projects_chat_list = QListWidget()
        self.projects_chat_list.itemDoubleClicked.connect(self.open_selected_project_chat)
        layout.addWidget(self.projects_chat_list, 1)

        chat_actions = QHBoxLayout()
        chat_actions.setSpacing(8)
        self.projects_chat_open_btn = QPushButton("Open Chat")
        self.projects_chat_open_btn.clicked.connect(self.open_selected_project_chat)
        chat_actions.addWidget(self.projects_chat_open_btn)

        self.projects_chat_new_btn = QPushButton("New Chat")
        self.projects_chat_new_btn.clicked.connect(self.create_chat_for_selected_project)
        chat_actions.addWidget(self.projects_chat_new_btn)

        self.projects_chat_rename_btn = QPushButton("Rename")
        self.projects_chat_rename_btn.clicked.connect(self.rename_selected_project_chat)
        chat_actions.addWidget(self.projects_chat_rename_btn)

        self.projects_chat_delete_btn = QPushButton("Delete")
        self.projects_chat_delete_btn.clicked.connect(self.delete_selected_project_chat)
        chat_actions.addWidget(self.projects_chat_delete_btn)
        layout.addLayout(chat_actions)

        return panel

    def _build_search_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        title = QLabel("Search")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search in project files...")
        layout.addWidget(self.search_input)
        self.search_results = QPlainTextEdit()
        self.search_results.setReadOnly(True)
        self.search_results.setPlainText("Search results will appear here.")
        layout.addWidget(self.search_results, 1)
        return panel

    def _build_git_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QLabel("Git")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)
        hint = QLabel("Git status and actions can be added here.")
        hint.setWordWrap(True)
        hint.setObjectName("MutedText")
        layout.addWidget(hint)
        layout.addStretch(1)
        return panel

    def _build_chats_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        header = QHBoxLayout()
        title = QLabel("Previous Chats")
        title.setObjectName("PanelTitle")
        header.addWidget(title)
        header.addStretch(1)
        new_chat_btn = QPushButton("New")
        new_chat_btn.setObjectName("IconButton")
        new_chat_btn.clicked.connect(self.create_new_chat)
        header.addWidget(new_chat_btn)
        layout.addLayout(header)

        info = QLabel("Only chats for the active project are shown here.")
        info.setWordWrap(True)
        info.setObjectName("MutedText")
        layout.addWidget(info)

        self.chat_search_input = QLineEdit()
        self.chat_search_input.setPlaceholderText("Search chats...")
        self.chat_search_input.textChanged.connect(self.update_chat_list)
        layout.addWidget(self.chat_search_input)

        self.chat_list_secondary = QListWidget()
        self.chat_list_secondary.itemDoubleClicked.connect(self.open_chat_from_list)
        self.chat_list_secondary.itemClicked.connect(self.open_chat_from_list)
        layout.addWidget(self.chat_list_secondary, 1)

        chat_actions = QHBoxLayout()
        chat_actions.setSpacing(8)
        open_chat_btn = QPushButton("Open")
        open_chat_btn.clicked.connect(self.open_selected_chat)
        chat_actions.addWidget(open_chat_btn)

        rename_chat_btn = QPushButton("Rename")
        rename_chat_btn.clicked.connect(self.rename_selected_chat)
        chat_actions.addWidget(rename_chat_btn)

        delete_chat_btn = QPushButton("Delete")
        delete_chat_btn.clicked.connect(self.delete_selected_chat)
        chat_actions.addWidget(delete_chat_btn)
        layout.addLayout(chat_actions)
        return panel

    def _build_tools_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        title = QLabel("Tools")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)
        apply_btn = QPushButton("Apply Model File Blocks")
        apply_btn.clicked.connect(self.apply_model_changes)
        layout.addWidget(apply_btn)
        open_btn = QPushButton("Open File")
        open_btn.clicked.connect(self.open_file)
        layout.addWidget(open_btn)
        layout.addStretch(1)
        return panel

    def _build_settings_panel(self) -> QWidget:
        panel = QWidget()
        panel.setObjectName("Sidebar")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QLabel("Settings")
        title.setObjectName("PanelTitle")
        layout.addWidget(title)
        hint = QLabel("Theme and advanced settings can be configured here.")
        hint.setWordWrap(True)
        hint.setObjectName("MutedText")
        layout.addWidget(hint)
        layout.addStretch(1)
        return panel

    def _setup_status_bar(self):
        self.status_bar = QStatusBar()
        self.status_bar.setObjectName("BottomStatus")
        self.setStatusBar(self.status_bar)

        self.status_project = QLabel("main")
        self.status_issues = QLabel("⚠ 0   ⛔ 0")
        self.status_ai = QLabel("● AI Ready")
        self.status_language = QLabel("Text")
        self.status_encoding = QLabel("UTF-8")
        self.status_cursor = QLabel("Ln 1, Col 1")
        self.status_runtime = QLabel(f"Python {sys.version_info.major}.{sys.version_info.minor}")
        # Compatibility aliases for status naming variants.
        self.status_branch = self.status_project
        self.status_errors = self.status_issues

        self._warning_count = 0
        self._error_count = 0

        self.status_bar.addPermanentWidget(self.status_project)
        self.status_bar.addPermanentWidget(self.status_issues)
        self.status_bar.addPermanentWidget(self.status_ai)
        self.status_bar.addPermanentWidget(self.status_language)
        self.status_bar.addPermanentWidget(self.status_encoding)
        self.status_bar.addPermanentWidget(self.status_cursor)
        self.status_bar.addPermanentWidget(self.status_runtime)
        self.status_bar.showMessage("Ready")

    def setup_menu(self):
        menubar = self.menuBar()

        menu_file = menubar.addMenu("File")

        action_new_chat = QAction("New Chat", self)
        action_new_chat.triggered.connect(self.create_new_chat)
        menu_file.addAction(action_new_chat)

        action_select_project = QAction("Select Project Folder", self)
        action_select_project.triggered.connect(self.select_project_folder)
        menu_file.addAction(action_select_project)

        action_open_file = QAction("Open File", self)
        action_open_file.triggered.connect(self.open_file)
        menu_file.addAction(action_open_file)

        menu_file.addSeparator()

        action_exit = QAction("Exit", self)
        action_exit.triggered.connect(self.close)
        menu_file.addAction(action_exit)

        menu_tools = menubar.addMenu("Tools")
        action_apply_blocks = QAction("Apply Model File Blocks", self)
        action_apply_blocks.triggered.connect(self.apply_model_changes)
        menu_tools.addAction(action_apply_blocks)

    def setup_models(self):
        if hasattr(self.chat_widget, "provider_inline"):
            try:
                self.chat_widget.provider_inline.currentIndexChanged.disconnect(self.on_provider_changed)
            except Exception:
                pass
            active_provider = getattr(self.orchestrator.client, "primary_provider_name", MODEL_PROVIDER)
            for idx in range(self.chat_widget.provider_inline.count()):
                if self.chat_widget.provider_inline.itemData(idx) == active_provider:
                    self.chat_widget.provider_inline.setCurrentIndex(idx)
                    break
            self.chat_widget.provider_inline.currentIndexChanged.connect(self.on_provider_changed)

        try:
            self.chat_widget.model_inline.currentIndexChanged.disconnect(self.on_hidden_model_changed)
        except Exception:
            pass
        self.chat_widget.model_inline.clear()

        models = []
        try:
            models = self.orchestrator.client.get_models_sync()
        except Exception:
            models = []

        if models:
            for model_name in models:
                self.chat_widget.model_inline.addItem(model_name, model_name)
        else:
            for key, value in MODELS_CONFIG.items():
                desc = value.get("description", key)
                self.chat_widget.model_inline.addItem(desc, key)

        self.chat_widget.model_inline.currentIndexChanged.connect(self.on_hidden_model_changed)

        if self.chat_widget.model_inline.count() > 0:
            self.chat_widget.model_inline.setCurrentIndex(0)
            self.on_model_changed(0)

    # ---------------------------- projects registry ---------------------------- #

    def _normalize_path(self, path: str) -> str:
        return os.path.normpath(os.path.abspath(path or ""))

    def _project_slug_for_path(self, path: str) -> str:
        norm = self._normalize_path(path)
        base_name = os.path.basename(norm) or "project"
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", base_name).strip("._-").lower() or "project"
        digest = sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:8]
        return f"{safe}_{digest}"

    def _project_chat_folder_for_path(self, path: str) -> str:
        slug = self._project_slug_for_path(path)
        rel = os.path.join("chats", "projects", slug)
        return rel.replace("\\", "/")

    def _load_projects_registry(self):
        os.makedirs(self.agnt_state_dir, exist_ok=True)
        if not os.path.isfile(self.projects_registry_path):
            self.projects_registry = {"projects": []}
            self._save_projects_registry()
            return
        try:
            with open(self.projects_registry_path, "r", encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
            if isinstance(payload, dict) and isinstance(payload.get("projects"), list):
                self.projects_registry = payload
            else:
                self.projects_registry = {"projects": []}
        except Exception:
            self.logger.exception("Failed to load projects registry")
            self.projects_registry = {"projects": []}

    def _save_projects_registry(self):
        try:
            os.makedirs(os.path.dirname(self.projects_registry_path), exist_ok=True)
            with open(self.projects_registry_path, "w", encoding="utf-8") as file_obj:
                json.dump(self.projects_registry, file_obj, ensure_ascii=False, indent=2)
        except Exception:
            self.logger.exception("Failed to save projects registry")

    def _find_project_entry(self, path: str):
        norm = self._normalize_path(path)
        for entry in self.projects_registry.get("projects", []):
            entry_path = self._normalize_path(entry.get("path", ""))
            if entry_path == norm:
                return entry
        return None

    def _resolve_chat_folder(self, chat_folder: str) -> str:
        folder = str(chat_folder or "").strip()
        if not folder:
            return self.global_chat_store_dir
        if os.path.isabs(folder):
            return self._normalize_path(folder)
        return self._normalize_path(os.path.join(os.getcwd(), folder))

    def _set_chat_store_dir(self, directory: str):
        safe_dir = self._normalize_path(directory)
        os.makedirs(safe_dir, exist_ok=True)
        self.chat_store_dir = safe_dir
        self.current_chat_store_dir = safe_dir

    def _count_chats_in_folder(self, folder_path: str) -> int:
        folder = self._resolve_chat_folder(folder_path)
        if not os.path.isdir(folder):
            return 0
        try:
            return len([f for f in os.listdir(folder) if f.lower().endswith(".json")])
        except Exception:
            return 0

    def _upsert_project_registry(self, path: str):
        norm = self._normalize_path(path)
        if not norm:
            return None

        entry = self._find_project_entry(norm)
        if entry is None:
            entry = {
                "name": os.path.basename(norm) or norm,
                "path": norm,
                "last_opened": "",
                "chat_folder": self._project_chat_folder_for_path(norm),
            }
            self.projects_registry.setdefault("projects", []).append(entry)
        else:
            entry["name"] = os.path.basename(norm) or norm
            if not entry.get("chat_folder"):
                entry["chat_folder"] = self._project_chat_folder_for_path(norm)

        entry["last_opened"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        chat_dir = self._resolve_chat_folder(entry.get("chat_folder"))
        os.makedirs(chat_dir, exist_ok=True)
        self._save_projects_registry()
        return entry

    def _remove_project_registry_entry(self, path: str):
        norm = self._normalize_path(path)
        projects = self.projects_registry.get("projects", [])
        filtered = [p for p in projects if self._normalize_path(p.get("path", "")) != norm]
        self.projects_registry["projects"] = filtered
        self._save_projects_registry()

    def _list_chat_files(self, chat_dir: str):
        directory = self._resolve_chat_folder(chat_dir)
        if not os.path.isdir(directory):
            return []
        files = [f for f in os.listdir(directory) if f.lower().endswith(".json")]
        files.sort(key=lambda f: os.path.getmtime(os.path.join(directory, f)), reverse=True)
        return [os.path.join(directory, name) for name in files]

    def _refresh_projects_manager(self):
        if not hasattr(self, "projects_table") or self.projects_table is None:
            return

        filter_value = ""
        if hasattr(self, "projects_filter_input") and self.projects_filter_input is not None:
            filter_value = self.projects_filter_input.text().strip().lower()

        rows = []
        for entry in self.projects_registry.get("projects", []):
            name = str(entry.get("name", "")).strip()
            path = str(entry.get("path", "")).strip()
            if not path:
                continue
            haystack = f"{name} {path}".lower()
            if filter_value and filter_value not in haystack:
                continue
            rows.append(entry)

        rows.sort(key=lambda p: str(p.get("last_opened", "")), reverse=True)

        self._projects_table_block = True
        self.projects_table.setRowCount(0)
        for entry in rows:
            row = self.projects_table.rowCount()
            self.projects_table.insertRow(row)

            name_item = QTableWidgetItem(entry.get("name", ""))
            path_item = QTableWidgetItem(entry.get("path", ""))
            last_item = QTableWidgetItem(entry.get("last_opened", ""))
            chats_item = QTableWidgetItem(str(self._count_chats_in_folder(entry.get("chat_folder"))))

            for item in (name_item, path_item, last_item, chats_item):
                item.setFlags(item.flags() ^ Qt.ItemIsEditable)

            path_item.setData(Qt.UserRole, entry.get("path", ""))
            self.projects_table.setItem(row, 0, name_item)
            self.projects_table.setItem(row, 1, path_item)
            self.projects_table.setItem(row, 2, last_item)
            self.projects_table.setItem(row, 3, chats_item)
        self._projects_table_block = False

        self._on_projects_selection_changed()

    def _selected_project_path_from_manager(self) -> str:
        if not hasattr(self, "projects_table") or self.projects_table is None:
            return ""
        row = self.projects_table.currentRow()
        if row < 0:
            return ""
        path_item = self.projects_table.item(row, 1)
        if path_item is None:
            return ""
        value = path_item.data(Qt.UserRole) or path_item.text()
        return self._normalize_path(str(value))

    def _on_projects_selection_changed(self):
        if self._projects_table_block:
            return
        self._refresh_project_chats_manager_list()

    def _refresh_project_chats_manager_list(self):
        if not hasattr(self, "projects_chat_list") or self.projects_chat_list is None:
            return

        self.projects_chat_list.clear()
        project_path = self._selected_project_path_from_manager()
        if not project_path:
            if hasattr(self, "projects_chat_scope_label") and self.projects_chat_scope_label is not None:
                self.projects_chat_scope_label.setText("No project selected")
            return

        entry = self._find_project_entry(project_path)
        if entry is None:
            if hasattr(self, "projects_chat_scope_label") and self.projects_chat_scope_label is not None:
                self.projects_chat_scope_label.setText("Project not found in registry")
            return

        if hasattr(self, "projects_chat_scope_label") and self.projects_chat_scope_label is not None:
            self.projects_chat_scope_label.setText(project_path)

        search_value = ""
        if hasattr(self, "projects_chat_search") and self.projects_chat_search is not None:
            search_value = self.projects_chat_search.text().strip().lower()

        for chat_path in self._list_chat_files(entry.get("chat_folder", "")):
            title = os.path.basename(chat_path)
            try:
                with open(chat_path, "r", encoding="utf-8") as file_obj:
                    payload = json.load(file_obj)
                meta = payload.get("meta", {}) if isinstance(payload, dict) else {}
                title = str(meta.get("title") or title)
            except Exception:
                pass
            if search_value and search_value not in title.lower():
                continue
            item = QListWidgetItem(title)
            item.setData(Qt.UserRole, chat_path)
            item.setData(Qt.UserRole + 1, project_path)
            self.projects_chat_list.addItem(item)

    def open_selected_project_from_manager(self, *_args):
        project_path = self._selected_project_path_from_manager()
        if not project_path:
            QMessageBox.information(self, "Projects Manager", "Select a project first.")
            return
        if not os.path.isdir(project_path):
            QMessageBox.warning(self, "Projects Manager", "Project folder does not exist on disk.")
            return
        self._set_active_project(project_path)
        self._set_activity("explorer")

    def remove_selected_project_from_registry(self):
        project_path = self._selected_project_path_from_manager()
        if not project_path:
            QMessageBox.information(self, "Projects Manager", "Select a project first.")
            return

        answer = QMessageBox.question(
            self,
            "Remove Project",
            "Remove this project from AGNT history only?\nProject files on disk will stay untouched.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        self._remove_project_registry_entry(project_path)
        self._refresh_projects_manager()
        self.safe_log(f"Removed project from history: {project_path}", action="LOG")

    def delete_selected_project_folder(self):
        project_path = self._selected_project_path_from_manager()
        if not project_path:
            QMessageBox.information(self, "Delete Project Folder", "Select a project first.")
            return
        if not os.path.isdir(project_path):
            QMessageBox.warning(self, "Delete Project Folder", "Project folder does not exist.")
            return

        answer = QMessageBox.warning(
            self,
            "Delete Project Folder",
            (
                "This will move the project folder to AGNT trash.\n"
                "It will no longer be available in the original location.\n\n"
                "Continue?"
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        try:
            trash_root = os.path.join(os.getcwd(), ".agnt_trash")
            os.makedirs(trash_root, exist_ok=True)
            folder_name = os.path.basename(project_path) or "project"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = os.path.join(trash_root, f"{folder_name}_{stamp}")
            shutil.move(project_path, destination)
            self._remove_project_registry_entry(project_path)
            self._refresh_projects_manager()
            self.safe_log(f"Moved project folder to trash: {destination}", action="ERROR")
            QMessageBox.information(self, "Delete Project Folder", f"Project moved to:\n{destination}")
        except Exception as exc:
            QMessageBox.critical(self, "Delete Project Folder", f"Failed to move project:\n{exc}")

    def _open_chat_from_path(self, path: str):
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as file_obj:
                data = json.load(file_obj)

            self.orchestrator.import_state(data)
            meta = data.get("meta", {}) if isinstance(data, dict) else {}
            self.current_chat_title = meta.get("title")
            self.current_chat_created_at = meta.get("created_at")
            self.current_chat_path = path

            self.chat_widget._render_chat_from_history()
            self.safe_log(f"Opened chat: {self.current_chat_title or os.path.basename(path)}")
        except Exception as exc:
            QMessageBox.critical(self, "Open Chat", f"Failed to open chat:\n{exc}")

    def _current_chat_lists(self):
        return [lst for lst in (self.chat_list, self.chat_list_secondary) if lst is not None]

    def _selected_chat_item(self):
        for chat_list in self._current_chat_lists():
            item = chat_list.currentItem()
            if item is not None:
                return item
        return None

    def open_selected_chat(self):
        item = self._selected_chat_item()
        if item is None:
            QMessageBox.information(self, "Chats", "Select a chat first.")
            return
        self.open_chat_from_list(item)

    def rename_selected_chat(self):
        item = self._selected_chat_item()
        if item is None:
            QMessageBox.information(self, "Rename Chat", "Select a chat first.")
            return
        path = item.data(Qt.UserRole)
        if not path:
            return

        current = item.text().strip() or os.path.basename(path)
        new_title, ok = QInputDialog.getText(self, "Rename Chat", "New chat title:", text=current)
        if not ok:
            return
        new_title = str(new_title or "").strip()
        if not new_title:
            return

        try:
            with open(path, "r", encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
            if not isinstance(payload, dict):
                payload = {}
            meta = payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}
            meta["title"] = new_title
            meta["updated_at"] = datetime.now().isoformat()
            payload["meta"] = meta
            with open(path, "w", encoding="utf-8") as file_obj:
                json.dump(payload, file_obj, ensure_ascii=False, indent=2)
            if self.current_chat_path == path:
                self.current_chat_title = new_title
            self.update_chat_list()
            self._refresh_project_chats_manager_list()
            self.safe_log(f"Renamed chat: {new_title}", action="LOG")
        except Exception as exc:
            QMessageBox.critical(self, "Rename Chat", f"Failed to rename chat:\n{exc}")

    def delete_selected_chat(self):
        item = self._selected_chat_item()
        if item is None:
            QMessageBox.information(self, "Delete Chat", "Select a chat first.")
            return
        path = item.data(Qt.UserRole)
        if not path:
            return

        confirm = QMessageBox.question(
            self,
            "Delete Chat",
            "Move this chat to AGNT trash?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return

        try:
            trash_dir = os.path.join(os.getcwd(), ".agnt_trash", "chats")
            os.makedirs(trash_dir, exist_ok=True)
            base = os.path.basename(path)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = os.path.join(trash_dir, f"{stamp}_{base}")
            shutil.move(path, destination)

            if self.current_chat_path == path:
                self.current_chat_path = None
                self.current_chat_title = None
                self.current_chat_created_at = None
                self.orchestrator.clear_history(None)
                self.chat_widget.reset_chat_view()
                self.create_new_chat()

            self.update_chat_list()
            self._refresh_project_chats_manager_list()
            self.safe_log(f"Chat moved to trash: {destination}", action="LOG")
        except Exception as exc:
            QMessageBox.critical(self, "Delete Chat", f"Failed to delete chat:\n{exc}")

    def open_selected_project_chat(self, item=None):
        selected = item if isinstance(item, QListWidgetItem) else (
            self.projects_chat_list.currentItem() if hasattr(self, "projects_chat_list") else None
        )
        if selected is None:
            QMessageBox.information(self, "Project Chats", "Select a project chat first.")
            return
        chat_path = selected.data(Qt.UserRole)
        project_path = selected.data(Qt.UserRole + 1)
        if project_path and self._normalize_path(project_path) != self._normalize_path(self.project_dir or ""):
            if os.path.isdir(project_path):
                self._set_active_project(project_path)
        self._open_chat_from_path(chat_path)

    def create_chat_for_selected_project(self):
        project_path = self._selected_project_path_from_manager()
        if not project_path:
            QMessageBox.information(self, "Projects Manager", "Select a project first.")
            return
        if not os.path.isdir(project_path):
            QMessageBox.warning(self, "Projects Manager", "Project folder does not exist.")
            return
        self._set_active_project(project_path)
        self.create_new_chat()
        self._refresh_project_chats_manager_list()

    def rename_selected_project_chat(self):
        if not hasattr(self, "projects_chat_list") or self.projects_chat_list is None:
            return
        item = self.projects_chat_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Rename Chat", "Select a project chat first.")
            return
        path = item.data(Qt.UserRole)
        if self.current_chat_path and self._normalize_path(self.current_chat_path) == self._normalize_path(path):
            self.rename_selected_chat()
            return

        current = item.text().strip() or os.path.basename(path)
        new_title, ok = QInputDialog.getText(self, "Rename Chat", "New chat title:", text=current)
        if not ok:
            return
        new_title = str(new_title or "").strip()
        if not new_title:
            return
        try:
            with open(path, "r", encoding="utf-8") as file_obj:
                payload = json.load(file_obj)
            if not isinstance(payload, dict):
                payload = {}
            meta = payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}
            meta["title"] = new_title
            meta["updated_at"] = datetime.now().isoformat()
            payload["meta"] = meta
            with open(path, "w", encoding="utf-8") as file_obj:
                json.dump(payload, file_obj, ensure_ascii=False, indent=2)
            self.update_chat_list()
            self._refresh_project_chats_manager_list()
        except Exception as exc:
            QMessageBox.critical(self, "Rename Chat", f"Failed to rename chat:\n{exc}")

    def delete_selected_project_chat(self):
        if not hasattr(self, "projects_chat_list") or self.projects_chat_list is None:
            return
        item = self.projects_chat_list.currentItem()
        if item is None:
            QMessageBox.information(self, "Delete Chat", "Select a project chat first.")
            return
        chat_path = item.data(Qt.UserRole)
        confirm = QMessageBox.question(
            self,
            "Delete Chat",
            "Move this project chat to AGNT trash?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if confirm != QMessageBox.Yes:
            return
        try:
            trash_dir = os.path.join(os.getcwd(), ".agnt_trash", "chats")
            os.makedirs(trash_dir, exist_ok=True)
            base = os.path.basename(chat_path)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            destination = os.path.join(trash_dir, f"{stamp}_{base}")
            shutil.move(chat_path, destination)
            if self.current_chat_path and self._normalize_path(self.current_chat_path) == self._normalize_path(chat_path):
                self.current_chat_path = None
                self.current_chat_title = None
                self.current_chat_created_at = None
                self.orchestrator.clear_history(None)
                self.chat_widget.reset_chat_view()
                self.create_new_chat()
            self.update_chat_list()
            self._refresh_project_chats_manager_list()
        except Exception as exc:
            QMessageBox.critical(self, "Delete Chat", f"Failed to delete chat:\n{exc}")

    def _load_project_settings(self, project_path: str):
        candidates = [
            os.path.join(project_path, ".agnt", "project_settings.json"),
            os.path.join(project_path, ".agnt", "settings.json"),
        ]
        for candidate in candidates:
            if not os.path.isfile(candidate):
                continue
            try:
                with open(candidate, "r", encoding="utf-8") as file_obj:
                    settings_payload = json.load(file_obj)
                self.logger.info("Loaded project settings from %s", candidate)
                self.safe_log(f"Loaded project settings: {os.path.basename(candidate)}", action="READ")
                return settings_payload
            except Exception:
                self.logger.exception("Failed to load project settings from %s", candidate)
        return None

    # ---------------------------- chat state ---------------------------- #

    def create_new_chat(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs(self.current_chat_store_dir, exist_ok=True)
        self.current_chat_path = os.path.join(self.current_chat_store_dir, f"chat_{timestamp}.json")
        self.current_chat_created_at = datetime.now().isoformat()
        self.current_chat_title = "New chat"

        self.orchestrator.clear_history(None)
        if self._context_cache:
            self._publish_context_snapshot()

        self.chat_widget.reset_chat_view()
        self.auto_save_current_chat(self.orchestrator.export_state())
        self.update_chat_list()
        self.logger.info("Created new chat %s", os.path.basename(self.current_chat_path))

    def update_chat_list(self):
        target_lists = [lst for lst in (self.chat_list, self.chat_list_secondary) if lst is not None]
        if not target_lists:
            return

        for chat_list in target_lists:
            chat_list.clear()

        if not os.path.isdir(self.current_chat_store_dir):
            os.makedirs(self.current_chat_store_dir, exist_ok=True)

        filter_text = ""
        if hasattr(self, "chat_search_input") and self.chat_search_input is not None:
            filter_text = self.chat_search_input.text().strip().lower()

        files = [f for f in os.listdir(self.current_chat_store_dir) if f.lower().endswith(".json")]
        files.sort(key=lambda f: os.path.getmtime(os.path.join(self.current_chat_store_dir, f)), reverse=True)

        for fname in files:
            path = os.path.join(self.current_chat_store_dir, fname)
            title = fname
            try:
                with open(path, "r", encoding="utf-8") as file_obj:
                    data = json.load(file_obj)
                meta = data.get("meta", {}) if isinstance(data, dict) else {}
                title = meta.get("title") or fname
            except Exception:
                title = fname

            if filter_text and filter_text not in str(title).lower():
                continue

            for chat_list in target_lists:
                item = QListWidgetItem(title)
                item.setData(Qt.UserRole, path)
                chat_list.addItem(item)

        self._refresh_projects_manager()
        self._refresh_project_chats_manager_list()

    def open_chat_from_list(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole)
        if not path:
            return
        self._open_chat_from_path(path)

    def _derive_chat_title(self, payload: dict) -> str:
        if not isinstance(payload, dict):
            return "New chat"

        history = payload.get("conversation_history", {})
        if not isinstance(history, dict):
            return "New chat"

        for bucket in ("agent", "chat", "general", "code"):
            entries = history.get(bucket) or []
            for item in entries:
                if not isinstance(item, dict):
                    continue
                if item.get("role") != "user":
                    continue
                text = str(item.get("content", "")).strip()
                if text:
                    return text.splitlines()[0][:80]

        return "New chat"

    def auto_save_current_chat(self, data: dict):
        if not self.current_chat_path:
            return

        try:
            payload = data if isinstance(data, dict) else {}
            meta = payload.get("meta", {}) if isinstance(payload, dict) else {}

            if not self.current_chat_title or self.current_chat_title == "New chat":
                self.current_chat_title = self._derive_chat_title(payload)

            meta.update(
                {
                    "title": self.current_chat_title,
                    "created_at": self.current_chat_created_at,
                    "updated_at": datetime.now().isoformat(),
                    "project_path": self.project_dir or "",
                }
            )
            payload["meta"] = meta

            with open(self.current_chat_path, "w", encoding="utf-8") as file_obj:
                json.dump(payload, file_obj, ensure_ascii=False, indent=2)

            self.update_chat_list()
        except Exception:
            self.logger.exception("Auto-save failed for chat %s", self.current_chat_path)

    # ---------------------------- model mapping ---------------------------- #

    def on_hidden_model_changed(self, index: int):
        self.on_model_changed(index)

    def on_provider_changed(self, index: int):
        provider = None
        if hasattr(self.chat_widget, "provider_inline"):
            provider = self.chat_widget.provider_inline.itemData(index)
        if not provider:
            return
        try:
            self.orchestrator.set_provider(provider)
            self.safe_log(f"Provider selected: {provider}", action="PLAN")
            self.logger.info("Provider selected: %s", provider)
            self.setup_models()
            self.check_ollama_connection()
        except Exception as exc:
            self.safe_log(f"Provider selection failed: {exc}", action="ERROR")
            self.logger.exception("Provider selection failed")

    def on_model_selector_changed(self, index: int):
        if hasattr(self, "chat_widget") and self.chat_widget is not None:
            if index != self.chat_widget.model_inline.currentIndex():
                self.chat_widget.model_inline.blockSignals(True)
                self.chat_widget.model_inline.setCurrentIndex(index)
                self.chat_widget.model_inline.blockSignals(False)
        self.on_model_changed(index)

    def on_model_changed(self, index: int):
        key = self.chat_widget.model_inline.itemData(index) if hasattr(self, "chat_widget") else None
        if not key:
            return

        self.chat_widget.model_type = "chat"
        self.orchestrator.set_model_mapping(
            {
                "prompt": key,
                "chat": key,
                "code": key,
                "testing": key,
                "agent": key,
            }
        )
        self.safe_log(f"Model selected: {key}", action="PLAN")
        self.logger.info("Model selected: %s", key)

    def run_agent_from_toolbar(self):
        self.chat_widget.mode_inline.setCurrentIndex(1)
        if not self.chat_widget.input_text.toPlainText().strip():
            QMessageBox.information(self, "Run Agent", "Type an agent task in the right panel input box first.")
            return
        self.chat_widget.send_message()

    def create_new_file(self):
        if not self.project_dir:
            QMessageBox.information(self, "New File", "Open a project folder first.")
            return

        relative_path, ok = QInputDialog.getText(self, "New File", "Enter relative file path:")
        if not ok:
            return

        relative_path = str(relative_path or "").strip().replace("\\", "/")
        if not relative_path:
            return

        target = os.path.normpath(os.path.join(self.project_dir, relative_path))
        if not is_safe_project_path(self.project_dir, target, allow_blocked=False):
            QMessageBox.warning(self, "New File", "Target path is outside allowed project scope.")
            return

        try:
            os.makedirs(os.path.dirname(target), exist_ok=True)
            if os.path.exists(target):
                answer = QMessageBox.question(
                    self,
                    "New File",
                    "File already exists. Open it?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if answer == QMessageBox.Yes:
                    self.open_file_path(target)
                return

            with open(target, "w", encoding="utf-8", newline="") as file_obj:
                file_obj.write("")
            self.populate_project_tree()
            self.open_file_path(target)
            self.safe_log(f"Created new file: {relative_path}", action="EDIT")
        except Exception as exc:
            QMessageBox.critical(self, "New File", f"Failed to create file:\n{exc}")

    def open_settings_tab(self):
        for idx in range(self.editor_tabs.count()):
            if self.editor_tabs.tabText(idx) == "Settings":
                self.editor_tabs.setCurrentIndex(idx)
                return

        settings_editor = QPlainTextEdit()
        settings_editor.setReadOnly(True)
        settings_editor.setObjectName("SettingsEditor")
        settings_editor.setPlainText(
            "AGNT Settings\n\n"
            f"- Project Directory: {self.project_dir or '(none)'}\n"
            f"- Model Provider: {getattr(self.orchestrator.client, 'primary_provider_name', 'ollama')}\n"
            f"- Fallback Provider: {getattr(self.orchestrator.client, 'fallback_provider_name', '(none)')}\n"
            f"- Provider URL: {self.orchestrator.client.base_url}\n"
            f"- Chat Registry: {self.projects_registry_path}\n"
            f"- Active Chat Folder: {self.current_chat_store_dir}\n\n"
            "Settings UI controls can be extended here."
        )
        tab_idx = self.editor_tabs.insertTab(min(1, self.editor_tabs.count()), settings_editor, "Settings")
        self.editor_tabs.setCurrentIndex(tab_idx)

    def _clear_console_startup(self):
        if not hasattr(self, "console_table") or self.console_table is None:
            return
        self.console_table.setRowCount(0)
        for attr in ("terminal_output", "problems_output", "output_output", "git_output", "debug_output"):
            widget = getattr(self, attr, None)
            if widget is not None:
                widget.clear()
        self._warning_count = 0
        self._error_count = 0
        if hasattr(self, "status_issues") and self.status_issues is not None:
            self.status_issues.setText("⚠ 0   ⛔ 0")

    def _editor_path_for_widget(self, editor_widget):
        for path, editor in self._open_file_tabs.items():
            if editor is editor_widget:
                return path
        return None

    def save_active_file(self):
        editor = self.editor_tabs.currentWidget()
        if editor is None or editor is self.editor_placeholder:
            self.safe_log("No active file tab to save.", action="LOG")
            return

        path = self._editor_path_for_widget(editor)
        if not path:
            self.safe_log("Active tab is not linked to a file path.", action="ERROR")
            return

        if self.project_dir and not is_safe_project_path(self.project_dir, path, allow_blocked=False):
            QMessageBox.warning(self, "Save File", "Saving outside the selected project is blocked.")
            return

        try:
            with open(path, "w", encoding="utf-8", newline="") as file_obj:
                file_obj.write(editor.toPlainText())
            self.safe_log(f"Saved file: {os.path.basename(path)}", action="DONE")
            self._run_project_scan(force_reindex=False, reason="save")
        except Exception as exc:
            QMessageBox.critical(self, "Save File", f"Failed to save file:\n{exc}")
            self.safe_log(f"Failed to save file {path}: {exc}", action="ERROR")

    def _update_cursor_status(self, line: int, col: int):
        if not hasattr(self, "status_cursor") or self.status_cursor is None:
            return
        self.status_cursor.setText(f"Ln {max(1, int(line))}, Col {max(1, int(col))}")

    def _update_language_status(self, path: str):
        if not hasattr(self, "status_language") or self.status_language is None:
            return
        ext = os.path.splitext(str(path or ""))[1].lower()
        mapping = {
            ".py": "Python",
            ".js": "JavaScript",
            ".ts": "TypeScript",
            ".tsx": "TypeScript",
            ".jsx": "JavaScript",
            ".json": "JSON",
            ".html": "HTML",
            ".css": "CSS",
            ".md": "Markdown",
            ".sql": "SQL",
        }
        self.status_language.setText(mapping.get(ext, "Text"))

    # ---------------------------- project automation ---------------------------- #

    def select_project_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Select Project Folder", self.project_dir or ".")
        if not path:
            return

        self._set_active_project(path)

    def _set_active_project(self, path: str):
        self.project_dir = os.path.normpath(path)
        self.chat_widget.project_dir = self.project_dir
        self._set_activity("explorer")
        self.project_path_label.setText(self.project_dir)
        self.project_name_label.setText(os.path.basename(self.project_dir) or self.project_dir)
        if hasattr(self, "status_project") and self.status_project is not None:
            self.status_project.setText(os.path.basename(self.project_dir) or "main")
        self._reset_editor_tabs()

        project_entry = self._upsert_project_registry(self.project_dir)
        self.current_project_entry = project_entry
        chat_folder = self._resolve_chat_folder(project_entry.get("chat_folder", "")) if project_entry else self.global_chat_store_dir
        self._set_chat_store_dir(chat_folder)
        self._load_project_settings(self.project_dir)

        self.project_indexer = ProjectContextIndexer(self.project_dir)
        self._context_cache = {}

        self.populate_project_tree()
        self._stop_project_watcher()
        self._run_project_scan(force_reindex=True, reason="initial")
        self._start_project_watcher()
        self._open_default_file_tab()

        project_chats = self._list_chat_files(project_entry.get("chat_folder", "")) if project_entry else []
        if project_chats:
            self._open_chat_from_path(project_chats[0])
        else:
            self.create_new_chat()
        self.update_chat_list()
        self._refresh_projects_manager()
        self._refresh_project_chats_manager_list()

        self.safe_log(f"Project selected: {self.project_dir}", action="SCAN")
        self.logger.info("Project selected: %s", self.project_dir)

    def _reset_editor_tabs(self):
        for idx in reversed(range(self.editor_tabs.count())):
            widget = self.editor_tabs.widget(idx)
            if widget is self.editor_placeholder:
                continue
            self.editor_tabs.removeTab(idx)
        self._open_file_tabs = {}
        self.editor_tabs.setCurrentWidget(self.editor_placeholder)
        self._update_language_status("")
        self._update_cursor_status(1, 1)

    def _open_default_file_tab(self):
        if not self.project_dir or self._open_file_tabs:
            return
        candidates = [
            "main.py",
            "app.py",
            "ui_main.py",
            "database.py",
            "README.md",
            "index.html",
            os.path.join("public", "index.html"),
        ]
        for rel in candidates:
            path = os.path.join(self.project_dir, rel)
            if os.path.isfile(path):
                self.open_file_path(path)
                return

    def _start_project_watcher(self):
        if not self.project_indexer:
            return

        self.project_watcher = ProjectFileWatcher(self.project_indexer, interval_ms=1500, parent=self)
        self.project_watcher.changes_detected.connect(self.on_project_files_changed)
        self.project_watcher.start()

    def _stop_project_watcher(self):
        if self.project_watcher:
            try:
                self.project_watcher.stop()
            except Exception:
                self.logger.exception("Failed to stop project watcher cleanly")
            self.project_watcher.deleteLater()
            self.project_watcher = None

    def _run_project_scan(self, *, force_reindex: bool, reason: str):
        if not self.project_indexer or self._scan_in_progress:
            return

        self._scan_in_progress = True
        try:
            diff = self.project_indexer.scan(force_reindex=force_reindex)
            self._handle_project_diff(diff, reason=reason)
        finally:
            self._scan_in_progress = False

    def on_project_files_changed(self, diff: ProjectScanDiff):
        self._handle_project_diff(diff, reason="watch")

    def _handle_project_diff(self, diff: ProjectScanDiff, *, reason: str):
        should_refresh_tree = reason == "initial" or bool(diff.new_files or diff.removed_files)
        if should_refresh_tree:
            self.populate_project_tree()

        changed_paths = list(diff.new_files) + list(diff.changed_files)
        self._sync_context(changed_paths, diff.removed_files, reason)

        if reason == "initial" or diff.has_changes:
            self.safe_log(
                f"Project scan ({reason}): +{len(diff.new_files)} new, ~{len(diff.changed_files)} changed, -{len(diff.removed_files)} removed",
                action="SCAN",
            )
            self.logger.info(
                "Project scan (%s): +%s new, ~%s changed, -%s removed",
                reason,
                len(diff.new_files),
                len(diff.changed_files),
                len(diff.removed_files),
            )

    def _sync_context(self, changed_abs_paths, removed_abs_paths, reason: str):
        if not self.project_indexer:
            return

        loaded, skipped = self.project_indexer.read_files(changed_abs_paths)

        for rel, content in loaded.items():
            self._context_cache[rel] = content

        for abs_path in removed_abs_paths:
            try:
                rel = self.project_indexer.relative_path(abs_path)
                self._context_cache.pop(rel, None)
            except Exception:
                continue

        _included, skipped_budget = self._publish_context_snapshot()

        if reason == "initial" or loaded or removed_abs_paths or skipped:
            self.safe_log(
                f"Context sync ({reason}): {len(loaded)} loaded, {len(removed_abs_paths)} removed, {len(skipped)} unreadable, {skipped_budget} skipped by budget",
                action="READ",
            )

    def _publish_context_snapshot(self):
        blocks = []
        used_bytes = 0
        included = 0
        skipped_budget = 0

        for rel_path in sorted(self._context_cache.keys()):
            content = self._context_cache[rel_path]
            block = f"===file: {rel_path} ===\n{content}\n===endfile===\n"
            block_size = len(block.encode("utf-8", errors="ignore"))
            if used_bytes + block_size > CONTEXT_BUDGET_BYTES:
                skipped_budget += 1
                continue
            blocks.append(block)
            used_bytes += block_size
            included += 1

        payload = (
            f"{CONTEXT_MARKER}\n"
            f"files_indexed={len(self._context_cache)}\n"
            f"files_included={included}\n"
            f"skipped_budget={skipped_budget}\n\n"
            + "\n".join(blocks)
        )

        for role in ("general", "code"):
            hist = self.orchestrator.conversation_history.setdefault(role, [])
            hist[:] = [
                entry
                for entry in hist
                if not (
                    isinstance(entry, dict)
                    and entry.get("role") == "system"
                    and str(entry.get("content", "")).startswith(CONTEXT_MARKER)
                )
            ]
            hist.append({"role": "system", "content": payload})

        return included, skipped_budget

    # ---------------------------- explorer and files ---------------------------- #

    def on_project_filter_changed(self, text: str):
        self.project_tree_proxy.setFilterFixedString(text or "")

    def populate_project_tree(self):
        self.project_tree_model.clear()
        self.project_tree_model.setHorizontalHeaderLabels(["Name"])

        if not self.project_dir:
            return

        icon_provider = QFileIconProvider()
        base = os.path.normpath(self.project_dir)
        root_item = QStandardItem(os.path.basename(base) or base)
        root_item.setData(base, Qt.UserRole)
        root_item.setEditable(False)
        root_item.setIcon(icon_provider.icon(icon_provider.Folder))

        self.project_tree_model.appendRow(root_item)
        path_to_item = {base: root_item}

        ignored = {
            ".git",
            "__pycache__",
            ".venv",
            "node_modules",
            ".agnt_backups",
            ".idea",
            ".vscode",
            ".pytest_cache",
            ".mypy_cache",
            ".ruff_cache",
            "11",
            "experiments",
            "logs",
            "build",
            "dist",
        }

        for current_root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in ignored]
            dirs.sort()
            files.sort()

            parent = path_to_item.get(os.path.normpath(current_root))
            if parent is None:
                continue

            for directory in dirs:
                d_full = os.path.normpath(os.path.join(current_root, directory))
                d_item = QStandardItem(directory)
                d_item.setData(d_full, Qt.UserRole)
                d_item.setEditable(False)
                d_item.setIcon(icon_provider.icon(icon_provider.Folder))
                parent.appendRow(d_item)
                path_to_item[d_full] = d_item

            for filename in files:
                low = filename.lower()
                if low == "project_index.json":
                    continue
                if low.endswith((".bak", ".tmp", ".patch", ".diff", ".log")):
                    continue
                f_full = os.path.normpath(os.path.join(current_root, filename))
                f_item = QStandardItem(filename)
                f_item.setData(f_full, Qt.UserRole)
                f_item.setEditable(False)
                f_item.setIcon(icon_provider.icon(QFileInfo(f_full)))
                parent.appendRow(f_item)

        self.project_tree.expandToDepth(2)

    def close_editor_tab(self, index: int):
        widget = self.editor_tabs.widget(index)
        if widget is self.editor_placeholder:
            return

        remove_path = None
        for path, editor in list(self._open_file_tabs.items()):
            if editor is widget:
                remove_path = path
                break

        if remove_path:
            self._open_file_tabs.pop(remove_path, None)

        self.editor_tabs.removeTab(index)
        current = self.editor_tabs.currentWidget()
        current_path = self._editor_path_for_widget(current)
        self._update_language_status(current_path or "")

    def on_editor_tab_changed(self, _index: int):
        current = self.editor_tabs.currentWidget()
        if current is None:
            return
        if current is self.editor_placeholder:
            self._update_language_status("")
            self._update_cursor_status(1, 1)
            return
        path = self._editor_path_for_widget(current)
        self._update_language_status(path or "")
        if isinstance(current, CodeEditor):
            cursor = current.textCursor()
            self._update_cursor_status(cursor.blockNumber() + 1, cursor.columnNumber() + 1)

    def open_file_from_tree_index(self, proxy_index):
        source_index = self.project_tree_proxy.mapToSource(proxy_index)
        item = self.project_tree_model.itemFromIndex(source_index)
        if item is None:
            return
        path = item.data(Qt.UserRole)
        if path and os.path.isfile(path):
            self.open_file_path(path)

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open File", self.project_dir or ".", "All Files (*)")
        if path:
            self.open_file_path(path)

    def open_file_path(self, path: str):
        if not path:
            return

        if self.project_dir:
            norm = os.path.normpath(path)
            if not is_safe_project_path(self.project_dir, norm, allow_blocked=False):
                QMessageBox.warning(self, "Open File", "Please open files inside the selected project folder only.")
                return

        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as file_obj:
                content = file_obj.read()
        except Exception as exc:
            QMessageBox.critical(self, "Open File", f"Failed to open file:\n{exc}")
            return

        if path in self._open_file_tabs:
            editor = self._open_file_tabs[path]
            if editor.toPlainText() != content:
                editor.setPlainText(content)
            idx = self.editor_tabs.indexOf(editor)
            if idx >= 0:
                self.editor_tabs.setCurrentIndex(idx)
            self._update_language_status(path)
            return

        editor = CodeEditor()
        editor.setReadOnly(False)
        editor.cursor_info_changed.connect(self._update_cursor_status)
        editor.setPlainText(content)

        tab_name = os.path.basename(path)
        icon_provider = QFileIconProvider()
        tab_index = self.editor_tabs.addTab(editor, icon_provider.icon(QFileInfo(path)), tab_name)
        self.editor_tabs.setTabToolTip(tab_index, path)
        self.editor_tabs.setCurrentIndex(tab_index)
        self._open_file_tabs[path] = editor
        self._update_language_status(path)

    # ---------------------------- model file blocks ---------------------------- #

    def apply_model_changes(self, text: str = None):
        if not self.project_dir:
            QMessageBox.warning(self, "Apply Changes", "Select project folder first.")
            return

        source_text = text if isinstance(text, str) and text.strip() else None
        if not source_text:
            for role in ("code", "chat", "testing", "general", "agent"):
                hist = self.orchestrator.conversation_history.get(role, [])
                for entry in reversed(hist):
                    if isinstance(entry, dict) and entry.get("role") == "assistant":
                        source_text = entry.get("content", "")
                        break
                if source_text:
                    break

        if not source_text:
            QMessageBox.information(self, "Apply Changes", "No assistant output found.")
            return

        if "===file:" not in source_text or "===endfile===" not in source_text:
            QMessageBox.information(self, "Apply Changes", "No file blocks were found in model output.")
            return

        written, blocked, failed = apply_file_blocks_to_project(self.project_dir, source_text)

        self.safe_log(f"Applied model file blocks to {len(written)} file(s).", action="EDIT")
        if blocked:
            self.safe_log(f"Blocked unsafe file paths: {len(blocked)}", action="ERROR")
        if failed:
            self.safe_log(f"Failed writes: {len(failed)}", action="ERROR")
        self.logger.info(
            "Model file blocks applied | written=%s blocked=%s failed=%s",
            len(written),
            len(blocked),
            len(failed),
        )
        self._run_project_scan(force_reindex=False, reason="apply")
        details = []
        if blocked:
            details.append(f"Blocked unsafe paths: {len(blocked)}")
        if failed:
            details.append(f"Write failures: {len(failed)}")
        suffix = ("\n" + "\n".join(details)) if details else ""
        QMessageBox.information(self, "Apply Changes", f"Applied changes to {len(written)} file(s).{suffix}")

    def on_model_file_blocks(self, text: str):
        if self.project_dir:
            self.apply_model_changes(text)

    # ---------------------------- logging ---------------------------- #

    def _append_console_row(self, action: str, message: str, *, timestamp: str = None, status: str = "", file_name: str = ""):
        stamp = timestamp or datetime.now().strftime("%H:%M:%S")
        type_label = (action or "LOG").upper()
        msg = message or ""
        if file_name:
            msg = f"{msg} ({file_name})"
        if status:
            msg = f"{msg} [{status}]"

        row = self.console_table.rowCount()
        self.console_table.insertRow(row)

        self.console_table.setItem(row, 0, QTableWidgetItem(stamp))
        self.console_table.setItem(row, 2, QTableWidgetItem(msg))

        badge = QLabel(type_label)
        badge.setObjectName("ConsoleBadge")
        badge.setProperty("badgeColor", ACTION_COLORS.get(type_label, "#8b949e"))
        badge.setAlignment(Qt.AlignCenter)
        badge.setMinimumWidth(70)
        self.console_table.setCellWidget(row, 1, badge)

        self.console_table.scrollToBottom()
        self._update_issue_counters(type_label)

    def _update_issue_counters(self, action: str):
        key = str(action or "").upper()
        if key in {"ERROR", "PATCH_FAILED", "VERIFY_FAILED"}:
            self._error_count += 1
        elif key in {"DONE_WITH_WARNINGS", "WARNING"}:
            self._warning_count += 1
        if not hasattr(self, "status_issues") or self.status_issues is None:
            return
        self.status_issues.setText(f"⚠ {self._warning_count}   ⛔ {self._error_count}")

    def on_agent_activity_event(self, event: dict):
        if not isinstance(event, dict):
            return
        self._append_console_row(
            event.get("action", "LOG"),
            event.get("message", ""),
            timestamp=event.get("time"),
            status=event.get("status", ""),
            file_name=event.get("file", ""),
        )

    def on_agent_activity(self, message: str):
        self.safe_log(message, action="PLAN")

    def safe_log(self, msg: str, action: str = "LOG"):
        if not msg:
            return

        stamp = datetime.now().strftime("%H:%M:%S")
        self.logger.info(str(msg))

        try:
            self._append_console_row(action, str(msg), timestamp=stamp)
        except Exception:
            pass

        try:
            if hasattr(self, "status_bar") and self.status_bar is not None:
                self.status_bar.showMessage(str(msg), 5000)
        except Exception:
            pass

    def check_ollama_connection(self):
        provider_name = getattr(self.orchestrator.client, "primary_provider_name", "ollama")
        provider_label = provider_name.capitalize()
        base_url = getattr(self.orchestrator.client, "base_url", "")
        try:
            if self.orchestrator.client.is_running():
                self.safe_log(f"Connected to {provider_label}", action="DONE")
                if hasattr(self, "ollama_indicator") and self.ollama_indicator is not None:
                    self.ollama_indicator.setText(f"● {provider_label}: Connected")
                    self.ollama_indicator.setProperty("connected", True)
                if hasattr(self, "status_ai") and self.status_ai is not None:
                    self.status_ai.setText("● AI Ready")
                self.logger.info("Connected to provider=%s at %s", provider_name, base_url)
            else:
                self.safe_log(f"{provider_label} is not reachable on {base_url}", action="ERROR")
                if hasattr(self, "ollama_indicator") and self.ollama_indicator is not None:
                    self.ollama_indicator.setText(f"● {provider_label}: Disconnected")
                    self.ollama_indicator.setProperty("connected", False)
                if hasattr(self, "status_ai") and self.status_ai is not None:
                    self.status_ai.setText("● AI Offline")
                self.logger.warning("Provider is not reachable provider=%s url=%s", provider_name, base_url)
        except Exception:
            self.safe_log(f"{provider_label} check failed", action="ERROR")
            if hasattr(self, "ollama_indicator") and self.ollama_indicator is not None:
                self.ollama_indicator.setText(f"● {provider_label}: Error")
                self.ollama_indicator.setProperty("connected", False)
            if hasattr(self, "status_ai") and self.status_ai is not None:
                self.status_ai.setText("● AI Error")
            self.logger.exception("Provider connection check failed provider=%s", provider_name)

        if hasattr(self, "ollama_indicator") and self.ollama_indicator is not None:
            self.ollama_indicator.style().unpolish(self.ollama_indicator)
            self.ollama_indicator.style().polish(self.ollama_indicator)

    def closeEvent(self, event):
        import asyncio

        self._stop_project_watcher()

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self.orchestrator.client.close_session())
        except Exception:
            self.logger.exception("Failed to close Ollama session")
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    app.setStyleSheet(
        """
        QWidget {
            background-color: #0D1117;
            color: #C9D1D9;
            font-family: Segoe UI, Arial;
            font-size: 13px;
        }
        QMainWindow { background-color: #0D1117; border: none; }

        QFrame#TopToolbar {
            background: #111827;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QToolButton#QuickActionsButton {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 8px;
            padding: 7px 12px;
            font-weight: 700;
            min-width: 120px;
        }
        QToolButton#QuickActionsButton:hover { background: #1B2634; }
        QLabel#AppTitle {
            font-size: 20px;
            font-weight: 700;
            color: #E6EDF3;
            padding-right: 8px;
        }

        QFrame#LeftShell,
        QWidget#Sidebar,
        QWidget#WorkspacePanel,
        QWidget#ChatPanel,
        QStackedWidget#LeftStack {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QFrame#ActivityBar {
            background-color: #0F1724;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QPushButton#ActivityButton {
            text-align: center;
            padding: 6px 4px;
            background: transparent;
            border: 1px solid transparent;
            border-radius: 8px;
            color: #8B949E;
            font-size: 12px;
            font-weight: 600;
        }
        QPushButton#ActivityButton:hover {
            background: #1B2634;
            color: #C9D1D9;
            border-color: #30363D;
        }
        QPushButton#ActivityButton:checked {
            background: #1E1B4B;
            color: #E9D5FF;
            border-color: #7C3AED;
        }

        QLabel#PanelTitle { font-weight: 700; color: #C9D1D9; }
        QLabel#ProjectName { color: #E6EDF3; font-weight: 700; }
        QLabel#MutedText, QLabel#TimelineFile, QLabel#TimelineTime { color: #8B949E; }

        QTreeView, QListWidget, QTextEdit, QPlainTextEdit, QTableWidget, QScrollArea {
            background-color: #0B1220;
            color: #C9D1D9;
            border: 1px solid #30363D;
            border-radius: 8px;
            selection-background-color: #7C3AED;
            selection-color: #ffffff;
        }
        QTreeView::item, QListWidget::item { padding: 5px 6px; border-radius: 4px; }
        QTreeView::item:hover, QListWidget::item:hover { background: #1f2733; }
        QTreeView::item:selected, QListWidget::item:selected { background: #2E1065; }

        QLineEdit, QComboBox, QToolButton {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 8px;
            padding: 6px 8px;
            color: #C9D1D9;
        }
        QComboBox QAbstractItemView {
            background: #0B1220;
            border: 1px solid #30363D;
            selection-background-color: #7C3AED;
            color: #C9D1D9;
        }

        QPushButton {
            background: #1E293B;
            color: #C9D1D9;
            border: 1px solid #30363D;
            border-radius: 8px;
            padding: 6px 12px;
            font-weight: 600;
        }
        QPushButton:hover { background: #243346; }
        QPushButton#RunAgentButton {
            background: #7C3AED;
            border: 1px solid #7C3AED;
            color: #ffffff;
        }
        QPushButton#RunAgentButton:hover { background: #8B5CF6; }
        QPushButton#SendButton {
            background: #7C3AED;
            border: 1px solid #7C3AED;
            color: #ffffff;
            min-width: 88px;
        }
        QPushButton#SendButton:hover { background: #8B5CF6; }
        QPushButton#StopButton { background: #30363D; border-color: #30363D; }
        QPushButton#IconButton {
            min-width: 28px;
            max-width: 28px;
            padding: 4px;
        }
        QPushButton#TimelineActionButton {
            background: #1f2733;
            border-color: #30363D;
            padding: 3px 10px;
            font-size: 11px;
        }

        QSplitter#MainSplitter::handle, QSplitter#CenterSplitter::handle { background: #30363D; }

        QFrame#ChatInputFrame {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QTextEdit#ChatInput {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 8px;
            selection-background-color: #7C3AED;
            color: #C9D1D9;
        }

        QTabWidget::pane {
            border: 1px solid #30363D;
            border-radius: 8px;
            background: #161B22;
            top: -1px;
        }
        QTabBar::tab {
            background: #101722;
            border: 1px solid #30363D;
            border-top-left-radius: 8px;
            border-top-right-radius: 8px;
            padding: 7px 12px;
            margin-right: 2px;
            color: #C9D1D9;
        }
        QTabBar::tab:selected {
            background: #0D1117;
            border-bottom: 2px solid #7C3AED;
            color: #E6EDF3;
        }

        QStatusBar#BottomStatus, QMenu {
            background: #161B22;
            color: #C9D1D9;
            border: 1px solid #30363D;
        }
        QStatusBar::item { border: none; }
        QMenu::item:selected { background: #7C3AED; color: #ffffff; }

        QLabel#OllamaIndicator {
            border-radius: 12px;
            padding: 4px 10px;
            border: 1px solid #30363D;
            background: #0F1724;
            color: #C9D1D9;
            font-weight: 600;
        }
        QLabel#OllamaIndicator[connected="true"] {
            background: #052E16;
            border: 1px solid #22C55E;
            color: #22C55E;
        }

        QFrame#TimelineRow {
            background: #101722;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QLabel#TimelineBadge, QLabel#ConsoleBadge {
            border-radius: 10px;
            padding: 2px 8px;
            font-weight: 700;
            color: #ffffff;
            background: #6e7681;
            border: 1px solid #30363D;
        }
        QLabel#TimelineBadge[badgeColor="#1f6feb"], QLabel#ConsoleBadge[badgeColor="#1f6feb"] { background: #1f6feb; }
        QLabel#TimelineBadge[badgeColor="#3fb950"], QLabel#ConsoleBadge[badgeColor="#3fb950"] { background: #3fb950; }
        QLabel#TimelineBadge[badgeColor="#7c3aed"], QLabel#ConsoleBadge[badgeColor="#7c3aed"] { background: #7c3aed; }
        QLabel#TimelineBadge[badgeColor="#d29922"], QLabel#ConsoleBadge[badgeColor="#d29922"] { background: #d29922; }
        QLabel#TimelineBadge[badgeColor="#22d3ee"], QLabel#ConsoleBadge[badgeColor="#22d3ee"] { background: #0891b2; }
        QLabel#TimelineBadge[badgeColor="#f85149"], QLabel#ConsoleBadge[badgeColor="#f85149"] { background: #f85149; }
        QLabel#TimelineBadge[badgeColor="#6e7681"], QLabel#ConsoleBadge[badgeColor="#6e7681"] { background: #6e7681; }

        QLabel#TimelineMessage { color: #C9D1D9; }
        QLabel#TimelineStatus { color: #8B949E; font-weight: 700; }
        QLabel#TimelineIcon { color: #8B949E; font-size: 12px; }
        QPlainTextEdit#TimelineDetails {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 6px;
            color: #C9D1D9;
            font-family: Consolas, monospace;
            font-size: 12px;
        }
        QProgressBar#TimelineProgress {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 3px;
        }
        QProgressBar#TimelineProgress::chunk { background: #7C3AED; border-radius: 3px; }

        QFrame#AgentStateDot {
            background: #6e7681;
            border-radius: 5px;
        }
        QLabel#AgentStateText { color: #C9D1D9; font-weight: 600; }
        QFrame#AgentStateDot[dotColor="#3fb950"] { background: #3fb950; }
        QFrame#AgentStateDot[dotColor="#d29922"] { background: #d29922; }
        QFrame#AgentStateDot[dotColor="#f85149"] { background: #f85149; }
        QFrame#ChatBubble {
            background: #111827;
            border: 1px solid #30363D;
            border-radius: 8px;
        }
        QFrame#ChatBubble[bubbleRole="user"] {
            background: #3B1B7A;
            border: 1px solid #7C3AED;
        }
        QFrame#ChatBubble[bubbleRole="assistant"] {
            background: #111827;
            border: 1px solid #30363D;
        }
        QFrame#ChatBubble[bubbleRole="summary"] {
            background: #1A2332;
            border: 1px solid #D29922;
        }
        QLabel#ChatBubbleMeta { color: #C9D1D9; font-weight: 700; }
        QLabel#ChatBubbleTime { color: #8B949E; font-size: 11px; }
        QLabel#ChatBubbleBody { color: #E6EDF3; }
        QPlainTextEdit#SummaryText {
            background: #0B1220;
            border: 1px solid #30363D;
            border-radius: 8px;
            color: #C9D1D9;
            font-family: Consolas, monospace;
        }

        QTableWidget::item { border: none; padding: 4px; }
        QHeaderView::section {
            background: #161B22;
            color: #8B949E;
            border: 1px solid #30363D;
            padding: 4px;
        }
        QFrame#LineNumberArea {
            background: #0F1724;
            border-right: 1px solid #30363D;
        }
        """
    )

    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
