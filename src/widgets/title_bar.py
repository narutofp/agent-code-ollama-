from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QLabel, QMenuBar, QPushButton
)
from PyQt5.QtCore import Qt

class TitleBar(QWidget):
    """Custom title bar with menu and window controls."""

    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self._drag_active = False
        self._drag_pos = None
        self._init_ui()

    def _init_ui(self):
        self.setFixedHeight(30)
        self.setStyleSheet("""
            QWidget {
                background-color: #3C3C3C;
                color: #CCCCCC;
            }
        """)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.app_title = QLabel("Multi-Model Chat")
        self.app_title.setStyleSheet("""
            QLabel {
                color: #CCCCCC;
                font-weight: 500;
                padding: 5px 12px;
                background-color: transparent;
            }
        """)
        layout.addWidget(self.app_title)

        self.menu_bar = QMenuBar()
        self.menu_bar.setNativeMenuBar(False)
        self.menu_bar.setStyleSheet("""
            QMenuBar {
                background-color: transparent;
                color: #CCCCCC;
                border: none;
            }
            QMenuBar::item {
                padding: 4px 8px;
            }
            QMenuBar::item:selected {
                background-color: #2A2D2E;
            }
        """)
        layout.addWidget(self.menu_bar)

        layout.addStretch()
        self.center_title = QLabel("")
        self.center_title.setAlignment(Qt.AlignCenter)
        self.center_title.setStyleSheet("""
            QLabel {
                color: #969696;
                font-weight: 400;
                background-color: transparent;
            }
        """)
        layout.addWidget(self.center_title)
        layout.addStretch()

        self.settings_btn = QPushButton("⚙ الاعدادات")
        self.settings_btn.setFixedHeight(30)
        self.settings_btn.setVisible(False)
        self.settings_btn.setStyleSheet("""
            QPushButton {
                background-color: transparent;
                color: #CCCCCC;
                border: none;
                padding: 0px 12px;
            }
            QPushButton:hover {
                background-color: #2A2D2E;
            }
        """)

        self.min_btn = QPushButton("—")
        self.max_btn = QPushButton("▢")
        self.close_btn = QPushButton("✕")
        for btn in (self.min_btn, self.max_btn, self.close_btn):
            btn.setFixedSize(46, 30)
            btn.setStyleSheet("""
                QPushButton {
                    padding: 0px;
                    background-color: transparent;
                    border: none;
                    color: #CCCCCC;
                    font-size: 12px;
                }
                QPushButton:hover {
                    background-color: #2A2D2E;
                }
            """)
        self.close_btn.setStyleSheet("""
            QPushButton {
                padding: 0px;
                background-color: transparent;
                border: none;
                color: #CCCCCC;
                font-size: 12px;
            }
            QPushButton:hover {
                background-color: #E81123;
                color: #FFFFFF;
            }
        """)
        layout.addWidget(self.min_btn)
        layout.addWidget(self.max_btn)
        layout.addWidget(self.close_btn)

        self.min_btn.clicked.connect(self.main_window.showMinimized)
        self.max_btn.clicked.connect(self._toggle_maximize)
        self.close_btn.clicked.connect(self.main_window.close)

    def _toggle_maximize(self):
        if self.main_window.isMaximized():
            self.main_window.showNormal()
        else:
            self.main_window.showMaximized()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            child = self.childAt(event.pos())
            if self._is_interactive_child(child):
                return
            self._drag_active = True
            self._drag_pos = event.globalPos() - self.main_window.frameGeometry().topLeft()
            event.accept()

    def mouseMoveEvent(self, event):
        if self._drag_active and event.buttons() & Qt.LeftButton:
            self.main_window.move(event.globalPos() - self._drag_pos)
            event.accept()

    def mouseReleaseEvent(self, event):
        self._drag_active = False
        self._drag_pos = None
        event.accept()

    def _is_interactive_child(self, child):
        if child is None:
            return False
        if child in (self.menu_bar, self.settings_btn, self.min_btn, self.max_btn, self.close_btn):
            return True
        if child.parent() in (self.menu_bar, self.settings_btn, self.min_btn, self.max_btn, self.close_btn):
            return True
        return False
