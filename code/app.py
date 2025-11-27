# code/app.py
#
# Sanskrit RAG Desktop Application (PyQt5 UI)
# --------------------------------------------
# This file contains the graphical interface for the Sanskrit RAG system.
# The backend logic is implemented in backend.py.
#
# The UI provides:
# - File upload (PDF / DOCX / TXT)
# - Drag and drop file list
# - Document processing
# - Sanskrit question input
# - Small Sanskrit on-screen keyboard
# - Suggested question buttons
# - Retrieval + simple generation view
# - Context preview window
# - Copy / Save answer options
#
# Written in a clean, human-readable coding style.

import sys
import os
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QFileDialog, QProgressBar, QListWidget, QListWidgetItem,
    QTextEdit, QLineEdit, QGroupBox, QGridLayout, QSpinBox, QCheckBox,
    QComboBox, QMessageBox, QToolBar, QAction, QSplitter
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QKeySequence, QClipboard

# Import RAG pipeline from backend file
from backend import RAGPipeline


# ------------------------------------------------------------------------------
# Custom File List Widget (supports drag & drop)
# ------------------------------------------------------------------------------
class FileListWidget(QListWidget):
    """
    Custom QListWidget that supports drag-and-drop file loading.
    Only accepts .txt, .docx, .pdf files.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setToolTip("Drop Sanskrit files here (TXT / DOCX / PDF).")

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        """
        Reads file paths from drag-drop and adds them to the list.
        """
        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path:
                ext = Path(file_path).suffix.lower()
                if ext in (".txt", ".docx", ".pdf"):
                    self.add_file(file_path)
        event.acceptProposedAction()

    def add_file(self, path):
        """Adds file to the list, avoiding duplicates."""
        existing = [self.item(i).text() for i in range(self.count())]
        if path not in existing:
            self.addItem(path)


# ------------------------------------------------------------------------------
# Popup window to display full retrieved context
# ------------------------------------------------------------------------------
class ContextViewer(QMessageBox):
    def __init__(self, title, text):
        super().__init__()
        self.setWindowTitle(title)
        self.setText(text)
        self.setIcon(QMessageBox.Information)
        self.setTextInteractionFlags(Qt.TextSelectableByMouse |
                                     Qt.TextSelectableByKeyboard)
        self.setStandardButtons(QMessageBox.Ok)


# ------------------------------------------------------------------------------
# Main Application Window
# ------------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """
    The main window that contains UI sections:
    - File upload panel
    - Settings panel
    - Question area
    - Sanskrit keyboard
    - Results (contexts + generated answer)
    - Logs + progress bar
    """

    def __init__(self):
        super().__init__()

        self.setWindowTitle("Sanskrit RAG Assistant — Desktop UI")
        self.resize(1100, 700)

        # Backend pipeline instance
        self.pipeline = RAGPipeline()

        # Create main layout and content
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout()
        central_widget.setLayout(main_layout)

        # ----------------------------------------------------------
        # Toolbar (Upload / Process / Quit)
        # ----------------------------------------------------------
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)

        action_upload = QAction("Upload", self)
        action_upload.setShortcut(QKeySequence("Ctrl+O"))
        action_upload.triggered.connect(self.open_file_dialog)
        toolbar.addAction(action_upload)

        action_process = QAction("Process", self)
        action_process.setShortcut(QKeySequence("Ctrl+P"))
        action_process.triggered.connect(self.process_documents)
        toolbar.addAction(action_process)

        action_quit = QAction("Quit", self)
        action_quit.setShortcut(QKeySequence("Ctrl+Q"))
        action_quit.triggered.connect(self.close)
        toolbar.addAction(action_quit)

        # ----------------------------------------------------------
        # Top Section: Files panel + Settings panel
        # ----------------------------------------------------------
        top_section = QHBoxLayout()

        # 1. File upload group
        file_group = QGroupBox("Uploaded Sanskrit Files")
        file_layout = QVBoxLayout()

        self.file_list = FileListWidget()
        file_layout.addWidget(self.file_list)

        file_buttons = QHBoxLayout()
        btn_remove = QPushButton("Remove Selected")
        btn_remove.clicked.connect(self.remove_selected_file)
        file_buttons.addWidget(btn_remove)

        btn_clear = QPushButton("Clear All")
        btn_clear.clicked.connect(self.clear_file_list)
        file_buttons.addWidget(btn_clear)

        file_layout.addLayout(file_buttons)
        file_group.setLayout(file_layout)
        top_section.addWidget(file_group, 2)

        # 2. Settings group
        settings_group = QGroupBox("Settings")
        settings_layout = QVBoxLayout()

        settings_layout.addWidget(QLabel("Retriever Method:"))
        self.combo_retriever = QComboBox()
        self.combo_retriever.addItems([
            "TF-IDF (Fast, Default)",
            "Embeddings + FAISS (Requires Extra Libraries)"
        ])
        settings_layout.addWidget(self.combo_retriever)

        settings_layout.addWidget(QLabel("Top K Results:"))
        self.spin_topk = QSpinBox()
        self.spin_topk.setRange(1, 10)
        self.spin_topk.setValue(3)
        settings_layout.addWidget(self.spin_topk)

        settings_layout.addWidget(QLabel("Show raw contexts in the answer:"))
        self.cb_show_contexts = QCheckBox("Include full contexts")
        self.cb_show_contexts.setChecked(True)
        settings_layout.addWidget(self.cb_show_contexts)

        settings_group.setLayout(settings_layout)
        settings_group.setMaximumWidth(350)

        top_section.addWidget(settings_group, 1)
        main_layout.addLayout(top_section)

        # ----------------------------------------------------------
        # Question Section (Question box + Suggestions + Keyboard)
        # ----------------------------------------------------------
        question_group = QGroupBox("Ask a Sanskrit Question")
        question_layout = QVBoxLayout()
        question_group.setLayout(question_layout)

        # Question input box + Ask button
        question_bar = QHBoxLayout()
        self.question_input = QLineEdit()
        self.question_input.setPlaceholderText("प्रश्नं लिखतु…")
        question_bar.addWidget(self.question_input)

        self.btn_ask = QPushButton("Ask")
        self.btn_ask.clicked.connect(self.handle_question)
        question_bar.addWidget(self.btn_ask)

        question_layout.addLayout(question_bar)

        # Suggested questions row
        suggestions_row = QHBoxLayout()
        suggestions = [
            "कथायाः सारः कः?",
            "मुख्यपात्रः कः?",
            "कथायाः उपदेशः कः?",
            "घटनायाः परिणामः कः?",
            "कालीदासस्य चातुर्यम् कथम्?"
        ]
        for s in suggestions:
            btn = QPushButton(s)
            btn.setMaximumWidth(220)
            btn.clicked.connect(lambda checked, t=s: self.question_input.setText(t))
            suggestions_row.addWidget(btn)

        question_layout.addLayout(suggestions_row)

        # Small Sanskrit keyboard
        keyboard = QGridLayout()
        devanagari_keys = [
            "अ", "आ", "इ", "ई", "उ", "ऊ",
            "क", "ख", "ग", "घ",
            "च", "छ", "ज", "झ",
            "ट", "ठ", "त", "थ", "द", "ध", "न"
        ]

        row, col = 0, 0
        for key in devanagari_keys:
            btn = QPushButton(key)
            btn.setFixedSize(36, 36)
            btn.clicked.connect(lambda checked, ch=key: self.add_char(ch))
            keyboard.addWidget(btn, row, col)

            col += 1
            if col == 7:
                col = 0
                row += 1

        question_layout.addLayout(keyboard)
        main_layout.addWidget(question_group)

        # ----------------------------------------------------------
        # Retrieval Result Splitter (contexts + answer)
        # ----------------------------------------------------------
        splitter = QSplitter(Qt.Horizontal)

        # Left: Retrieved contexts
        context_box = QGroupBox("Retrieved Contexts")
        context_layout = QVBoxLayout()
        self.context_list = QListWidget()
        context_layout.addWidget(self.context_list)

        btn_view_full = QPushButton("View Full Context")
        btn_view_full.clicked.connect(self.view_full_context)
        context_layout.addWidget(btn_view_full)

        context_box.setLayout(context_layout)
        splitter.addWidget(context_box)

        # Right: Generated answer
        answer_box = QGroupBox("Generated Answer")
        answer_layout = QVBoxLayout()
        self.answer_view = QTextEdit()
        self.answer_view.setReadOnly(True)
        answer_layout.addWidget(self.answer_view)

        btn_row = QHBoxLayout()
        btn_copy = QPushButton("Copy")
        btn_copy.clicked.connect(self.copy_answer)
        btn_row.addWidget(btn_copy)

        btn_save = QPushButton("Save")
        btn_save.clicked.connect(self.save_answer)
        btn_row.addWidget(btn_save)

        answer_layout.addLayout(btn_row)
        answer_box.setLayout(answer_layout)

        splitter.addWidget(answer_box)
        splitter.setSizes([400, 600])

        main_layout.addWidget(splitter)

        # ----------------------------------------------------------
        # Progress + Logs
        # ----------------------------------------------------------
        self.progress = QProgressBar()
        self.progress.setValue(0)
        main_layout.addWidget(self.progress)

        self.log_area = QTextEdit()
        self.log_area.setReadOnly(True)
        self.log_area.setMaximumHeight(150)
        main_layout.addWidget(QLabel("Logs"))
        main_layout.addWidget(self.log_area)

    # ------------------------------------------------------------------
    # Logging helper
    # ------------------------------------------------------------------
    def log(self, text):
        self.log_area.append(text)

    # ------------------------------------------------------------------
    # File operations
    # ------------------------------------------------------------------
    def open_file_dialog(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Sanskrit Files",
            "",
            "Documents (*.txt *.docx *.pdf)"
        )
        for file in files:
            self.file_list.add_file(file)

        if files:
            self.log(f"Loaded {len(files)} file(s).")

    def remove_selected_file(self):
        for item in self.file_list.selectedItems():
            self.file_list.takeItem(self.file_list.row(item))
        self.log("Removed selected file(s).")

    def clear_file_list(self):
        self.file_list.clear()
        self.log("File list cleared.")

    # ------------------------------------------------------------------
    # Document Processing
    # ------------------------------------------------------------------
    def process_documents(self):
        files = [self.file_list.item(i).text() for i in range(self.file_list.count())]

        if not files:
            QMessageBox.warning(self, "No files", "Please upload at least one file.")
            return

        self.progress.setValue(0)
        self.log("Processing documents...")

        try:
            total_chunks = self.pipeline.ingest_documents(files)
            self.progress.setValue(100)
            self.log(f"Processed successfully: {total_chunks} chunks.")
            QMessageBox.information(self, "Done", f"Indexed {total_chunks} chunks.")

        except Exception as e:
            self.log(f"Error: {e}")
            QMessageBox.critical(self, "Error", str(e))

    # ------------------------------------------------------------------
    # Question asking
    # ------------------------------------------------------------------
    def add_char(self, char):
        self.question_input.setText(self.question_input.text() + char)

    def handle_question(self):
        question = self.question_input.text().strip()

        if not question:
            QMessageBox.warning(self, "Empty Question", "Please enter a question.")
            return

        self.progress.setValue(20)
        self.log(f"Asking: {question}")

        try:
            contexts, answer = self.pipeline.answer_question(question)

            # Show contexts in list
            self.context_list.clear()
            for ctx, score in contexts:
                preview = ctx[:200].replace("\n", " ")
                item = QListWidgetItem(f"{preview}...  (score={score:.3f})")
                item.setData(Qt.UserRole, ctx)
                self.context_list.addItem(item)

            # Show answer
            if self.cb_show_contexts.isChecked():
                combined = f"प्रश्नः: {question}\n\n"
                combined += "सन्दर्भाः:\n"
                for ctx, score in contexts:
                    combined += f"\n---\n{ctx}\n"

                combined += "\nउत्तरः:\n" + answer
                self.answer_view.setPlainText(combined)
            else:
                self.answer_view.setPlainText(answer)

            self.progress.setValue(100)
            self.log("Answer generated.")

        except Exception as e:
            self.progress.setValue(0)
            self.log(f"Error: {e}")
            QMessageBox.critical(self, "Error", str(e))

    # ------------------------------------------------------------------
    # Context viewing / copy / save
    # ------------------------------------------------------------------
    def view_full_context(self):
        item = self.context_list.currentItem()
        if not item:
            QMessageBox.warning(self, "No selection", "Please select a context.")
            return

        full_text = item.data(Qt.UserRole)
        popup = ContextViewer("Full Context", full_text)
        popup.exec_()

    def copy_answer(self):
        text = self.answer_view.toPlainText()

        if not text:
            QMessageBox.warning(self, "Empty", "No answer to copy.")
            return

        QApplication.clipboard().setText(text)
        self.log("Answer copied.")

    def save_answer(self):
        text = self.answer_view.toPlainText()

        if not text:
            QMessageBox.warning(self, "Empty", "No answer to save.")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Answer", "answer.txt", "Text Files (*.txt)"
        )

        if file_path:
            try:
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(text)
                self.log(f"Saved to {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

# ------------------------------------------------------------------------------
# App Entry Point
# ------------------------------------------------------------------------------
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
