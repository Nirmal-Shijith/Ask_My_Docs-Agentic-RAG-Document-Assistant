import sys
import os
import json

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QTextEdit,
    QVBoxLayout, QHBoxLayout, QFileDialog, QListWidget,
    QMessageBox, QLineEdit, QProgressBar, QDialog,
    QGraphicsBlurEffect, QFrame, QStackedWidget
)

from PyQt5.QtGui import QPixmap, QIcon
from PyQt5.QtCore import Qt

from app.ingest.loaders import ingest_file
from app.chunking.document_chunker import chunk_document
from app.vectorstore.indexer import index_chunks
from app.retrieval.bm25_index import create_or_rebuild_index
from app.agent.agent_pipeline import agentic_answer

DATA_DIR = "data"
SAVED_FILES_PATH = os.path.join(DATA_DIR, "ingested_files.json")
BACKGROUND_IMAGE_PATH = os.path.join("app", "ui", "assets", "gradient.jpg")
ICON_PATH = os.path.join("app", "ui", "assets", "logo.ico")
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".html", ".htm", ".txt")
FILE_DIALOG_FILTER = "Documents (*.pdf *.docx *.html *.htm *.txt)"



class CitationDialog(QDialog):
    def __init__(self, citation_number, citation_text):
        super().__init__()
        self.setWindowTitle(f"Citation Source [{citation_number}]")
        self.setGeometry(300, 150, 700, 500)
        
        self.setStyleSheet("""
            QDialog { background-color: #0f111a; }
            QLabel { color: #ffffff; font-weight: 600; font-family: 'Segoe UI'; font-size: 16px; }
            QTextEdit {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 12px;
                padding: 15px;
                color: #f8fafc;
                font-family: 'Segoe UI';
                font-size: 14px;
            }
            QPushButton {
                background: rgba(255, 255, 255, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 10px;
                padding: 8px 20px;
                color: white;
            }
            QPushButton:hover { background: rgba(255, 255, 255, 0.2); }
        """)

        layout = QVBoxLayout()
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        layout.addWidget(QLabel(f"Source Text for Citation [{citation_number}]"))

        text_box = QTextEdit()
        text_box.setReadOnly(True)
        text_box.setText(citation_text)
        layout.addWidget(text_box)

        close_btn = QPushButton("Close")
        close_btn.setCursor(Qt.PointingHandCursor)
        close_btn.clicked.connect(self.close)
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_layout.addWidget(close_btn)
        layout.addLayout(btn_layout)

        self.setLayout(layout)


class AskMyDocsUI(QWidget):
    def __init__(self):
        super().__init__()

        self.selected_files = []
        self.latest_result = None
        self.query_count = 0

        self.setWindowTitle("AskMyDocs — Intelligent Document Assistant")
        if os.path.exists(ICON_PATH):
            self.setWindowIcon(QIcon(ICON_PATH))

        self.setGeometry(100, 50, 1400, 850)

        self.init_ui()
        self.load_saved_files()
        self.update_stats()


    def init_ui(self):
        main_layout = QHBoxLayout()
        main_layout.setSpacing(0)
        main_layout.setContentsMargins(0, 0, 0, 0)

        self.build_sidebar()
        main_layout.addWidget(self.sidebar_frame)

        self.build_main_area()
        main_layout.addWidget(self.main_frame, 1)

        self.setLayout(main_layout)

        self.set_background_image()
        self.apply_global_theme()

    def build_sidebar(self):
        self.sidebar_frame = QFrame()
        self.sidebar_frame.setObjectName("Sidebar")
        self.sidebar_frame.setFixedWidth(280)
        
        sidebar_layout = QVBoxLayout(self.sidebar_frame)
        sidebar_layout.setContentsMargins(20, 30, 20, 20)
        sidebar_layout.setSpacing(8)

        title_layout = QVBoxLayout()
        title_layout.setSpacing(2)
        app_title = QLabel("AskMyDocs")
        app_title.setObjectName("AppTitle")
        app_sub = QLabel("AI-Powered Intelligence")
        app_sub.setStyleSheet("color: #cbd5e1; font-size: 13px;")
        title_layout.addWidget(app_title)
        title_layout.addWidget(app_sub)
        
        sidebar_layout.addLayout(title_layout)
        sidebar_layout.addSpacing(20)

        self.nav_ask = self._create_nav_button("💬  Ask", active=True)
        self.nav_ask.clicked.connect(lambda: self.stacked_widget.setCurrentIndex(0))
        sidebar_layout.addWidget(self.nav_ask)

        self.nav_add_file = self._create_nav_button("📄  Add Files")
        self.nav_add_file.clicked.connect(self.add_files)
        sidebar_layout.addWidget(self.nav_add_file)

        self.nav_add_folder = self._create_nav_button("📁  Add Folder")
        self.nav_add_folder.clicked.connect(self.add_folder)
        sidebar_layout.addWidget(self.nav_add_folder)

        self.nav_ingest = self._create_nav_button("📚  Ingest Documents")
        self.nav_ingest.clicked.connect(self.ingest_documents)
        sidebar_layout.addWidget(self.nav_ingest)

        sidebar_layout.addSpacing(15)
        
        self.nav_remove = self._create_nav_button("🗑️  Remove Selected")
        self.nav_remove.clicked.connect(self.remove_selected_file)
        sidebar_layout.addWidget(self.nav_remove)

        self.nav_clear = self._create_nav_button("🧹  Clear All")
        self.nav_clear.clicked.connect(self.clear_all_files)
        sidebar_layout.addWidget(self.nav_clear)

        sidebar_layout.addStretch()

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #e2e8f0; font-size: 13px; font-weight: 500;")
        sidebar_layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setFixedHeight(6)
        sidebar_layout.addWidget(self.progress_bar)

        self.active_source_frame = QFrame()
        self.active_source_frame.setObjectName("ActiveSourceBox")
        source_layout = QVBoxLayout(self.active_source_frame)
        source_layout.setContentsMargins(15, 15, 15, 15)
        
        source_title = QLabel("Active Sources")
        source_title.setStyleSheet("color: #f8fafc; font-weight: bold; font-size: 13px;")
        source_layout.addWidget(source_title)

        self.file_list = QListWidget()
        source_layout.addWidget(self.file_list)
        
        sidebar_layout.addWidget(self.active_source_frame)

    def build_main_area(self):
        self.main_frame = QFrame()
        self.main_frame.setObjectName("MainArea")
        main_layout = QVBoxLayout(self.main_frame)
        main_layout.setContentsMargins(60, 60, 60, 30)
        main_layout.setSpacing(30)

        welcome_layout = QVBoxLayout()
        welcome_layout.setAlignment(Qt.AlignCenter)
        
        welcome_title = QLabel()
        welcome_title.setTextFormat(Qt.RichText)
        welcome_title.setText("<span style='color: #93c5fd;'>Good</span> <span style='color: #d8b4fe;'>to see you!</span>")
        welcome_title.setObjectName("WelcomeTitle")
        welcome_title.setAlignment(Qt.AlignCenter)
        
        welcome_sub = QLabel("Ask anything about your documents.\nGet accurate answers with citations from your sources.")
        welcome_sub.setObjectName("WelcomeSub")
        welcome_sub.setAlignment(Qt.AlignCenter)

        welcome_layout.addWidget(welcome_title)
        welcome_layout.addWidget(welcome_sub)
        welcome_layout.addSpacing(20)

        search_frame = QFrame()
        search_frame.setObjectName("SearchCapsule")
        search_layout = QHBoxLayout(search_frame)
        search_layout.setContentsMargins(20, 5, 10, 5)

        self.query_input = QLineEdit()
        self.query_input.setPlaceholderText("Ask a question about your documents...")
        self.query_input.returnPressed.connect(self.ask_question)
        search_layout.addWidget(self.query_input)

        self.ask_btn = QPushButton("➔")
        self.ask_btn.setObjectName("AskButtonIcon")
        self.ask_btn.setFixedSize(40, 40)
        self.ask_btn.setCursor(Qt.PointingHandCursor)
        self.ask_btn.clicked.connect(self.ask_question)
        search_layout.addWidget(self.ask_btn)
        
        welcome_layout.addWidget(search_frame)
        main_layout.addLayout(welcome_layout)

        
        self.stacked_widget = QStackedWidget()
        
        dashboard_page = QWidget()
        dash_layout = QVBoxLayout(dashboard_page)
        dash_layout.setContentsMargins(0, 20, 0, 0)
        dash_layout.setSpacing(30)

        cards_layout = QHBoxLayout()
        cards_layout.setSpacing(15)
        cards_layout.addWidget(self._create_feature_card("🔍", "Smart Search", "Find answers across\nmultiple documents"))
        cards_layout.addWidget(self._create_feature_card("❝", "Citations", "Answers backed by\nsource references"))
        cards_layout.addWidget(self._create_feature_card("🛡️", "Secure & Private", "Your data stays local\nand secure"))
        cards_layout.addWidget(self._create_feature_card("⚡", "AI Powered", "Advanced AI for deep\ndocument understanding"))
        dash_layout.addLayout(cards_layout)

        dash_layout.addStretch()

        self.stats_frame = QFrame()
        self.stats_frame.setObjectName("StatsBar")
        stats_layout = QHBoxLayout(self.stats_frame)
        stats_layout.setContentsMargins(30, 20, 30, 20)
        
        self.stat_docs_val = self._create_stat_widget("📄", "0", "Documents", stats_layout)
        self.stat_queries_val = self._create_stat_widget("🔍", "0", "Queries", stats_layout)
            
        dash_layout.addWidget(self.stats_frame)
        self.stacked_widget.addWidget(dashboard_page)

        results_page = QWidget()
        results_layout = QVBoxLayout(results_page)
        results_layout.setContentsMargins(0, 10, 0, 0)
        
        self.output_box = QTextEdit()
        self.output_box.setReadOnly(True)
        self.output_box.setObjectName("OutputBox")
        results_layout.addWidget(self.output_box)

        self.citation_layout = QHBoxLayout()
        self.citation_layout.setAlignment(Qt.AlignLeft)
        self.citation_layout.setSpacing(10)
        results_layout.addLayout(self.citation_layout)
        
        self.stacked_widget.addWidget(results_page)

        main_layout.addWidget(self.stacked_widget, 1)

        footer = QLabel("Powered by Hybrid Retrieval + Local AI")
        footer.setAlignment(Qt.AlignCenter)
        footer.setStyleSheet("color: #cbd5e1; font-size: 13px; margin-top: 10px;")
        main_layout.addWidget(footer)

    def _create_nav_button(self, text, active=False):
        btn = QPushButton(text)
        btn.setObjectName("NavActive" if active else "NavButton")
        btn.setCursor(Qt.PointingHandCursor)
        return btn

    def _create_feature_card(self, icon, title, desc):
        frame = QFrame()
        frame.setObjectName("FeatureCard")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(20, 25, 20, 25)
        layout.setSpacing(10)
        
        icon_label = QLabel(icon)
        icon_label.setStyleSheet("font-size: 24px; color: #818cf8; background: rgba(99, 102, 241, 0.15); border-radius: 8px; padding: 5px;")
        icon_label.setFixedSize(40, 40)
        icon_label.setAlignment(Qt.AlignCenter)
        
        title_label = QLabel(title)
        title_label.setStyleSheet("font-weight: bold; font-size: 15px; color: #f8fafc;")
        
        desc_label = QLabel(desc)
        desc_label.setStyleSheet("font-size: 13px; color: #cbd5e1; font-weight: 400;")
        desc_label.setWordWrap(True)

        layout.addWidget(icon_label)
        layout.addWidget(title_label)
        layout.addWidget(desc_label)
        layout.addStretch()
        return frame

    def _create_stat_widget(self, icon, value, label, parent_layout):
        container = QFrame()
        layout = QVBoxLayout(container)
        layout.setSpacing(2)
        layout.setAlignment(Qt.AlignCenter)

        val_label = QLabel(f"{icon} {value}")
        val_label.setStyleSheet("color: white; font-weight: bold; font-size: 18px;")
        val_label.setAlignment(Qt.AlignCenter)

        text_label = QLabel(label)
        text_label.setStyleSheet("color: #cbd5e1; font-size: 12px; font-weight: 500;")
        text_label.setAlignment(Qt.AlignCenter)

        layout.addWidget(val_label)
        layout.addWidget(text_label)
        parent_layout.addWidget(container)

        return val_label

    def set_background_image(self):
        if not hasattr(self, "bg_label"):
            self.bg_label = QLabel(self)
            self.bg_label.setGeometry(0, 0, self.width(), self.height())
            self.bg_label.lower()

        if os.path.exists(BACKGROUND_IMAGE_PATH):
            pixmap = QPixmap(BACKGROUND_IMAGE_PATH)
            scaled = pixmap.scaled(self.size(), Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            self.bg_label.setPixmap(scaled)
            self.bg_label.setScaledContents(True)
            blur = QGraphicsBlurEffect()
            blur.setBlurRadius(40) 
            self.bg_label.setGraphicsEffect(blur)
        else:
            self.bg_label.setStyleSheet("background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0f111a, stop:0.5 #1a1b2e, stop:1 #1e1b4b);")
            
        self.bg_label.resize(self.width(), self.height())

    def resizeEvent(self, event):
        self.set_background_image()
        super().resizeEvent(event)

    def apply_global_theme(self):
        self.setStyleSheet("""
            QWidget { font-family: "Segoe UI", sans-serif; }
            
            /* Sidebar */
            QFrame#Sidebar {
                background: rgba(20, 20, 30, 0.6);
                border-right: 1px solid rgba(255, 255, 255, 0.05);
            }
            QLabel#AppTitle { font-size: 22px; font-weight: bold; color: white; }
            
            QPushButton#NavButton {
                text-align: left; padding: 12px 15px; border: none; background: transparent; 
                border-radius: 10px; color: #cbd5e1; font-weight: 600; font-size: 14px;
            }
            QPushButton#NavButton:hover { background: rgba(255, 255, 255, 0.08); color: white; }
            
            QPushButton#NavActive {
                text-align: left; padding: 12px 15px; border: none; 
                background: rgba(99, 102, 241, 0.2); border-left: 3px solid #818cf8;
                border-radius: 8px; color: white; font-weight: 600; font-size: 14px;
            }

            QFrame#ActiveSourceBox {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 12px;
            }
            QListWidget {
                background: transparent; border: none; color: #cbd5e1; font-size: 13px; outline: none;
            }
            QListWidget::item { padding: 8px; border-radius: 6px; }
            QListWidget::item:selected { background: rgba(99, 102, 241, 0.4); color: white; }

            /* Main Area */
            QLabel#WelcomeTitle { font-size: 42px; font-weight: 800; letter-spacing: -0.5px; }
            QLabel#WelcomeSub { font-size: 16px; color: #cbd5e1; line-height: 1.5; font-weight: 400;}

            QFrame#SearchCapsule {
                background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 25px;
                max-width: 700px;
            }
            QLineEdit {
                background: transparent; border: none; color: white; font-size: 16px; padding: 10px;
            }
            QPushButton#AskButtonIcon {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #818cf8, stop:1 #c084fc);
                border: none; border-radius: 20px; color: white; font-weight: bold; font-size: 18px;
            }
            QPushButton#AskButtonIcon:hover { background: #a78bfa; }

            /* Dashboard Cards & Stats */
            QFrame#FeatureCard {
                background: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 16px;
            }
            QFrame#FeatureCard:hover {
                background: rgba(255, 255, 255, 0.08);
                border: 1px solid rgba(255, 255, 255, 0.2);
            }
            QFrame#StatsBar {
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 16px;
            }

            /* Results Output */
            QTextEdit#OutputBox {
                background: rgba(0, 0, 0, 0.3);
                border: 1px solid rgba(255, 255, 255, 0.15);
                border-radius: 16px;
                padding: 20px;
                color: #f8fafc;
                font-size: 16px;
                line-height: 1.6;
            }

            /* Progress Bar */
            QProgressBar {
                background: rgba(0, 0, 0, 0.3); border: none; border-radius: 3px; text-align: center; color: transparent;
            }
            QProgressBar::chunk { background: #818cf8; border-radius: 3px; }
            
            /* Scrollbars */
            QScrollBar:vertical { border: none; background: transparent; width: 6px; margin: 0px; }
            QScrollBar::handle:vertical { background: rgba(255,255,255,0.3); border-radius: 3px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { border: none; background: none; }
        """)

    # ==================================================
    # Core Logic
    # ==================================================

    def update_stats(self):
        doc_count = len(self.selected_files)
        self.stat_docs_val.setText(f"📄 {doc_count}")

    def save_selected_files(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(SAVED_FILES_PATH, "w", encoding="utf-8") as f:
            json.dump(self.selected_files, f, indent=4)
        self.update_stats()

    def load_saved_files(self):
        if not os.path.exists(SAVED_FILES_PATH): return
        try:
            with open(SAVED_FILES_PATH, "r", encoding="utf-8") as f:
                saved_files = json.load(f)
            for file_path in saved_files:
                if os.path.exists(file_path):
                    self.selected_files.append(file_path)
                    self.file_list.addItem(os.path.basename(file_path))
        except Exception:
            pass

    def clear_citation_buttons(self):
        while self.citation_layout.count():
            item = self.citation_layout.takeAt(0)
            widget = item.widget()
            if widget: widget.deleteLater()

    def show_citation_source(self, citation_number):
        if not self.latest_result: return
        source_chunks = self.latest_result.get("source_chunks", [])
        index = citation_number - 1
        if index < len(source_chunks):
            dialog = CitationDialog(citation_number, source_chunks[index])
            dialog.exec_()

    def build_citation_buttons(self, citations):
        self.clear_citation_buttons()
        for citation in citations:
            btn = QPushButton(f"Source [{citation}]")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setStyleSheet("""
                QPushButton { background: rgba(99, 102, 241, 0.15); border: 1px solid rgba(99, 102, 241, 0.4); border-radius: 8px; padding: 6px 12px; color: #f8fafc; }
                QPushButton:hover { background: rgba(99, 102, 241, 0.4); color: white; }
            """)
            btn.clicked.connect(lambda checked, c=citation: self.show_citation_source(c))
            self.citation_layout.addWidget(btn)

    def set_loading_state(self, is_loading, message=""):
        buttons = [self.nav_add_file, self.nav_add_folder, self.nav_remove, self.nav_clear, self.nav_ingest, self.ask_btn]
        for btn in buttons: btn.setDisabled(is_loading)
        
        self.progress_bar.setVisible(is_loading)
        if is_loading:
            self.progress_bar.setValue(0)
            self.status_label.setText(message)
        else:
            self.progress_bar.setValue(100)
            self.status_label.setText("Ready.")

    def add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Files", "", FILE_DIALOG_FILTER)
        for file in files:
            if file not in self.selected_files:
                self.selected_files.append(file)
                self.file_list.addItem(os.path.basename(file))
        self.save_selected_files()

    def add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            for root, _, files in os.walk(folder):
                for file in files:
                    if file.lower().endswith(SUPPORTED_EXTENSIONS):
                        full_path = os.path.join(root, file)
                        if full_path not in self.selected_files:
                            self.selected_files.append(full_path)
                            self.file_list.addItem(os.path.basename(full_path))
        self.save_selected_files()

    def remove_selected_file(self):
        selected_items = self.file_list.selectedItems()
        if not selected_items: return
        for item in selected_items:
            filename = item.text()
            for full_path in list(self.selected_files):
                if os.path.basename(full_path) == filename:
                    self.selected_files.remove(full_path)
                    break
            self.file_list.takeItem(self.file_list.row(item))
        self.save_selected_files()

    def clear_all_files(self):
        confirm = QMessageBox.question(self, "Confirm Clear", "Remove all selected files?", QMessageBox.Yes | QMessageBox.No)
        if confirm == QMessageBox.Yes:
            self.selected_files.clear()
            self.file_list.clear()
            self.save_selected_files()

    def ingest_documents(self):
        if not self.selected_files:
            QMessageBox.warning(self, "No Files", "Please add files first.")
            return
        try:
            self.set_loading_state(True, "Processing documents...")
            all_chunks = []
            total_files = len(self.selected_files)

            for i, file_path in enumerate(self.selected_files):
                self.status_label.setText(f"Processing {i+1}/{total_files}...")
                doc = ingest_file(file_path)
                if not doc:
                    continue
                chunks = chunk_document(doc)
                all_chunks.extend(chunks)
                self.progress_bar.setValue(int(((i + 1) / total_files) * 70))
                QApplication.processEvents()

            self.status_label.setText("Building indexes...")
            create_or_rebuild_index(all_chunks)
            self.progress_bar.setValue(85)
            index_chunks(all_chunks)
            self.progress_bar.setValue(100)
            
            self.status_label.setText("Ingestion Complete.")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            self.set_loading_state(False)

    def ask_question(self):
        query = self.query_input.text().strip()
        if not query: return

        self.stacked_widget.setCurrentIndex(1)

        try:
            self.set_loading_state(True, "Generating AI Response...")
            self.progress_bar.setValue(40)
            QApplication.processEvents()

            self.query_count += 1
            self.stat_queries_val.setText(f"🔍 {self.query_count}")

            result = agentic_answer(query)
            self.latest_result = result
            self.progress_bar.setValue(100)

            output_text = f"""✦ ANSWER
────────────────────────────────────────
{result['answer']}

✦ METRICS
────────────────────────────────────────
Confidence: {result['confidence']}
"""
            self.output_box.setText(output_text)
            self.build_citation_buttons(result.get("citations", []))

        except Exception as e:
            self.output_box.setText(f"An error occurred:\n{str(e)}")
        finally:
            self.set_loading_state(False)


def run():
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    
    app = QApplication(sys.argv)
    window = AskMyDocsUI()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    run()