import sys
import re
from pathlib import Path
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QTextEdit, QPushButton, QComboBox, QLabel, QFileDialog, QMessageBox
)
from PySide6.QtCore import Qt, QThread, Signal

# Import document readers
import docx
import pypdf

from llama_cpp import Llama


# ---------------------------------------------------------
# BACKGROUND WORKER FOR AI DOWNLOADING & GENERATION
# ---------------------------------------------------------
class AIWorker(QThread):
    finished_signal = Signal(str)
    error_signal = Signal(str)
    status_signal = Signal(str)
    model_loaded_signal = Signal(object)

    def __init__(self, raw_text: str, llm_instance=None):
        super().__init__()
        self.raw_text = raw_text
        self.llm = llm_instance

    def run(self):
        try:
            # Step 1: Load model in background thread if not already loaded
            if self.llm is None:
                self.status_signal.emit("Downloading/Loading Llama 3.2 GGUF to GPU (first run may take a moment)...")
                self.llm = Llama.from_pretrained(
                    repo_id="bartowski/Llama-3.2-3B-Instruct-GGUF",
                    filename="Llama-3.2-3B-Instruct-Q5_K_M.gguf",
                    n_gpu_layers=-1,  # Full GPU offload
                    n_ctx=2048,
                    verbose=False,
                )
                self.model_loaded_signal.emit(self.llm)

            self.status_signal.emit("AI is reformatting and cleaning text...")

            # Step 2: Build prompt and query model
            prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a text editor. Reformat the user's text: fix bad spacing, remove extra blank lines, fix letter casing, and preserve paragraphs. Output ONLY the cleaned text with no intro or explanation.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{self.raw_text[:3000]}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""

            response = self.llm(prompt, max_tokens=1024, temperature=0.1)
            cleaned_text = response['choices'][0]['text'].strip()
            
            self.finished_signal.emit(cleaned_text)

        except Exception as e:
            self.error_signal.emit(str(e))


# ---------------------------------------------------------
# MAIN PYSIDE6 APPLICATION
# ---------------------------------------------------------
class TextDocumentCleanerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Auto Text & Document Cleaner")
        self.resize(1000, 600)

        self.llm = None
        self.ai_worker = None

        self._setup_ui()

    def _setup_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)

        # --- TOP CONTROL BAR ---
        top_bar = QHBoxLayout()

        self.upload_btn = QPushButton("📁 Upload Document (.txt, .docx, .pdf)")
        self.upload_btn.clicked.connect(self.upload_file)

        self.case_mode = QComboBox()
        self.case_mode.addItems([
            "Sentence case (First letter big)", 
            "lowercase (all small)", 
            "UPPERCASE (ALL BIG)", 
            "Title Case (Every Word)"
        ])
        self.case_mode.currentIndexChanged.connect(self.process_text)

        self.clean_btn = QPushButton("✨ Auto-Clean Text")
        self.clean_btn.clicked.connect(self.process_text)

        self.ai_btn = QPushButton("🤖 Clean with Local AI")
        self.ai_btn.clicked.connect(self.run_ai_cleaner)

        top_bar.addWidget(self.upload_btn)
        top_bar.addWidget(QLabel(" Letter Casing:"))
        top_bar.addWidget(self.case_mode)
        top_bar.addWidget(self.clean_btn)
        top_bar.addWidget(self.ai_btn)
        top_bar.addStretch()

        main_layout.addLayout(top_bar)

        # --- SIDE-BY-SIDE TEXT EDITORS ---
        editor_layout = QHBoxLayout()

        # Input Area (Left)
        left_box = QVBoxLayout()
        left_box.addWidget(QLabel("<b>Original Input (Type, Paste, or Upload File):</b>"))
        self.input_edit = QTextEdit()
        self.input_edit.setPlaceholderText("Type/paste text here OR click 'Upload Document' above...")
        self.input_edit.textChanged.connect(self.process_text)
        left_box.addWidget(self.input_edit)

        # Output Area (Right)
        right_box = QVBoxLayout()
        right_box.addWidget(QLabel("<b>Cleaned Output:</b>"))
        self.output_edit = QTextEdit()
        self.output_edit.setReadOnly(True)
        right_box.addWidget(self.output_edit)

        editor_layout.addLayout(left_box)
        editor_layout.addLayout(right_box)

        main_layout.addLayout(editor_layout)

        # --- BOTTOM ACTION BAR ---
        bottom_bar = QHBoxLayout()
        self.copy_btn = QPushButton("📋 Copy Cleaned Text")
        self.copy_btn.clicked.connect(self.copy_output)
        
        self.save_btn = QPushButton("💾 Save Cleaned Text")
        self.save_btn.clicked.connect(self.save_file)

        self.status_label = QLabel("Ready")

        bottom_bar.addWidget(self.copy_btn)
        bottom_bar.addWidget(self.save_btn)
        bottom_bar.addWidget(self.status_label)
        bottom_bar.addStretch()

        main_layout.addLayout(bottom_bar)

    # --- FILE UPLOAD LOGIC ---
    def upload_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Document",
            "",
            "Supported Documents (*.txt *.docx *.pdf);;Text Files (*.txt);;Word Documents (*.docx);;PDF Files (*.pdf)"
        )

        if not file_path:
            return

        try:
            ext = Path(file_path).suffix.lower()
            text_content = ""

            if ext == ".txt":
                with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                    text_content = f.read()

            elif ext == ".docx":
                doc = docx.Document(file_path)
                text_content = "\n".join([p.text for p in doc.paragraphs if p.text])

            elif ext == ".pdf":
                reader = pypdf.PdfReader(file_path)
                text_content = "\n".join([page.extract_text() or "" for page in reader.pages])

            self.input_edit.setPlainText(text_content)
            self.status_label.setText(f"Loaded file: {Path(file_path).name}")

        except Exception as e:
            QMessageBox.critical(self, "Error Reading File", f"Could not read document:\n{str(e)}")

    # --- CLEANING & FORMATTING LOGIC ---
    def process_text(self):
        raw_text = self.input_edit.toPlainText()
        if not raw_text.strip():
            self.output_edit.setPlainText("")
            return

        # 1. Trim side margins on every line & shrink multi-spaces
        cleaned_lines = []
        for line in raw_text.splitlines():
            line_trimmed = line.strip()
            line_clean = re.sub(r'[ \t]+', ' ', line_trimmed)
            cleaned_lines.append(line_clean)

        # 2. Rejoin lines
        cleaned_text = "\n".join(cleaned_lines)

        # 3. Collapse 3 or more newlines down to max 2
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text).strip()

        # 4. Apply selected casing while preserving paragraph newlines
        selected_mode = self.case_mode.currentIndex()
        if selected_mode == 0:  # Sentence case
            lines = cleaned_text.split("\n")
            cased_lines = []
            for l in lines:
                if not l.strip():
                    cased_lines.append("")
                    continue
                sentences = re.split(r'(?<=[.!?])\s+', l)
                cased_lines.append(" ".join([s.strip().capitalize() for s in sentences if s.strip()]))
            cleaned_text = "\n".join(cased_lines)

        elif selected_mode == 1:
            cleaned_text = cleaned_text.lower()
        elif selected_mode == 2:
            cleaned_text = cleaned_text.upper()
        elif selected_mode == 3:
            cleaned_text = cleaned_text.title()

        self.output_edit.setPlainText(cleaned_text)

    def copy_output(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(self.output_edit.toPlainText())
        self.status_label.setText("Copied cleaned text to clipboard!")

    # --- SAVE FILE LOGIC ---
    def save_file(self):
        cleaned_text = self.output_edit.toPlainText()
        if not cleaned_text.strip():
            QMessageBox.warning(self, "Empty Text", "There is no cleaned text available to save!")
            return

        file_path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Cleaned File",
            "Cleaned_Document.txt",
            "Text File (*.txt);;Word Document (*.docx)"
        )

        if not file_path:
            return

        try:
            path_obj = Path(file_path)
            ext = path_obj.suffix.lower()

            if not ext:
                ext = ".docx" if "docx" in selected_filter else ".txt"
                file_path += ext

            if ext == ".txt":
                with open(file_path, "w", encoding="utf-8") as f:
                    f.write(cleaned_text)

            elif ext == ".docx":
                doc = docx.Document()
                for paragraph_text in cleaned_text.split("\n"):
                    if paragraph_text.strip():
                        doc.add_paragraph(paragraph_text)
                doc.save(file_path)

            self.status_label.setText(f"Successfully saved: {Path(file_path).name}")
            QMessageBox.information(self, "Success", f"File saved successfully to:\n{file_path}")

        except Exception as e:
            QMessageBox.critical(self, "Save Error", f"Could not save document:\n{str(e)}")

    # --- AI CLEANING METHOD (THREAD-SAFE) ---
    def run_ai_cleaner(self):
        raw_text = self.input_edit.toPlainText()
        if not raw_text.strip():
            QMessageBox.warning(self, "No Text", "Please type or paste text to clean!")
            return

        # Disable AI button during processing
        self.ai_btn.setEnabled(False)
        self.status_label.setText("Starting Local AI task...")

        # Initialize background worker
        self.ai_worker = AIWorker(raw_text, self.llm)
        self.ai_worker.status_signal.connect(self.status_label.setText)
        self.ai_worker.model_loaded_signal.connect(self._store_loaded_model)
        self.ai_worker.finished_signal.connect(self._on_ai_finished)
        self.ai_worker.error_signal.connect(self._on_ai_error)
        self.ai_worker.start()

    def _store_loaded_model(self, llm_instance):
        self.llm = llm_instance

    def _on_ai_finished(self, cleaned_text):
        self.output_edit.setPlainText(cleaned_text)
        self.status_label.setText("Finished cleaning with Local AI!")
        self.ai_btn.setEnabled(True)

    def _on_ai_error(self, error_msg):
        QMessageBox.critical(self, "AI Error", f"Failed to run local AI:\n{error_msg}")
        self.status_label.setText("AI processing failed.")
        self.ai_btn.setEnabled(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = TextDocumentCleanerApp()
    window.show()
    sys.exit(app.exec())