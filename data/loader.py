import os
from typing import Dict, List
from pypdf import PdfReader
from docx import Document
from core.logger import get_logger
from core.interfaces import BaseExtractor

logger = get_logger(__name__)

class TXTExtractor(BaseExtractor):
    def extract(self, file_path: str) -> str:
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as file:
                return file.read()
        except Exception as e:
            logger.error(f"Error loading TXT {file_path}: {e}")
            return ""

class PDFExtractor(BaseExtractor):
    def extract(self, file_path: str) -> str:
        text = ""
        try:
            reader = PdfReader(file_path)
            for page_number, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n\n[Page {page_number}]\n{page_text}"
        except Exception as e:
            logger.error(f"Error loading PDF {file_path}: {e}")
        return text

class DocxExtractor(BaseExtractor):
    def extract(self, file_path: str) -> str:
        text = ""
        try:
            document = Document(file_path)
            for paragraph in document.paragraphs:
                text += paragraph.text + "\n"
        except Exception as e:
            logger.error(f"Error loading DOCX {file_path}: {e}")
        return text

class DocumentLoader:
    def __init__(self, folder_path: str, extractors: Dict[str, BaseExtractor] = None):
        self.folder_path = folder_path
        self.extractors = extractors or {
            ".txt": TXTExtractor(),
            ".pdf": PDFExtractor(),
            ".docx": DocxExtractor()
        }

    def load_documents(self) -> List[Dict[str, str]]:
        documents = []
        if not os.path.exists(self.folder_path):
            logger.warning(f"Folder not found: {self.folder_path}")
            return documents

        for filename in os.listdir(self.folder_path):
            file_path = os.path.join(self.folder_path, filename)
            ext = os.path.splitext(filename)[1].lower()

            if ext not in self.extractors:
                logger.info(f"Skipping unsupported file type: {filename}")
                continue

            extractor = self.extractors[ext]
            text = extractor.extract(file_path)

            if text.strip():
                documents.append({
                    "filename": filename,
                    "file_path": file_path,
                    "text": text.strip()
                })
            else:
                logger.warning(f"No text extracted from {filename}")

        return documents
