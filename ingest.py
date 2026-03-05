import os
import re
import logging
from typing import List, Dict

import fitz  # PyMuPDF
from pypdf import PdfReader
import pytesseract
from PIL import Image


# ==============================
# CONFIGURATION
# ==============================

TESSERACT_PATH = r"C:\Users\Sneha Majumder\new dependencie\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH


# ==============================
# LOGGING
# ==============================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


class PDFExtractor:
    """
    Production-ready PDF extractor:
    - Text extraction (fast)
    - OCR fallback (no Poppler needed)
    - Page metadata
    """

    def __init__(self, ocr_enabled: bool = True):
        self.ocr_enabled = ocr_enabled

    # ====================================
    # Extract from single PDF
    # ====================================
    def extract_from_pdf(self, pdf_path: str) -> List[Dict]:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"{pdf_path} not found")

        logging.info(f"Processing: {pdf_path}")
        documents = []

        try:
            reader = PdfReader(pdf_path)
            pdf_document = fitz.open(pdf_path)

            for page_number, page in enumerate(reader.pages):
                text = page.extract_text()

                # If normal extraction fails → use OCR
                if not text and self.ocr_enabled:
                    logging.warning(
                        f"No text found on page {page_number + 1}. Using OCR..."
                    )
                    text = self._extract_with_ocr(pdf_document, page_number)

                cleaned_text = self._clean_text(text)

                if cleaned_text:
                    documents.append({
                        "page": page_number + 1,
                        "text": cleaned_text,
                        "source": os.path.basename(pdf_path)
                    })

            logging.info(f"Finished processing {pdf_path}")
            return documents

        except Exception as e:
            logging.error(f"Error processing {pdf_path}: {e}")
            return []

    # ====================================
    # OCR Using PyMuPDF (No Poppler)
    # ====================================
    def _extract_with_ocr(self, pdf_document, page_number: int) -> str:
        try:
            page = pdf_document.load_page(page_number)
            pix = page.get_pixmap(dpi=300)  # high resolution for better OCR

            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            text = pytesseract.image_to_string(img)
            return text

        except Exception as e:
            logging.error(f"OCR failed: {e}")
            return ""

    # ====================================
    # Clean Text
    # ====================================
    def _clean_text(self, text: str) -> str:
        if not text:
            return ""

        text = re.sub(r'\s+', ' ', text)
        return text.strip()


# ====================================
# Extract from folder
# ====================================
def extract_from_folder(folder_path: str) -> List[Dict]:
    extractor = PDFExtractor()
    all_docs = []

    for file in os.listdir(folder_path):
        if file.lower().endswith(".pdf"):
            full_path = os.path.join(folder_path, file)
            docs = extractor.extract_from_pdf(full_path)
            all_docs.extend(docs)

    return all_docs


# ====================================
# TEST BLOCK
# ====================================
if __name__ == "__main__":
    folder = "data/"
    documents = extract_from_folder(folder)

    print(f"\nTotal pages extracted: {len(documents)}\n")

    for doc in documents[:3]:
        print("SOURCE:", doc["source"])
        print("PAGE:", doc["page"])
        print("TEXT PREVIEW:", doc["text"][:300])
        print("-" * 80)

    if not documents:
        print("No documents found.")