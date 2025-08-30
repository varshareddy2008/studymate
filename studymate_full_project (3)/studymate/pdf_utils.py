from typing import Union
import fitz  # PyMuPDF

def extract_text_from_pdf(file_like: Union[str, bytes, "BytesIO"]) -> str:
    doc = fitz.open(stream=file_like, filetype="pdf") if not isinstance(file_like, str) else fitz.open(file_like)
    texts = []
    for page in doc:
        texts.append(page.get_text("text", sort=True))
    doc.close()
    return "\n".join(texts)
