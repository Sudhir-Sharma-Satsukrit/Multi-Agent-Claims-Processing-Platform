from pypdf import PdfReader
from io import BytesIO

def extract_pdf_text(uploaded_file):

    pdf_reader = PdfReader(BytesIO(uploaded_file.getvalue()))

    extracted_text = ""

    for page in pdf_reader.pages:
        text = page.extract_text() or ""
        extracted_text += text + "\n"

    return extracted_text




