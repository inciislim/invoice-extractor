"""Extract three fields from a single PDF invoice

Reads one PDF from ./samples, sends its text to a local model (via Ollama),
Prints back JSON with those three fields:
-supplier name
-invoice number
-invoice date

Structured outputs guarantee the model returns that shape only """

import sys
import json
from pathlib import Path
from pydantic import BaseModel
from pypdf import PdfReader
from ollama import chat


MODEL = "llama3.2"


class Invoice(BaseModel):
    """The exact shape we expect from the model, nothing else allowed"""
    supplier_name: str
    invoice_number: str
    invoice_date: str


def read_pdf_text(pdf_path):
    reader = PdfReader(pdf_path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def find_sample_pdf(folder="samples"):
    """Return the first *.pdf file found in the samples folder"""
    pdfs = sorted(Path(folder).glob("*.pdf"))

    if not pdfs:
        sys.exit(f"No pdf could be found in ./{folder}/. Put an invoice PDF there and try again.")

    return pdfs[0]


def main():
    pdf_path = find_sample_pdf()
    print(f"Reading: {pdf_path}")
    invoice_text = read_pdf_text(pdf_path)
    if not invoice_text.strip():
        sys.exit("Could not extract any text from that PDF (it may be a scanned image)")

    # Send the text to the local model and force the output into the Invoice shape.
    response = chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": (
                    "Here is the text extracted from an invoice PDF. Extract the "
                    "supplier name, the invoice number, and the invoice date. "
                    "Return the date exactly as it appears on the invoice.\n\n"
                    f"{invoice_text}"
                ),
            }
        ],
        # Pydantic turns the Invoice class into a JSON Schema; Ollama uses it
        # to constrain the model's output to exactly that shape.
        format=Invoice.model_json_schema(),
    )

    # response.message.content is a JSON string; validate it into an Invoice.
    invoice = Invoice.model_validate_json(response.message.content)
    print(json.dumps(invoice.model_dump(), indent=2))


if __name__ == "__main__":
    main()
