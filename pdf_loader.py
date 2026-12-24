from pypdf import PdfReader


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    documents = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        if text and text.strip():
            documents.append({
                "page": page_number,
                "text": text
            })

    return documents


if __name__ == "__main__":
    documents = extract_text("sample.pdf")

    for doc in documents:
        print("Page:", doc["page"])
        print(doc["text"])
        print("-" * 50)