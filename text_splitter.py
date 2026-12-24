from langchain_text_splitters import RecursiveCharacterTextSplitter
from pdf_loader import extract_text


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = []

    for doc in documents:

        page_chunks = splitter.split_text(doc["text"])

        for chunk in page_chunks:
            chunks.append({
                "page": doc["page"],
                "text": chunk
            })

    return chunks


if __name__ == "__main__":

    documents = extract_text("sample.pdf")
    chunks = create_chunks(documents)

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:3], start=1):
        print("\nChunk:", i)
        print("Page:", chunk["page"])
        print(chunk["text"])
        print("-" * 50)