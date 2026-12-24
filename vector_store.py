from langchain_community.vectorstores import FAISS
from pdf_loader import extract_text
from text_splitter import create_chunks
from embeddings import get_embedding_model


def create_vector_store(chunks):

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    metadata = [
        {"page": chunk["page"]}
        for chunk in chunks
    ]

    vector_store = FAISS.from_texts(
        texts=texts,
        embedding=model,
        metadatas=metadata
    )

    return vector_store


if __name__ == "__main__":

    documents = extract_text("sample.pdf")
    chunks = create_chunks(documents)

    vector_store = create_vector_store(chunks)

    print("Vector store created successfully!")

    vector_store.save_local("faiss_index")

    print("Total vectors:", vector_store.index.ntotal)

    question = input("\nEnter your question: ")

    results = vector_store.similarity_search(
        question,
        k=3
    )

    for i, result in enumerate(results, start=1):

        print("\nResult:", i)
        print("Page:", result.metadata["page"])
        print(result.page_content)
        print("-" * 50)