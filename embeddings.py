from langchain_huggingface import HuggingFaceEmbeddings
from pdf_loader import extract_text
from text_splitter import create_chunks


def get_embedding_model():

    model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return model


if __name__ == "__main__":

    documents = extract_text("sample.pdf")
    chunks = create_chunks(documents)

    model = get_embedding_model()

    texts = [chunk["text"] for chunk in chunks]

    vectors = model.embed_documents(texts)

    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(vectors))
    print("Embedding dimensions:", len(vectors[0]))

    print("\nFirst 10 values:")
    print(vectors[0][:10])