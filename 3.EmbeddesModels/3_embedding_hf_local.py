from langchain_huggingface import HuggingFaceEmbeddings

embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
text = "Ths is the open model fro generate embedding"
vectore = embedding.embed_query(text)
print(str(vectore))


doc_text = ["Ths is the open model fro generate embedding",
            "hello"]
doc_vectore = embedding.embed_documents(doc_text)
print(doc_vectore)