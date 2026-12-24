from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
load_dotenv()

embedding = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', dimensions=300)


document =[
    "nepal is a beutifull country",
    "india is a large country",
    "bangladesh is a country in south asia",
    "bhutan is a small country"
] 

query = "which is a small country"

doc_embedding = embedding.embed_documents(document)
query_embedding = embedding.embed_query(query)

similarity = cosine_similarity([query_embedding],doc_embedding)[0]
index, score = sorted(list(enumerate(similarity)), key=lambda i: i[1] )[-1]
print(query)
print(document[index])
print("similarity score is ", score)