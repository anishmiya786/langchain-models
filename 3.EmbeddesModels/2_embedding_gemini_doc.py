from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
document =[
    "nepal is a beutifull country",
    "india is a large country",
    "bangladesh is a country in south asia",
    "bhutan is a small country"
] 

embedding = GoogleGenerativeAIEmbeddings(model='gemini-embedding-001', dimensions=32)
result = embedding.embed_documents(document)
print(str(result))