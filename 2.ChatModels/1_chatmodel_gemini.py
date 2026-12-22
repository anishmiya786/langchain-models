from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-4-helium")
result = model.invoke("who is the prime minister of nepal?")
print(result.text)