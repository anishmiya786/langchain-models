from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model  = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_completion_tokens=1)

result = model.invoke("What is the capital of Nepal?")
print(result.content)