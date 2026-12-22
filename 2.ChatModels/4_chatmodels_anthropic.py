from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()

model = ChatAnthropic(model="claude-haiku-4-5-20251001", temperature=0)

response = model.invoke("What is the capital of Nepal?")
print(response.content)