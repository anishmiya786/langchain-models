from ddgs import DDGS
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()


def search_latest(query: str, max_results: int = 5) -> list[dict]:
    """Fetch live web and news results from DuckDuckGo."""
    with DDGS() as ddgs:
        news_results = list(ddgs.news(query, max_results=max_results))
        web_results = list(ddgs.text(query, max_results=max_results))

    combined = []
    for item in news_results:
        combined.append(
            {
                "title": item.get("title", ""),
                "body": item.get("body", ""),
                "url": item.get("url", ""),
                "date": item.get("date", ""),
            }
        )
    for item in web_results:
        combined.append(
            {
                "title": item.get("title", ""),
                "body": item.get("body", ""),
                "url": item.get("href", ""),
                "date": "",
            }
        )
    return combined


query = "Who is the current Prime Minister of Nepal?"
results = search_latest(query, max_results=5)

context = "\n\n".join(
    f"Title: {r['title']}\nDate: {r['date']}\nSnippet: {r['body']}\nURL: {r['url']}"
    for r in results
)

model = ChatGoogleGenerativeAI(model="gemini-4-helium")
prompt = (
    "Answer the user's question based on the latest search results below. "
    "Prioritize the most recent news and be concise.\n\n"
    f"Question: {query}\n\n"
    f"Search Results:\n{context}"
)

response = model.invoke(prompt)
print(response.text)

print("\nSources:")
for r in results[:5]:
    if r["url"]:
        print(f"- {r['title']}: {r['url']}")
