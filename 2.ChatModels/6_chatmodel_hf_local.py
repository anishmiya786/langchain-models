from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    pipeline_kwargs={
        "temperature": 0.6,
        "do_sample": True,
        "max_new_tokens": 1500,
        "return_full_text": False,
    },
)

model = ChatHuggingFace(llm=llm)
result = model.invoke("tell me about nepal?")
print(result.content)
