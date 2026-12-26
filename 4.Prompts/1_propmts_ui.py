from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

load_dotenv()

st.set_page_config(page_title="Research tools")


@st.cache_resource
def get_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


model = get_model()

st.header("Research tools")
user_input = st.text_input("Enter your prompt", key="prompt_input")

if st.button("Submit", key="submit_btn"):
    if not user_input.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating response..."):
            result = model.invoke(user_input)
        st.markdown(result.text)
