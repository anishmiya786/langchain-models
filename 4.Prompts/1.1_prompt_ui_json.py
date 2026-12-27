from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import load_prompt
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

load_dotenv()

st.set_page_config(page_title="Research tool")

BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = (
    BASE_DIR / "template.json"
    if (BASE_DIR / "template.json").exists()
    else BASE_DIR.parent / "template.json"
)


@st.cache_resource
def get_model() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")


@st.cache_resource
def get_template():
    return load_prompt(TEMPLATE_PATH)


model = get_model()
template = get_template()

st.header("Research tool")

paper_input = st.selectbox(
    "Select research paper",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
    key="paper_input",
)

style_input = st.selectbox(
    "Select explanation style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
    key="style_input",
)

length_input = st.selectbox(
    "Select explanation length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
    key="length_input",
)

if st.button("Summarize", key="summarize_btn"):
    chain = template | model
    with st.spinner("Generating summary..."):
        result = chain.invoke(
            {
                "paper_input": paper_input,
                "style_input": style_input,
                "length_input": length_input,
            }
        )
    st.markdown(result.text)
