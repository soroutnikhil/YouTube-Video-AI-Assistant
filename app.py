import streamlit as st
from urllib.parse import urlparse, parse_qs
from youtube_transcript_api import YouTubeTranscriptApi
from deep_translator import GoogleTranslator

# ========= existing imports =========
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

import os


# API key
os.environ["GROQ_API_KEY"] = "gsk_ONGanZHSumEwMuDlHnoYWGdyb3FYdeHeIbBf0TqmKbcyVwRiSuD"


# URL → ID
def extract_video_id(url):
    try:
        parsed = urlparse(url)

        if "youtube.com" in parsed.netloc:
            return parse_qs(parsed.query)["v"][0]

        elif "youtu.be" in parsed.netloc:
            return parsed.path[1:]

    except:
        return None


# ========= UI =========

st.set_page_config(
    page_title="YouTube Video AI Assistant",
    layout="centered"
)

st.title("🎥 Video To Text Smart AI Converter")

st.caption(
    "How it works? Paste YouTube URL and ask any question from the video."
)

video_url = st.text_input(
    "Paste YouTube URL"
)

question = st.text_input(
    "Ask question"
)


if st.button("Generate Answer"):

    with st.spinner("Processing video..."):

        video_id = extract_video_id(video_url)

        ytt_api = YouTubeTranscriptApi()

        transcript_list = ytt_api.fetch(
            video_id,
            languages=["en","hi"]
        )

        transcript = " ".join(
            chunk.text
            for chunk in transcript_list
        )

        try:
            transcript = GoogleTranslator(
                source="auto",
                target="en"
            ).translate(transcript)

        except:
            pass


        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        semantic_splitter = SemanticChunker(
            embeddings=embeddings
        )

        semantic_chunks = semantic_splitter.create_documents(
            [transcript]
        )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100
        )

        chunks = splitter.split_documents(
            semantic_chunks
        )


        vector_store = FAISS.from_documents(
            chunks,
            embeddings
        )

        retriever = vector_store.as_retriever(
            search_kwargs={"k":4}
        )


        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            temperature=0.2
        )


        prompt = PromptTemplate(
            template="""
Answer only from context.

Context:
{context}

Question:
{question}
""",
            input_variables=[
                "context",
                "question"
            ]
        )


        retrieved_docs = retriever.invoke(question)

        context_text = "\n\n".join(
            doc.page_content
            for doc in retrieved_docs
        )


        final_prompt = prompt.format(
            context=context_text,
            question=question
        )


        answer = llm.invoke(
            final_prompt
        )

        st.success("Answer")

        st.write(answer.content)