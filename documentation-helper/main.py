from http.client import responses

from backend.core import run_llm
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.header("Documentation Helper Bot")

if "user_prompt_history" not in st.session_state:
    st.session_state["user_prompt_history"] = []

if "chat_answers_history" not in st.session_state:
    st.session_state["chat_answers_history"] = []

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


def create_sources_string(source_urls: set[str]) -> str:
    if not source_urls:
        return ""
    sources_list = list(source_urls)
    sources_list.sort()
    sources_string = "sources:\n"
    for i, source in enumerate(sources_list):
        sources_string += f"- {source}\n"
    return sources_string

prompt = st.text_input("Prompt", placeholder="Enter your prompt here..")

if prompt:
    with st.spinner(text="Generating responses.."):
        generated_responses = run_llm(query=prompt, chat_history=st.session_state["chat_history"])
        sources = set([doc.metadata["source"] for doc in generated_responses["source_documents"]])
        formatted_response = f"{generated_responses['result']} \n\n {create_sources_string(sources)}"

        st.session_state["user_prompt_history"].append(prompt)
        st.session_state["chat_answers_history"].append(formatted_response)
        st.session_state["chat_history"].append(('human', prompt))
        st.session_state["chat_history"].append(('ai', generated_responses['result']))

    if st.session_state["chat_answers_history"]:
        for generated_response, user_query in zip(
                st.session_state["chat_answers_history"],
                st.session_state["user_prompt_history"],
        ):
            st.chat_message("user").write(user_query)
            st.chat_message("assistant").write(generated_response)
