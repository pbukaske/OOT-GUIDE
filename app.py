import os

import certifi

# Python on a Mac often has no certificates of its own, which breaks DSPy's connection.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

import dspy
import streamlit as st

import guide
from rag import OcarinaGuide

DEFAULT_MODEL = os.getenv("GUIDE_MODEL", "gemini/gemini-3.5-flash-lite")
EXAMPLES = ["How do I beat Phantom Ganon?", "How do I get the Hookshot?", "What does the Song of Time do?"]

st.set_page_config(page_title="Ocarina Guide", page_icon="🧭")
st.title("Ocarina Guide")
st.caption("Ask about The Legend of Zelda: Ocarina of Time. Answers come only from the Wikibooks guide.")


@st.cache_resource
def get_index():
    passages = guide.load()
    if passages is None:
        bar = st.progress(0.0, "Downloading the guide (first run only)")
        passages = guide.download(lambda done, total, title: bar.progress(done / total, f"Reading {title}"))
        bar.empty()
    return guide.GuideIndex(passages)


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for label, url in sources:
                st.markdown(f"- [{label}]({url})")


with st.sidebar:
    model = st.text_input("Model", DEFAULT_MODEL, help="provider/model, for example openai/... or anthropic/...")
    api_key = st.text_input("API key", type="password",
                            help="Leave blank if it is set as an environment variable. It isn't saved.")
    if st.button("New chat"):
        st.session_state.messages = []
    st.caption("Guide text: [Wikibooks contributors](https://en.wikibooks.org/wiki/"
               "The_Legend_of_Zelda:_Ocarina_of_Time), "
               "[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Answers are AI summaries of it. "
               "Unofficial; not affiliated with Nintendo.")

try:
    index = get_index()
except Exception as error:
    st.error(f"The guide couldn't be downloaded: {error}")
    st.stop()

messages = st.session_state.setdefault("messages", [])
for message in messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

question = st.chat_input("Ask about a place, item, boss, or song")
if not messages and not question:
    question = st.pills("Try one", EXAMPLES, key="example")

if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Checking the guide"):
                conversation = "\n".join(f"{m['role']}: {m['content']}" for m in messages[-6:])
                # dspy.context, not dspy.configure: Streamlit runs each session in its own thread.
                with dspy.context(lm=dspy.LM(model, api_key=api_key or None, max_tokens=2000)):
                    result = OcarinaGuide(index)(question=question, conversation=conversation)
        except Exception as error:
            hint = ("Couldn't connect to the model provider." if "Transport" in type(error).__name__
                    else "The model call failed. Check the model name and API key.")
            st.error(f"{hint}\n\n{type(error).__name__} (details are in the terminal)")
            print(f"Model call failed: {error}")
            st.stop()
    sources = list(dict.fromkeys(
        (f"{p.page}: {p.section}" if p.section else p.page, p.url) for p in result.sources))
    messages += [{"role": "user", "content": question},
                 {"role": "assistant", "content": result.answer, "sources": sources}]
    st.rerun()
