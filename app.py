import json
import os

import streamlit as st
from dotenv import load_dotenv
from groq import APIConnectionError, APIStatusError, AuthenticationError, Groq, RateLimitError

load_dotenv()  # reads .env on your computer

# USD per 1 million tokens (estimate only, check groq.com/pricing)
PRICES = {"openai/gpt-oss-20b": (0.075, 0.30), "openai/gpt-oss-120b": (0.15, 0.60)}
HISTORY_LIMIT = 10  # only the last 10 messages are sent, to save tokens

st.set_page_config(page_title="AI Chat App", page_icon="💬")
st.title("AI Chat App")


def get_api_key():
    key = os.getenv("GROQ_API_KEY")
    if key:
        return key
    try:
        return st.secrets["GROQ_API_KEY"]  # used on Streamlit Cloud
    except Exception:
        return None


api_key = get_api_key()
if not api_key:
    st.error("API key missing. Add GROQ_API_KEY to the .env file or Streamlit secrets.")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("tokens_in", 0)
st.session_state.setdefault("tokens_out", 0)
st.session_state.setdefault("cost", 0.0)

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", list(PRICES))
    instructions = st.text_area("Custom instructions", "You are a helpful assistant. Keep answers short.")
    temperature = st.slider("Temperature", 0.0, 1.5, 0.7, 0.1)
    max_tokens = st.slider("Max reply tokens", 256, 4096, 1024, 128)
    structured = st.checkbox("Structured (JSON) reply")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()
    st.header("Usage")
    usage_box = st.empty()


def show_usage():
    usage_box.write(
        f"Input tokens: {st.session_state.tokens_in}\n\n"
        f"Output tokens: {st.session_state.tokens_out}\n\n"
        f"Estimated cost: ${st.session_state.cost:.6f}"
    )


def show(message):
    with st.chat_message(message["role"]):
        if message.get("is_json"):
            st.json(message["content"])
        else:
            st.markdown(message["content"])


def ask_ai(question):
    system = instructions
    if structured:
        system += ' Reply only in JSON like {"answer": "...", "key_points": ["..."]}.'
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-HISTORY_LIMIT:]]
    options = {
        "model": model,
        "messages": [{"role": "system", "content": system}, *history, {"role": "user", "content": question}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
        "reasoning_effort": "low",
    }
    if structured:
        options["response_format"] = {"type": "json_object"}

    response = Groq(api_key=api_key, timeout=30, max_retries=2).chat.completions.create(**options)

    usage = response.usage
    price_in, price_out = PRICES[model]
    st.session_state.tokens_in += usage.prompt_tokens
    st.session_state.tokens_out += usage.completion_tokens
    st.session_state.cost += (usage.prompt_tokens * price_in + usage.completion_tokens * price_out) / 1_000_000

    reply = response.choices[0].message.content
    if not reply:
        raise ValueError("Empty reply. Increase 'Max reply tokens' and try again.")
    if structured:
        json.loads(reply)  # make sure it is valid JSON
    return reply


for message in st.session_state.messages:
    show(message)

question = st.chat_input("Type your message")
if question and question.strip():
    show({"role": "user", "content": question})
    try:
        with st.spinner("Thinking..."):
            reply = ask_ai(question)
    except AuthenticationError:
        st.error("Wrong API key. Create a new key and update it.")
    except RateLimitError:
        st.error("Free limit reached. Wait a minute and try again.")
    except APIConnectionError:
        st.error("No connection. Check your internet and try again.")
    except APIStatusError as error:
        st.error(f"API error {error.status_code}. Try again or choose another model.")
    except ValueError as error:  # also covers invalid JSON
        st.error(f"Could not read the reply: {error}")
    else:
        answer = {"role": "assistant", "content": reply, "is_json": structured}
        st.session_state.messages += [{"role": "user", "content": question}, answer]
        show(answer)

show_usage()
