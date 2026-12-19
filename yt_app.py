import os

import streamlit as st

# ✅ NEW: on Streamlit Cloud the key comes from "Secrets"
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass   # on your own computer, the .env file is used instead

from yt_core import (
    TranscriptError,
    ask,
    build_store,
    docs_from_ai_transcript,
    docs_from_text,
    get_api_key,
    get_video_id,
    load_documents,
    mmss,
    summarize_video,            # ✅ NEW
    transcribe_file,
    transcribe_youtube,
)

st.set_page_config(page_title="Chat with a YouTube video", page_icon="🎬")
st.title("🎬 Chat with a YouTube video")

try:
    get_api_key()
except ValueError as e:
    st.error(str(e))
    st.stop()


def start_session(video_id, docs):
    with st.spinner("Creating the index..."):
        store = build_store(docs)
    st.session_state.video_id = video_id
    st.session_state.store = store
    st.session_state.docs = docs                 # ✅ NEW: the summary needs ALL chunks
    st.session_state.n_chunks = len(docs)
    st.session_state.history = []
    st.session_state.no_captions_id = None


def show_sources(hits):
    if not hits:                                  # ✅ NEW: a summary has no sources
        return
    video_id = st.session_state.video_id
    with st.expander("Sources (what the AI read)"):
        for hit in hits:
            start = hit.metadata.get("start")
            if start is not None and video_id:
                link = f"https://youtu.be/{video_id}?t={start}"
                st.markdown(f"**[{mmss(start)}]({link})**")
            elif start is not None:
                st.markdown(f"**{mmss(start)}**")
            st.caption(hit.page_content[:300] + "...")


# ✅ NEW: "summarize" questions use the summary, other questions use search (RAG)
def run_question(question):
    if "summar" in question.lower():
        return summarize_video(st.session_state.docs), []
    return ask(st.session_state.store, question)


# ---------- Option 1: YouTube captions ----------
url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")

if st.button("Load video"):
    try:
        video_id = get_video_id(url)
        with st.spinner("Getting the transcript..."):
            docs = load_documents(video_id)
        start_session(video_id, docs)
    except ValueError as e:                                    # a bad link
        st.warning(str(e))
    except TranscriptError as e:                               # a real subtitle problem
        st.session_state.no_captions_id = video_id
        st.error("Could not get the transcript. The video may have no subtitles, or YouTube blocked the request.")
        st.caption(f"Details: {e}")
    except Exception as e:                                     # any other bug
        st.error(f"Error inside the app (not a subtitle problem): {e}")

# ---------- Option 2: AI transcription from the public YouTube link ----------
if st.session_state.get("no_captions_id"):
    st.info(
        "No usable subtitles. Gemini can listen to the video and write the transcript. "
        "This is slower and uses your quota. Only public videos work."
    )
    if st.button("🤖 Transcribe with AI"):
        video_id = st.session_state.no_captions_id
        try:
            with st.spinner("Gemini is listening to the video... this can take a few minutes."):
                docs = docs_from_ai_transcript(transcribe_youtube(video_id))
            start_session(video_id, docs)
        except TranscriptError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"AI transcription failed: {e}")

# ---------- Option 3: upload an audio or video file ----------
with st.expander("Or upload an audio / video file"):
    media = st.file_uploader(
        "Audio or video file",
        type=["mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "mov", "webm"],
        key="media",
    )
    if st.button("Transcribe file"):
        if media is None:
            st.warning("Please choose a file first.")
        else:
            try:
                with st.spinner("Uploading and transcribing... this can take a few minutes."):
                    docs = docs_from_ai_transcript(transcribe_file(media.getvalue(), media.name))
                start_session(None, docs)
            except TranscriptError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Transcription failed: {e}")

# ---------- Option 4: paste the transcript ----------
with st.expander("Transcript not working? Paste the text instead"):
    pasted = st.text_area("Paste the transcript text here", height=150)
    if st.button("Use pasted text"):
        if len(pasted.strip()) < 200:
            st.warning("Please paste a longer text (at least 200 characters).")
        else:
            try:
                start_session(None, docs_from_text(pasted))
            except Exception as e:
                st.error(f"Could not create the index: {e}")

# ---------- Chat ----------
if "store" in st.session_state:
    if st.session_state.video_id:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")
    st.success(f"Ready: {st.session_state.n_chunks} chunks")

    summary_clicked = st.button("📝 Summarize the whole video")      # ✅ NEW

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            show_sources(item["hits"])

    question = st.chat_input("Ask a question about the video")

    if summary_clicked:                                               # ✅ NEW: the button acts like a typed question
        question = "Summarize the whole video"

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and thinking..."):
                    answer, hits = run_question(question)             # ✏️ CHANGED: was ask(...)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()
            st.markdown(answer)
            show_sources(hits)

        st.session_state.history.append(
            {"question": question, "answer": answer, "hits": hits}
        )