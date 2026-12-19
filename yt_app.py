import streamlit as st
 
from yt_core import (
    TranscriptError,
    get_api_key,
    ask,
    build_store,
    docs_from_text,
    get_video_id,
    load_documents,
    mmss,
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
    st.session_state.n_chunks = len(docs)
    st.session_state.history = []


def show_sources(hits):
    video_id = st.session_state.video_id
    with st.expander("Sources (what the AI read)"):
        for hit in hits:
            start = hit.metadata.get("start")
            if start is not None and video_id:
                link = f"https://youtu.be/{video_id}?t={start}"
                st.markdown(f"**[{mmss(start)}]({link})**")
            st.caption(hit.page_content[:300] + "...")


# ---------- Step 1: load a video ----------
url = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...")

if st.button("Load video"):
    try:
        video_id = get_video_id(url)
        with st.spinner("Getting the transcript..."):
            docs = load_documents(video_id)
        start_session(video_id, docs)
    except ValueError as e:                                    # ✅ NEW: bad link
        st.warning(str(e))
    except TranscriptError as e:                               # ✅ NEW: a real subtitle problem
        st.error("Could not get the transcript. The video may have no subtitles, or YouTube blocked the request.")
        st.caption(f"Details: {e}")
    except Exception as e:                                     # ✏️ CHANGED: any other bug
        st.error(f"Error inside the app (not a subtitle problem): {e}")


# ---------- Backup: paste the transcript ----------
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

# ---------- Step 2: chat ----------
if "store" in st.session_state:
    if st.session_state.video_id:
        st.video(f"https://www.youtube.com/watch?v={st.session_state.video_id}")
    st.success(f"Ready: {st.session_state.n_chunks} chunks")

    for item in st.session_state.history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            st.markdown(item["answer"])
            show_sources(item["hits"])

    question = st.chat_input("Ask a question about the video")

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching and thinking..."):
                    answer, hits = ask(st.session_state.store, question)
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()
            st.markdown(answer)
            show_sources(hits)

        st.session_state.history.append(
            {"question": question, "answer": answer, "hits": hits}
        )