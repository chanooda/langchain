import os

from pydub import AudioSegment
import streamlit as st
import subprocess
import math
import glob
import openai
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import PromptTemplate
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenRouter(
    temperature=0.1,
    model="openai/gpt-4o-mini",
    streaming=True,
)

first_summary_prompt = PromptTemplate.from_template("""
    Please summarize the provided content.
    {text}
""")

refine_prompt = PromptTemplate.from_template("""
    Your job is to produce a final summary.
    We have provided an existing summary up to a certain point:
    ------------
    {existing_summary}
    ------------
    We have the opportunity to refine the existing summary (only if needed)
    with some more context below.
    ------------
    {context}
    ------------
    Given the new context, refine the original summary.
    If the context isn't useful, RETURN the original summary.
""")


@st.cache_data()
def videoToAudio(video_url, audio_url):
    command = ["ffmpeg", "-i", video_url, "-vn", audio_url]
    subprocess.run(command)


@st.cache_data()
def chunkAudio(audio_url, chunk_size, chunk_url):
    audio = AudioSegment.from_mp3(audio_url)
    chunk_len = chunk_size * 60 * 1000

    for i in range(math.ceil(len(audio) / chunk_len)):
        chunk = audio[i * chunk_len : (i + 1) * chunk_len]
        chunk.export(f"{chunk_url}/audio_chunk_{i}.mp3")


@st.cache_data()
def transcript_audio(audio_url, destination):
    audios = sorted(glob.glob(f"{audio_url}/*.mp3"))
    script_text = ""
    for audio in audios:
        with open(audio, "rb") as upload_file:
            script = openai.audio.transcriptions.create(
                model="gpt-transcribe", file=upload_file
            )
            script_text += script.text
    with open(destination, "w") as file:
        file.write(script_text)


@st.cache_data(show_spinner=False)
def summarize(transcript_path):
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=800, chunk_overlap=50
    )
    loader = TextLoader(file_path=transcript_path)
    docs = loader.load_and_split(text_splitter=splitter)

    first_summary_chain = first_summary_prompt | llm | StrOutputParser()
    summary = first_summary_chain.invoke({"text": docs[0].page_content})

    final_summary_chain = refine_prompt | llm | StrOutputParser()
    with st.status("요약중...") as status:
        for i, doc in enumerate(docs[1:]):
            status.update(label=f"요약중 {i+1}/{len(docs)-1}")
            summary = final_summary_chain.invoke(
                {
                    "existing_summary": summary,
                    "context": doc.page_content,
                }
            )
        status.update(label="요약 완료", state="complete", expanded=False)
    return summary


st.set_page_config(
    page_title="QuizGPT",
)

st.title("MeetingGPT")

st.markdown("""
    영상을 업로드하고 정보를 탐색하세요.
""")

video = st.file_uploader(
    type=["mp4"],
    label="영상을 업로드하세요.",
)

if video:
    video_content = video.read()
    video_name = video.name
    video_folder_path = f"./.cache/meeting/{video.name.replace(".mp4","")}"
    os.makedirs(video_folder_path, exist_ok=True)
    os.makedirs(f"{video_folder_path}/chunks", exist_ok=True)

    video_path = f"{video_folder_path}/{video_name}"
    audio_path = video_path.replace("mp4", "mp3")
    chunk_path = f"{video_folder_path}/chunks"
    transcript_path = video_path.replace("mp4", "txt")

    chunk_size = 5

    with open(video_path, "wb") as f:
        with st.status("Video 업로드") as status:
            f.write(video_content)

            status.update(label="Audio로 변환")
            videoToAudio(video_path, audio_path)
            status.update(label="Audio 분할")
            chunkAudio(audio_path, chunk_size, chunk_path)
            status.update(label="transcript")
            transcript_audio(chunk_path, transcript_path)

    transcript_tab, summary_tab, qna_tab = st.tabs(["Transcript", "Summary", "Q&A"])

    with transcript_tab:
        with open(transcript_path, "r") as file:
            st.write(file.read())
    with summary_tab:
        start = st.button("요약하기")

        if start:
            summary = summarize(transcript_path)
            st.write(summary)

    with qna_tab:
        pass
