import html
import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys

import requests
import speech_recognition as sr
import streamlit as st
import streamlit.components.v1 as components
from streamlit_mic_recorder import mic_recorder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from interview.interview_manager import InterviewManager
from interview.voice_io import VoiceIO


def _initialize_page_state():
    defaults = {
        "interview_manager": None,
        "last_spoken_question": None,
        "last_recording_id": None,
        "improved_answers_path": None,
        "transcription_consent": False,
        "max_questions": 10,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _transcribe_wav(audio_bytes):
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as audio_file:
        audio = recognizer.record(audio_file)

    return recognizer.recognize_google(
        audio,
        language=os.getenv("INTERVIEW_SPEECH_LANGUAGE", "en-US"),
    ).strip()


def _render_question_speech(question, question_number):
    auto_speak = (
        st.session_state.last_spoken_question != question_number
    )
    if auto_speak:
        st.session_state.last_spoken_question = question_number

    question_attribute = html.escape(question, quote=True)
    language_attribute = html.escape(
        os.getenv("INTERVIEW_SPEECH_LANGUAGE", "en-US"),
        quote=True,
    )
    component_html = f"""
    <div id="speech-data"
         data-question="{question_attribute}"
         data-language="{language_attribute}"
         data-auto-speak="{str(auto_speak).lower()}"></div>
    <button id="speak-question" type="button">Speak / replay question</button>
    <span id="speech-status" role="status"></span>
    <script>
      (() => {{
        const data = document.getElementById("speech-data");
        const status = document.getElementById("speech-status");
        const speak = () => {{
          if (!("speechSynthesis" in window)) {{
            status.textContent = "Speech output is not available in this browser.";
            return;
          }}
          window.speechSynthesis.cancel();
          const utterance = new SpeechSynthesisUtterance(data.dataset.question);
          utterance.lang = data.dataset.language;
          utterance.volume = 1;
          utterance.rate = 1;
          utterance.onerror = () => {{
            status.textContent = "Could not play speech. Check browser audio settings.";
          }};
          window.speechSynthesis.speak(utterance);
        }};
        document.getElementById("speak-question").addEventListener("click", speak);
        if (data.dataset.autoSpeak === "true") {{
          speak();
        }}
      }})();
    </script>
    """
    components.html(
        component_html,
        height=48,
        scrolling=False,
    )


def _start_interview():
    try:
        manager = InterviewManager(
            max_questions=st.session_state.max_questions,
            voice_io=None,
        )
        manager.prepare_interview()
    except (ValueError, RuntimeError, requests.RequestException) as error:
        st.error(f"Could not start the interview: {error}")
        return

    st.session_state.interview_manager = manager
    st.session_state.last_spoken_question = None
    st.session_state.last_recording_id = None
    st.session_state.improved_answers_path = None


def _finish_interview(manager):
    try:
        result_path = manager.finish_interview()
    except (OSError, ValueError, RuntimeError) as error:
        st.error(f"Could not save interview results: {error}")
        return

    st.session_state.improved_answers_path = (
        str(result_path) if result_path else None
    )


def _process_recording(manager, audio):
    recording_id = audio.get("id")
    if recording_id == st.session_state.last_recording_id:
        return
    st.session_state.last_recording_id = recording_id

    try:
        transcript = _transcribe_wav(audio["bytes"])
    except sr.UnknownValueError:
        st.warning("I couldn't understand that recording. Please record again.")
        return
    except sr.RequestError as error:
        st.error(f"Speech transcription failed: {error}")
        return
    except (KeyError, OSError, ValueError) as error:
        st.error(f"Could not read the microphone recording: {error}")
        return

    if not transcript:
        st.warning("No speech was transcribed. Please record your answer again.")
        return

    if VoiceIO.is_exit_command(transcript):
        _finish_interview(manager)
        st.rerun()

    answer, _ = VoiceIO.split_next_question_command(transcript)
    if not answer:
        st.warning("Please record an answer before requesting the next question.")
        return

    st.session_state.last_transcript = answer
    try:
        manager.submit_answer(answer)
    except (ValueError, RuntimeError, requests.RequestException) as error:
        st.error(f"Could not process your answer: {error}")
        return

    if manager.state.status == "COMPLETED":
        _finish_interview(manager)

    st.rerun()


def _render_history(manager):
    for record in manager.state.interview_history:
        with st.expander(f"Question {record['question_number']} and your answer"):
            st.markdown(record["question"])
            st.write("Your answer:")
            st.write(record["answer"])


def _render_completed(manager):
    st.success("Interview complete.")
    if st.session_state.improved_answers_path:
        result_path = Path(st.session_state.improved_answers_path)
        st.download_button(
            "Download suggested improved answers",
            data=result_path.read_bytes(),
            file_name=result_path.name,
            mime="text/plain",
        )
    elif not manager.state.interview_history:
        st.info("No answers were submitted, so there are no improved answers.")

    if manager.state.interview_history:
        _render_history(manager)

    if st.button("Start a new interview"):
        st.session_state.interview_manager = None
        st.session_state.last_spoken_question = None
        st.session_state.last_recording_id = None
        st.session_state.improved_answers_path = None
        st.rerun()


def _render_active_interview(manager):
    question_number = manager.state.questions_asked
    st.subheader(f"Question {question_number} of {manager.max_questions}")
    st.markdown(manager.state.current_question)
    _render_question_speech(manager.state.current_question, question_number)

    st.caption(
        "Allow microphone access, record your answer, then stop the recording "
        "to submit it."
    )
    audio = mic_recorder(
        start_prompt="Start recording answer",
        stop_prompt="Stop and submit answer",
        just_once=True,
        use_container_width=True,
        format="wav",
        key=f"answer-recorder-{question_number}",
    )
    if audio:
        with st.spinner("Transcribing and evaluating your answer..."):
            _process_recording(manager, audio)

    if manager.state.interview_history:
        _render_history(manager)

    if st.button("End interview", key=f"end-interview-{question_number}"):
        _finish_interview(manager)
        st.rerun()


def _render_document_controls(ingest_documents):
    if ingest_documents is None:
        return

    with st.sidebar.expander("Document indexing"):
        st.caption("Rebuild the CV and job-description search index.")
        if st.button("Ingest documents"):
            output = io.StringIO()
            try:
                with redirect_stdout(output):
                    ingest_documents()
            except (OSError, ValueError, RuntimeError) as error:
                st.error(f"Document ingestion failed: {error}")
            else:
                st.code(output.getvalue())


def run_app(ingest_documents=None):
    st.set_page_config(
        page_title="AI Interview Practice",
        page_icon="🎙️",
        layout="centered",
    )
    _initialize_page_state()

    st.title("AI Interview Practice")
    st.write(
        "Practice a spoken interview tailored to your CV and the job description."
    )
    _render_document_controls(ingest_documents)

    manager = st.session_state.interview_manager
    if manager is None:
        st.slider(
            "Number of questions",
            min_value=3,
            max_value=20,
            key="max_questions",
        )
        st.checkbox(
            "I consent to sending recorded answers to Google for transcription.",
            key="transcription_consent",
        )
        if st.button(
            "Start interview",
            type="primary",
            disabled=not st.session_state.transcription_consent,
        ):
            with st.spinner("Preparing your personalized interview..."):
                _start_interview()
            st.rerun()
        if not st.session_state.transcription_consent:
            st.info(
                "Grant microphone permission in your browser. Audio is sent "
                "to Google for transcription and is not saved by this app."
            )
        return

    if manager.state.status == "COMPLETED":
        _render_completed(manager)
    else:
        _render_active_interview(manager)
