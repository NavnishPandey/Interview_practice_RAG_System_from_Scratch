import os
import re


class VoiceIOError(RuntimeError):
    pass


class UnrecognizedSpeech(VoiceIOError):
    pass


class SpeechTimeout(VoiceIOError):
    pass


class VoiceIO:
    EXIT_COMMANDS = {
        "end interview",
        "stop interview",
        "quit",
        "quit interview",
    }
    NEXT_QUESTION_PATTERN = re.compile(
        r"(?:^|,\s*)next\s+question[.!?]*$",
        re.IGNORECASE,
    )

    def __init__(self):
        try:
            import speech_recognition as sr
            if os.name == "nt":
                import win32com.client
            else:
                import pyttsx3
        except ImportError as error:
            raise VoiceIOError(
                "Voice mode dependencies are missing. Install them with "
                "'pip install -r requirements-voice.txt'."
            ) from error

        self._sr = sr
        self._recognizer = sr.Recognizer()
        self._recognizer.pause_threshold = 2.5
        self._use_sapi = os.name == "nt"
        if self._use_sapi:
            self._speech_engine = win32com.client.Dispatch("SAPI.SpVoice")
            voices = self._speech_engine.GetVoices()
            if voices.Count == 0:
                raise VoiceIOError(
                    "No system text-to-speech voices are installed."
                )
            self._speech_engine.Voice = voices.Item(0)
            self._speech_engine.Volume = 100
            self._speech_engine.Rate = 0
        else:
            self._speech_engine = pyttsx3.init()
            voices = self._speech_engine.getProperty("voices") or []
            if not voices:
                raise VoiceIOError(
                    "No system text-to-speech voices are installed."
                )
            self._speech_engine.setProperty("voice", voices[0].id)
            self._speech_engine.setProperty("volume", 1.0)

        self._language = os.getenv("INTERVIEW_SPEECH_LANGUAGE", "en-US")
        self._microphone_calibrated = False

    @staticmethod
    def is_exit_command(transcript):
        normalized = transcript.casefold().strip().rstrip(".!?")
        return normalized in VoiceIO.EXIT_COMMANDS

    @staticmethod
    def split_next_question_command(transcript):
        transcript = transcript.strip()
        match = VoiceIO.NEXT_QUESTION_PATTERN.search(transcript)
        if not match:
            return transcript, False

        answer = transcript[:match.start()].strip(" ,.!?")
        return answer, True

    @staticmethod
    def confirm_cloud_transcription():
        print(
            "\nVoice answers are transcribed by Google's online speech "
            "recognition service. Your recorded speech is sent to Google "
            "for transcription; audio is not saved by this application."
        )
        response = input("Continue with voice interview? [y/N]: ")
        return response.strip().casefold() in {"y", "yes"}

    def speak(self, text):
        if not text or not text.strip():
            return

        if self._use_sapi:
            self._speech_engine.Speak(text)
            return

        self._speech_engine.say(text)
        self._speech_engine.runAndWait()

    def calibrate_microphone(self):
        if self._microphone_calibrated:
            return

        try:
            with self._sr.Microphone() as microphone:
                self._recognizer.adjust_for_ambient_noise(
                    microphone,
                    duration=0.5,
                )
        except OSError as error:
            raise VoiceIOError(
                "The microphone could not be opened. Check its connection, "
                "permissions, and Windows input-device settings."
            ) from error

        self._recognizer.dynamic_energy_threshold = False
        self._microphone_calibrated = True

    def listen_for_answer(self, timeout=8):
        self.calibrate_microphone()

        try:
            with self._sr.Microphone() as microphone:
                audio = self._recognizer.listen(
                    microphone,
                    timeout=timeout,
                    phrase_time_limit=180,
                )
        except self._sr.WaitTimeoutError as error:
            raise SpeechTimeout(
                "No speech was detected before the listening timeout."
            ) from error
        except OSError as error:
            raise VoiceIOError(
                "The microphone could not be opened. Check its connection, "
                "permissions, and Windows input-device settings."
            ) from error

        try:
            transcript = self._recognizer.recognize_google(
                audio,
                language=self._language,
            )
        except self._sr.UnknownValueError as error:
            raise UnrecognizedSpeech(
                "Speech was detected but could not be understood."
            ) from error
        except self._sr.RequestError as error:
            raise VoiceIOError(
                f"Google speech recognition request failed: {error}"
            ) from error

        transcript = transcript.strip()
        if not transcript:
            raise UnrecognizedSpeech("No words were recognized.")

        return transcript
