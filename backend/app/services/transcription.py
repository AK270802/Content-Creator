from loguru import logger
from app.config import settings


class TranscriptionService:
    def __init__(self) -> None:
        self._model = None
        self.last_language: str | None = None

    def _load_model(self):
        if self._model is None:
            from faster_whisper import WhisperModel
            logger.info(f"Loading Whisper model={settings.whisper_model} device={settings.whisper_device}")
            self._model = WhisperModel(
                settings.whisper_model,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
        return self._model

    def transcribe(self, audio_path: str) -> list[dict]:
        """
        Segments with optional word timings:
          {"start", "end", "text", "words": [{"start", "end", "text"}]}
        Word timings drive word-synced captions and speech-safe cut points.
        """
        model = self._load_model()
        words_on = bool(settings.whisper_word_timestamps)
        segments, info = model.transcribe(audio_path, beam_size=5, word_timestamps=words_on, vad_filter=True)
        self.last_language = info.language
        logger.info(f"Transcribed {audio_path}: detected language={info.language}")
        result = []
        for seg in segments:
            item = {
                # float(): faster-whisper may yield numpy.float64, which psycopg2
                # renders as "np.float64(...)" in SQL and JSON can't serialise.
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": seg.text.strip(),
            }
            if words_on and getattr(seg, "words", None):
                item["words"] = [
                    {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "text": w.word.strip()}
                    for w in seg.words if w.word.strip()
                ]
            result.append(item)
        return result


transcription_service = TranscriptionService()
