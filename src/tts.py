"""
Text-to-Speech for manuscript answers.
Uses gTTS; supports Hindi, Marathi, English output.
"""

import argparse
import logging
import sys
from pathlib import Path

log = logging.getLogger(__name__)

_LANG_CODES = {
    "english": "en",
    "hindi":   "hi",
    "marathi": "mr",
    "sanskrit": "hi",   # gTTS has no Sanskrit; Hindi TLD is the closest approximation
}


def text_to_speech(text: str, output_path: str, lang: str = "english") -> str:
    try:
        from gtts import gTTS
    except ImportError:
        raise ImportError("gTTS not installed. Run: pip install gtts")

    lang_code = _LANG_CODES.get(lang.lower(), "en")
    tts = gTTS(text=text, lang=lang_code, slow=False)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tts.save(output_path)
    log.info("Audio saved: %s", output_path)
    return output_path


def generate_response_audio(
    answer: str,
    response_index: int = 1,
    lang: str = "english",
    audio_dir: str = "output/audio",
) -> str:
    filename = f"response_{response_index}.mp3"
    out_path = str(Path(audio_dir) / filename)
    return text_to_speech(answer, out_path, lang=lang)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.path.insert(0, str(Path(__file__).parent.parent))

    parser = argparse.ArgumentParser(description="Convert text to speech")
    parser.add_argument("text", help="Text to convert")
    parser.add_argument("--output", default="output/audio/response_1.mp3")
    parser.add_argument("--lang", default="english", choices=list(_LANG_CODES.keys()))
    args = parser.parse_args()

    text_to_speech(args.text, args.output, args.lang)
