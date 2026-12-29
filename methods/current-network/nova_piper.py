"""Generate additional English training fixtures locally with Piper LibriTTS-R medium."""
import random
import tempfile
from pathlib import Path
import wave

from piper import PiperVoice, SynthesisConfig


def main():
    directory = Path(tempfile.gettempdir()) / "NovaV4"
    voice = PiperVoice.load(directory / "libri.onnx")
    rng = random.Random(64)
    phrases = ["Hey Nova", "Hey, Nova", "Hey Nova!", "Hey", "Nova", "Hey Nora",
               "Hey Nola", "Hey Noah", "Hey there", "OK Nova", "Hello", "Hey Google",
               "increase gain", "decrease depth", "freeze", "no", "Hey doctor", "over"]
    for i, speaker in enumerate(rng.sample(range(904), 340)):
        group = "Piper" if i < 300 else "Holdout"
        for index in (rng.choice([0, 0, 2, 1]), rng.randrange(3, len(phrases))):
            path = directory / f"{group}-{index}-{speaker}.wav"
            cfg = SynthesisConfig(speaker_id=speaker, length_scale=rng.uniform(.85, 1.18))
            with wave.open(str(path), "wb") as file:
                voice.synthesize_wav(phrases[index], file, syn_config=cfg)
        if i % 50 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    main()
