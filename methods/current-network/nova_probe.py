"""Fresh validation and evaluation speakers, disjoint from all previous Piper sets."""
from pathlib import Path
import random
import tempfile
import wave
from piper_tts import PiperVoice, SynthesisConfig


def main():
    source = Path(tempfile.gettempdir()) / "NovaV4"
    out = source / "probe41"
    out.mkdir(exist_ok=True)
    used = {int(p.stem.split("-")[-1]) for prefix in ("Piper","Holdout","Calibration")
            for p in source.glob(prefix + "-*.wav")}
    available = sorted(set(range(904))-used)
    rng = random.Random(410)
    synth = PiperVoice.load(source / "libri.onnx")
    negative = ["Hey Nora", "Hey Nola", "Hey Nina", "Hey Soda", "Hi Nova", "OK Nova", "Hey",
                "Nova", "Super Nova", "Hey Noah", "Hey Sara", "Hey doctor", "Never", "Hello",
                "Hey there", "No, wait", "Play it over", "Hey Google", "Increase gain", "Freeze"]
    for i, speaker in enumerate(rng.sample(available, 160)):
        split = "valid" if i < 60 else "test"
        for label, phrase in enumerate([negative[i%len(negative)], ["Hey Nova","Hey, Nova","Hey Nova!"][i%3]]):
            cfg = SynthesisConfig(speaker_id=speaker, length_scale=rng.uniform(.85,1.22))
            path = out / f"{split}-{speaker}-{label}.wav"
            if not path.exists():
                with wave.open(str(path), "wb") as file:
                    synth.synthesize_wav(phrase, file, syn_config=cfg)
        if i%40 == 0:
            print(i, flush=True)


if __name__ == "__main__":
    main()
