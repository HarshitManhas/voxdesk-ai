"""Download verified tiny.en weights once to run offline."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

DEST = Path(__file__).resolve().parent / 'speech-model'
BASE = 'https://huggingface.co/Systran/faster-whisper-tiny.en/resolve/main/'
FILES = {
    "config.json": "14b1b421a90349bc551b881461426b561a874049cb9e4c4864f2ca384f6a7cc5",
    "tokenizer.json": "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df",
    "vocabulary.txt": "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf",
    "model.bin": "1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a",
}

if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    for name, checksum in FILES.items():
        path = DEST / name
        if path.exists() and sha256(path.read_bytes()).hexdigest() == checksum:
            continue
        print("Downloading", name)
        temp = path.with_suffix(".part")
        urlretrieve(BASE + name, temp)
        if sha256(temp.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Unexpected contents for {name}")
        temp.replace(path)
    print("Whisper ready")
