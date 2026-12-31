# VoxDesk — a voice and handwriting demo

VoxDesk lets a customer start an order inquiry by speaking, supply an order number by drawing digits, then change the delivery day by voice. It uses fictional orders 4821 and 7352. In local mode both trained models run on your computer. In the hosted demo Vercel processes requests. No API key or GPU is needed.

## Vercel deployment

The Vercel project uses the **Other** preset, the static directory and three Python functions in api/. The build downloads and verifies [Whisper tiny.en Q5_1](https://huggingface.co/ggerganov/whisper.cpp) and [Silero VAD](https://huggingface.co/ggml-org/whisper-vad) weights via prepare-models.mjs. The hosted app uses pywhispercpp for transcription. Audio is converted to mono 16 kHz PCM by the browser. The NumPy CNN uses the same exported weights as the local PyTorch model and scored 9,870/10,000 on the MNIST test set. After local retraining run python export_cnn.py to refresh models/digits.npz.

The browser sends the current tab’s conversation with each chat request so a new function instance can continue the same demo. Reset clears it. Use fictional details only. The hosted version has a 100-turn limit and uses no database. Browser voices may use an external service.

## First run locally

Use Python 3.12, a recent Chrome or Edge browser and a working internet connection for setup. Extract the ZIP and open a terminal in the folder containing server.py. Create a virtual environment.

    python -m venv .venv

Activate it using `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` in macOS/Linux. On Windows or Linux with an x86-64 CPU, install the smaller CPU build first. Skip this command on macOS.

    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

Then install the remaining dependencies, download and verify Whisper (~75 MB), and start the local app.

    python -m pip install -r requirements-local.txt
    python setup_voice.py
    python -m uvicorn server:app --host 127.0.0.1 --port 8000

Open **http://127.0.0.1:8000**. Keep the terminal running. Press Ctrl+C to stop. On later runs, activate the environment and run only the uvicorn command. The model is loaded on the first audio request, so run the sample before presenting.

- If microphone access fails, use **Try sample** or type. The sample is synthetic speech made with eSpeak NG and goes through the real transcription pipeline.
- If the model download fails, rerun setup_voice.py. Text and drawing work without the Whisper weights.
- If spoken replies are silent, check the system voice list and browser sound settings. Browser speech synthesis may use an online service.
- The webpage needs the backend. Opening index.html directly will not work.

## 60-second demo

1. Click **Start speaking** and say “Can you help me track my order?” Pause for automatic submission or click **Stop recording**. Alternatively click **Try sample**.
2. Draw 4, 8, 2 and 1 on the pad one at a time. Click **Add digit** after each correct prediction. Use **Clear drawing** to retry or **Undo** to remove the last digit. Click **Send ID**. You can also type 4821.
3. Say “Reschedule it”, then “Friday”, using a new recording for each turn. Notice how the app remembers the order. Say “Yes” to confirm.
4. Ask “Where is it?” The reply should now mention Friday. Reset the demo and try “Reschedule 4821 for Friday” followed by “No”. The original delivery window should remain.

## How it works

| File | Responsibility |
| --- | --- |
| static/ui.js | MediaRecorder captures up to 15 seconds. RMS energy controls the waveform and stops after a 1.4 second pause. The browser can speak replies. |
| server.py | FastAPI receives the recording, decodes mono audio at 16 kHz, runs Silero voice activity detection and transcribes English speech with faster-whisper tiny.en on CPU using INT8. |
| dialogue.py | Binary TF-IDF and cosine similarity match a small set of examples. A state machine handles slots, confirmation, corrections and cancellation. SQLite holds each demo session’s state. |
| train.py, digits.pt | A PyTorch CNN classifies one drawn digit at a time. The server crops the ink, scales its longest edge to 20 pixels and centers its mass in 28 × 28 pixels. The browser displays the top softmax score for review. |
| test_voxdesk.py | FastAPI tests for speech, silence, handwriting, confirmation, cancellation, unknown orders and session isolation. |

The models meet in the dialogue state. A recognized transcript and a confirmed handwritten ID both become text inputs to the same conversation. This is turn-based and uses template replies. No real order is changed.

## Reproduce and evaluate

Run `python -m unittest -v` after voice setup. The two audio tests skip when the model files are missing. Visit /docs on the running server to try the API.

The included CNN was trained with seed 42, four epochs of Adam and 60,000 training images. It has two convolution, ReLU and pooling stages, then a 64-unit hidden layer with dropout and ten output logits. Run `python train.py` to download the checksum-verified MNIST archive and replace digits.pt and metrics.json. Restart the app to load the new weights.

The included model got **9,870 of 10,000** test digits right (98.70%). In metrics.json rows represent true digits and columns represent predictions. For example, 9 images of 7 were read as 2. The softmax score is not calibrated. Real canvas strokes differ from MNIST. Evaluate full four-digit IDs on new writers before claiming an order-level accuracy.

## Interview notes

- **Why VAD and a pause detector?** The client uses a cheap volume threshold to end a turn. The server uses a learned speech detector to filter silence before Whisper. Background noise and very quiet voices can still confuse the threshold.
- **How fast is it?** Session details show VAD and transcription time, excluding model loading, audio decoding, upload, dialogue and speech synthesis. A better end-to-end measurement is the interval from the last spoken word to the first audible reply.
- **How would you evaluate ASR?** Collect consented examples across accents and noise conditions. Compute word error rate as substitutions plus insertions plus deletions divided by reference word count. Track exact order-number matches and task completion separately. The included sample is a smoke test.
- **What are the limits?** English only, constrained intents, one drawn digit at a time and simple weekday labels. There is no authentication, real scheduling, call transfer or production abuse protection. Use localhost for development. Audio and drawings are processed without app-level archival. SQLite stores mock order state by random session ID. Reset starts a new session. Delete demo.sqlite3 while stopped to clear all local sessions.

## Sources

[MNIST archive](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) · [Whisper tiny.en weights](https://huggingface.co/Systran/faster-whisper-tiny.en) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [Silero VAD](https://github.com/snakers4/silero-vad)

## Local Docker option

The Docker image installs CPU PyTorch and downloads the verified Whisper weights during the build. It runs as an unprivileged user and serves the UI and API together. GET /health checks model availability. Use one replica and HTTPS for microphone support. To run the same container locally, use:

    docker build -t voxdesk-ai .
    docker run --rm -p 127.0.0.1:8080:8080 voxdesk-ai

Open http://localhost:8080. Container requests send audio and drawings to the app server. Use only sample data. The app keeps up to 1,000 mock sessions on ephemeral storage and serializes speech inference. It returns HTTP 429 if another recording is in progress. The public demo has no accounts, real customer records or courier integration.
