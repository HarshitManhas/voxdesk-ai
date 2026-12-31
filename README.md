# VoxDesk
Run python -m http.server 8000 --bind 127.0.0.1 in this folder and open http://127.0.0.1:8000 in Chrome. Allow microphone access. Browser speech services may need internet. Type if unavailable.

## Interview walkthrough
Say “Track my order”. Draw 4821 one digit at a time, checking each prediction before adding it. If recognition fails, type 4821. Say “Reschedule it”, “tomorrow”, then “yes”. Ask “Where is it?” to verify the change. Reset restores the two fictional records.

## Architecture
Browser Web Speech API handles speech recognition and synthesis. agent.js compares binary TF-IDF vectors by cosine similarity against example phrases. A state machine remembers the order and proposed day, requires confirmation and handles cancellation. Logic time excludes speech processing. No external logistics integration.

train.py fits multiclass logistic regression on 8×8 grayscale digits and exports coefficients for local inference in ui.js. Reproduce with pip install scikit-learn==1.8.0 and python train.py. Stratified 80/20 split, seed 42, 344/360 correct. This measures individual dataset digits only. Canvas strokes have different shapes and centering. A simulated straight 1 was classified as 4. Collect labeled canvas samples from new writers to measure full ID accuracy.

## Questions to prepare
Why use a small classifier? Ten classes and 64 features allow direct browser inference. Compare with a CNN on new writers before claiming an improvement.
How would you evaluate voice? Record consented test utterances across accents and noise levels. Measure word error rate, exact order ID accuracy, task completion and end-of-speech to first audio latency.
How would you deploy? Add identity verification, persistent orders, calendar validation and a verified handoff path. Evaluate streaming ASR and interruption handling.
