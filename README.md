# VoxTrace · CompressedAudioForensics

**Detecting AI-cloned voices in compressed, real-world audio such as WhatsApp voice notes, Telegram messages and phone calls.**

VoxTrace is a research prototype: a local web app that takes one audio file, the way a person actually receives it,
and says whether the voice is a real person or an AI voice clone, with a confidence score and charts that explain
the decision. Everything runs on your own computer.

**Contents:** [At a glance](#at-a-glance) · [Why](#why-this-project-exists) · [Results](#results) ·
[How VoxTrace works](#how-voxtrace-works) · [How we got here](#how-we-got-here) ·
[Getting started](#getting-started-windows) · [Using the app](#using-the-app) ·
[Repository layout](#repository-layout) · [Presenting this project](#presenting-this-project) ·
[Data and licences](#data-and-licences) · Full experiment history: [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)

---

## At a glance
- **Problem:** free AI tools can clone a voice from a few seconds of audio, and scammers send these clones as voice
  notes or calls. Most detectors are trained on clean studio audio, but real scam audio arrives heavily compressed.
- **Solution:** VoxTrace, a detector built on Microsoft's WavLM-Base+ speech model, fine-tuned on six datasets
  (about 160,000 clips, 550,259 training examples with compression) and trained on audio compressed the way messaging apps do.
- **Result:** **95.8%** accuracy on 2,000 real-world clips it never saw (In-the-Wild), **99.1%** on 31 AI voice
  tools it never trained on (including ElevenLabs, OpenAI, MiniMax), and it stays accurate at WhatsApp quality.
- **Explainable:** every verdict comes with a timeline, a window-by-window replay and eight charts showing which
  moments, pitches and model layers drove the decision, each with plain-language explanations.
- **How we got there:** 17 logged experiments, including the ideas that failed; see [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md).

## Why this project exists
Online voice scams are growing fast. With a few seconds of someone's voice, free AI tools can clone it, and
fraudsters use these clones to call or send voice notes pretending to be a family member, a boss, a bank officer
or the police, usually asking for money urgently. Human judgement fails against modern clones, and most AI
detectors are trained on clean studio audio, while real scam audio arrives heavily compressed by messaging apps.
This project builds a detector for the audio people *actually* receive: one compressed file, no original to compare.

## Results
Two detectors, selectable in the app, built on the same design:

| Model | Trained on | In-the-Wild (2,000 real-world clips) | 31 unseen AI voice tools | SpoofCeleb evaluation |
|---|---|---|---|---|
| **VoxTrace-Wild** (default, [EXP-011](EXPERIMENT_LOG.md#exp-011)) | 5 datasets + 120,000 in-the-wild celebrity clips (SpoofCeleb), 64/32/16/8 kbps | **95.8%** (EER 3.8%) | **99.1%** (EER 0.7%) | **99.7%** |
| **VoxTrace-Base** ([EXP-010](EXPERIMENT_LOG.md#exp-010)) | 5 datasets incl. 143 modern TTS / cloning systems (MLAAD) | 94.8% (EER 5.0%) | 98.7% (EER 1.3%) | 75.0% |

All test sets were never used for training. The 31 tools include ElevenLabs, OpenAI, MiniMax and Qwen. Both models
passed live tests with real and AI voices shared over WhatsApp. Terms such as EER and "false alarm" are explained in
the [glossary](EXPERIMENT_LOG.md#glossary).

![Real-world benchmark across experiments](mapped_results/journey_in_the_wild.png)

| VoxTrace-Wild, test never trained on | Accuracy | Real voice called AI | AI voice called real | EER |
|---|---|---|---|---|
| In-the-Wild, original / WhatsApp-quality (Opus 16 kbps) | **95.8 / 94.8%** | 5.2 / 7.3% | 3.3 / 3.2% | 3.8 / 4.6% |
| MLAAD: 31 held-out TTS / voice-cloning systems | **99.1%** | 0.3% | 1.5% | 0.7% |
| SpoofCeleb evaluation (9 unseen attack systems) | **99.7%** | 0.2% | 0.5% | 0.2% |
| ASVspoof 2019 LA (unseen attacks), original / Opus 16 kbps | 98.5 / 98.4% | 0.4 / 1.6% | 2.6 / 1.6% | 1.8 / 1.6% |

## How VoxTrace works
```
any audio file ─► FFmpeg decode (16 kHz mono) ─► 4 s windows, 50% overlap
   └─► WavLM-Base+ (CNN front end + 12 transformer layers, top 8 fine-tuned)
         ├─ main branch:    learned weights over all 13 layers ─► attentive stats pooling ─► MLP ─┐
         └─ texture branch: learned weights over layers 0–6    ─► attentive stats pooling ─► MLP ─┴─► summed score
   ─► median over speech windows ─► Platt calibration ─► verdict + timeline + explanation charts
```
- **Windows:** the file is cut into overlapping 4-second windows. The final score is the middle value (median) of
  the windows that contain speech, so one odd moment cannot decide the verdict.
- **WavLM-Base+:** a speech model pretrained by Microsoft on 94,000 hours of audio. Its CNN front end and layers
  1–4 are kept as they are; layers 5–12 were fine-tuned on real and AI speech.
- **Texture branch:** diagnostics showed an earlier model judged only by how *natural* the speech sounded (top
  WavLM layer). The second branch looks only at the low "sound texture" layers, where synthesis artefacts live
  ([EXP-008b](EXPERIMENT_LOG.md#exp-008b) → [EXP-010](EXPERIMENT_LOG.md#exp-010)).
- **VoxTrace-Base ([EXP-010](EXPERIMENT_LOG.md#exp-010)):** 39,472 clips from ASVspoof 5, Fake-or-Real, LibriSeVoc,
  ASVspoof 2019 LA and **MLAAD** (143 modern TTS systems; 31 held out for testing), each with one random
  MP3/Opus/AAC copy at 8–64 kbps.
- **VoxTrace-Wild ([EXP-011](EXPERIMENT_LOG.md#exp-011)):** the same data + 120,000 **SpoofCeleb** clips (real
  celebrity speech from online videos and AI voices built from it), every clip trained original + 64k + 32k, 16k
  for 35% and 8k for 10%: **550,259 examples**, compressed on the fly. The extra in-the-wild real speech removed a
  hidden weakness of VoxTrace-Base (it flagged 46% of real interview-style voices) and improved every real-world test.
- **Source app:** the app's "Where did you receive it?" choice tells VoxTrace which compression to expect; a codec
  and bitrate written in the file itself take priority.
- **Honest testing:** whole TTS systems and attack systems held out; In-the-Wild and ASVspoof 2019 eval never trained on.

![Detection rate per unseen AI voice system](mapped_results/EXP-010_modern_tts/2_unseen_tts_systems.png)

![VoxTrace-Base vs VoxTrace-Wild](mapped_results/EXP-011_spoofceleb_finetune/1_accuracy_all_tests.png)

## How we got here
Full write-ups for every experiment are in [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) (start with its
[summary table](EXPERIMENT_LOG.md#summary-of-all-experiments)); graphs for each are in [`mapped_results/`](mapped_results/).

**Ideas that failed**
- **[EXP-001](EXPERIMENT_LOG.md#exp-001)/[002](EXPERIMENT_LOG.md#exp-002) · Δ-Net (original hypothesis).** Re-degrade the received file (μ-law) and measure how the voice
  representation shifts. Pre-registered pilot: the shift (AUC 0.91–0.95) was *weaker* than the plain embedding
  (0.97–0.98) and partly a loudness cue. Rejected and kept as a documented negative result.
- **[EXP-009a](EXPERIMENT_LOG.md#exp-009a)/[b](EXPERIMENT_LOG.md#exp-009b) · Spectrogram "fingerprint" images + CNN.** Mel, fine-spectrum and phase pictures with ResNet-18:
  91–93% vs 98–99% for WavLM. Phase information does not survive compression (stability 0.08); keeping only
  compression-stable features dropped the CNN to 85–87%, and fusing it with WavLM was significantly worse in all
  9 conditions (McNemar p < 0.001). Image route closed.

**Lab successes that failed in real life**
- **[EXP-003](EXPERIMENT_LOG.md#exp-003) → [006](EXPERIMENT_LOG.md#exp-006) · Frozen WavLM + bitrate-aware calibration (method F).** The official RawNet2 baseline lost
  15 points of accuracy at 8 kbps. A frozen WavLM front end with a linear probe reached EER 1–2% at every bitrate;
  per-bitrate calibration chosen from the app's "source app" dropdown and RawBoost augmentation gave
  **98–99% down to 16 kbps and 95% at 8 kbps**, including Opus (WhatsApp) and AAC it never saw, robust to
  re-compression (forwarded voice notes). Built into a web app.
- **[EXP-007](EXPERIMENT_LOG.md#exp-007) · Reality check.** A live recording of a real voice was called AI. On In-the-Wild, method F called
  **83.8% of real voices AI**. Cause: all "real" training speech came from one studio corpus (VCTK), so any other
  microphone or room looked "not real". Lesson: lab accuracy on one corpus says nothing about real life.
- **[EXP-008](EXPERIMENT_LOG.md#exp-008)/[008b](EXPERIMENT_LOG.md#exp-008b) · Fine-tuning on diverse real speech.** Partially fine-tuned WavLM on ASVspoof 5, Fake-or-Real,
  LibriSeVoc and ASVspoof 2019, balanced inside every dataset. False alarms fell 83.8% → 2.1% and accuracy rose to
  84.5%, and the live test on a real voice passed. But **every clip from a modern online voice-cloning tool scored
  "100% human"**. New per-file diagnostics (removing frequency bands / WavLM layers and measuring the score change)
  showed why: the decision came almost only from WavLM's top layer, which judges naturalness, and the training
  fakes were all older-generation TTS.

**What worked**
- **[EXP-010](EXPERIMENT_LOG.md#exp-010) · VoxTrace-Base.** Modern TTS fakes (MLAAD), a texture branch on the low layers and more fine-tuned
  layers: In-the-Wild 84.5% → 94.6%, 98.5% on 31 unseen TTS systems, and the first model to pass the live test.
- **[EXP-010b](EXPERIMENT_LOG.md#exp-010b) · Standby for re-compressed audio (not deployed).** A copy of EXP-010 topped up on audio compressed
  twice: fewer false alarms on forwarded audio, but more missed fakes and a lower lab score, so it was kept aside.
- **[EXP-011](EXPERIMENT_LOG.md#exp-011) · VoxTrace-Wild.** Tested EXP-010 on SpoofCeleb: it caught 98.8% of the fakes but flagged 46% of the
  real celebrity voices. Retraining the same design on EXP-010's data + 120,000 SpoofCeleb clips with a stronger
  compression schedule fixed that (0.2%) and improved In-the-Wild (EER 5.0 → 3.8%) and unseen-TTS results.

---

## Getting started (Windows)
You only need the two trained models from the GitHub release to run VoxTrace. **No datasets, no training, and none
of the archived experiments are needed.**

**You need**
- Windows 10 or 11, about **8 GB of free disk space** and an internet connection for setup and the first start.
- An **NVIDIA graphics card** is recommended (developed on an RTX 5050 laptop GPU, 8 GB). Without one the app runs on
  the processor, just more slowly.
- Git (optional: you can download the code as a ZIP instead).

> **Older GPU or no NVIDIA GPU?** Follow [`docs/SETUP_RUN_ONLY.txt`](docs/SETUP_RUN_ONLY.txt) instead of `setup.bat`:
> it installs only what is needed to run the app (PyTorch 2.7.1 for CUDA 11.8, or the CPU build).

### Step 1 · Get the code
Either clone it:
```bash
git clone https://github.com/sirikumar9106/CompressedAudioForensics.git
```
or, on the GitHub page, click **Code → Download ZIP** and extract it. You now have a folder called
`CompressedAudioForensics` (it may be `CompressedAudioForensics-main` if you used the ZIP). Everything below happens
inside that folder.

### Step 2 · One-time setup
Double-click **`setup.bat`** in the project folder. It:
- finds or installs Python 3.10–3.14 and creates a private environment in `.venv\` (your other Python installs are not touched),
- installs PyTorch with CUDA support and everything in `requirements.txt`,
- installs FFmpeg (used to read voice notes and videos),
- checks the graphics card and writes a log to `setup_log.txt`.

It downloads a few gigabytes, so it can take 10–30 minutes. Wait until the window says *Setup finished*.

### Step 3 · Download the two models
Open release **[v1.0 – VoxTrace models](https://github.com/sirikumar9106/CompressedAudioForensics/releases/tag/v1.0)**
and download both files under *Assets*:

| Model | File (do not rename) | Size |
|---|---|---|
| **VoxTrace-Wild** (default) | [exp010_sc_wavlm_ft.pt](https://github.com/sirikumar9106/CompressedAudioForensics/releases/download/v1.0/exp010_sc_wavlm_ft.pt) | 381 MB |
| **VoxTrace-Base** | [exp010_wavlm_ft.pt](https://github.com/sirikumar9106/CompressedAudioForensics/releases/download/v1.0/exp010_wavlm_ft.pt) | 381 MB |

### Step 4 · Put the models in the `models` folder
Create a folder called **`models`** in the project folder, next to `run_app.bat` (the app also creates it the first
time it starts), and move both files into it:
```
CompressedAudioForensics/
├── models/
│   ├── exp010_sc_wavlm_ft.pt     ← VoxTrace-Wild
│   └── exp010_wavlm_ft.pt        ← VoxTrace-Base
├── run_app.bat
├── setup.bat
└── ...
```
The `models` folder is not part of the repository (model files are too large for Git), which is why you add it yourself.
The app loads whichever of the two files it finds; one is enough.

### Step 5 · Run the app
Double-click **`run_app.bat`**. A black window opens and your browser goes to **http://127.0.0.1:7860**.
- The **first start** also downloads Microsoft's base WavLM-Base+ model (about 380 MB) from Hugging Face; later
  starts are offline.
- Loading the models takes up to a minute. The window shows `[loaded] VoxTrace-Wild`, `[loaded] VoxTrace-Base` and
  `Application startup complete` when it is ready; refresh the browser page if it opened too early.
- **Keep the black window open** while you use the app. Close it to stop the app.

That is all: `run_app.bat` is the only file you need to run from now on.

### Troubleshooting
| What you see | What to do |
|---|---|
| The browser says the page cannot be reached | The models are still loading: wait for `Application startup complete`, then refresh. |
| "Detector offline" or no models under *Detection model* | The two `.pt` files are not in `models\` (check the names and the folder location), or the black window was closed. |
| `No VoxTrace model found in models\` in the black window | Same as above: put the downloaded files in `models\` and start `run_app.bat` again. |
| `ffmpeg` not found / a file cannot be read | Run `setup.bat` again, or install FFmpeg with `winget install Gyan.FFmpeg`, then restart `run_app.bat`. |
| The app is slow | It is running on the processor; an NVIDIA GPU with an up-to-date driver (570 or newer) makes it much faster. Check `setup_log.txt` for `avail True`. |

### Other systems (macOS / Linux, manual)
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio            # or the CUDA build from https://pytorch.org
pip install -r requirements.txt
# install FFmpeg with your package manager, put the two .pt files in models/, then:
python -m uvicorn src.app.server:app --host 127.0.0.1 --port 7860
```
Then open http://127.0.0.1:7860.

## Using the app
1. **Opening animation.** Golden wires form the VoxTrace logo (click to skip).
2. **Home.** One card:
   - **Drop your audio** or click to browse: voice notes, recordings or videos, up to 10 minutes. A play button lets
     you listen before checking.
   - **Detection model:** **VoxTrace-Wild** (default, best for real-world audio) or **VoxTrace-Base**.
   - **Where did you receive it?** WhatsApp, Telegram, Signal, Messenger, Instagram, phone call, e-mail and others,
     or *I don't know*. This tells VoxTrace which compression to expect.
   - **Check authenticity.**
3. **Authenticating.** The page blurs and a card ticks through the steps: decoding, cutting into windows,
   listening with the chosen model, adjusting for the source, forming the verdict.
4. **Result.** The percentage (human or AI-generated), the verdict, a real-to-AI scale, the model, source, audio
   quality and length, and advice when the voice looks fake. A third verdict, *mostly human but one stretch looks AI*,
   flags possible edited clips.
5. **Check the details.** A *window replay* of every 4-second window, then eight charts: confidence over time,
   spectrogram, which frequencies when, frequency bands overall, model layers, where the model listens, tone colour
   of the file and acoustic measurements. **Hover** any point for a short explanation; **click** a chart and it flips
   open into its own page with summary numbers and detailed written explanations for that file.
6. **Back** (top right) steps back one page and flips a chart page shut; **New check** returns to the home card
   with the audio cleared.

Audio is analysed in memory on your computer and deleted straight away; nothing is uploaded anywhere. Results are
probabilistic and are not legal evidence.

## Repository layout
```
run_app.bat        start the web app (the only file needed to use VoxTrace)
setup.bat          one-time setup
models/            put the two release files here (not in Git)
src/app/           web app: server.py (API), diagnostics.py (explanation data), static/index.html (built UI)
frontend/          source of the web interface (React + Vite); only needed to change the UI
src/models/        VoxTrace detector (WavLM + main and texture branch), RawNet2, Δ-Net
src/data/          audio loading, FFmpeg codec simulation, manifests
src/evaluation/    EER / AUC / bootstrap CI, Platt calibration
experiments/       one Python script per experiment
train_voxtrace_base.bat, train_voxtrace_wild.bat   retrain the two models (needs the datasets)
archived_experiments/  launchers for every earlier experiment
tools/             environment setup, dataset downloads, disk cleanup
mapped_results/    graphs per experiment (EXP-001 … EXP-011)
EXPERIMENT_LOG.md  every experiment: goal, data, results, decision
```

**Changing the interface (optional).** Install Node.js, then in `frontend/` run `npm install` and `npm run build`.
The build writes a single self-contained `src/app/static/index.html`, which the server uses.

**Retraining (optional, not needed to use the app).** Fetch the datasets with `tools/download_datasets.bat` and
`tools/download_mlaad.bat` (Hugging Face datasets need an `HF_TOKEN` with their terms accepted; links in
`requirements.txt`), then run `train_voxtrace_base.bat` or `train_voxtrace_wild.bat`. Training details:
[EXP-010](EXPERIMENT_LOG.md#exp-010) and [EXP-011](EXPERIMENT_LOG.md#exp-011). Earlier experiments can be re-run from
`archived_experiments/` or with `python experiments/<script>.py`.

## Presenting this project
A suggested slide order, with where to find each part:

| # | Slide | Source |
|---|---|---|
| 1 | Title: VoxTrace, detecting AI-cloned voices in compressed real-world audio | this README |
| 2 | The problem: voice-clone scams; detectors fail on compressed audio | [Why this project exists](#why-this-project-exists) |
| 3 | Goal and approach in one picture | [How VoxTrace works](#how-voxtrace-works) (pipeline diagram) |
| 4 | Data: six datasets, 31 AI tools and whole datasets kept out for honest testing | [How VoxTrace works](#how-voxtrace-works), [EXP-010](EXPERIMENT_LOG.md#exp-010), [EXP-011](EXPERIMENT_LOG.md#exp-011) |
| 5 | The journey: ideas that failed and why | [How we got here](#how-we-got-here), `mapped_results/journey_in_the_wild.png` |
| 6 | The turning point: lab success, real-world failure (83.8% false alarms) | [EXP-007](EXPERIMENT_LOG.md#exp-007) |
| 7 | Explainability found the cause: the model only judged naturalness | [EXP-008b](EXPERIMENT_LOG.md#exp-008b) |
| 8 | The fix: modern fakes + texture branch, then in-the-wild data | [EXP-010](EXPERIMENT_LOG.md#exp-010), [EXP-011](EXPERIMENT_LOG.md#exp-011) |
| 9 | Results tables and graphs | [Results](#results), `mapped_results/EXP-011_spoofceleb_finetune/` |
| 10 | Live demo of the app | [Using the app](#using-the-app) |
| 11 | Limitations and future work | [Limitations](EXPERIMENT_LOG.md#limitations-and-open-questions) |

## Data and licences
ASVspoof 2019/5, Fake-or-Real, LibriSeVoc, In-the-Wild, MLAAD (CC BY-NC 4.0) and SpoofCeleb (CC BY 4.0) are
distributed by their authors under their own licences and are not redistributed here. Research use only.
