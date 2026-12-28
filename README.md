# Hindi Speech-to-Text: Fine-Tuning Whisper-Small with LoRA

Fine-tuning `openai/whisper-small` for Hindi ASR on 10,000 clips (~15.6 hours) of `ai4bharat/Kathbath` using LoRA, evaluated strictly out-of-distribution on the unseen `google/fleurs` Hindi test set.

### Deliverables & Quick Links
| Artifact | Link |
| :--- | :--- |
| **Live Demo & Walkthrough Video (Loom)** | [Watch Walkthrough on Loom](https://www.loom.com/share/8a0d2121530c49af9121bd6853a3ee50) |
| **Trained LoRA Adapter (Hugging Face)** | [`Shreyansh122/whisper-hi-lora`](https://huggingface.co/Shreyansh122/whisper-hi-lora) (14.2 MB) |
| **Training & Evaluation Notebook (Kaggle)** | [`shreyansh095/hindi-stt-whisper-lora`](https://www.kaggle.com/code/shreyansh095/hindi-stt-whisper-lora) |

---

## Results Summary

Evaluated on the unseen `google/fleurs` Hindi test set (`hi_in`, 417 clips, 1.33 hrs) using Devanagari-safe Unicode NFC text normalization:

| Model / Stage | Training Data | Kathbath Valid (n=300) | FLEURS OOD Test (n=417) | Relative Gain vs. Base (FLEURS) |
| :--- | :--- | :---: | :---: | :---: |
| **Base `openai/whisper-small`** | Zero-shot | — | **66.37% WER** / **33.62% CER** | Baseline |
| **Diagnostic Run (LoRA)** | 500 clips (200 steps, `lr=1e-3`) | 43.95% WER / 15.29% CER | 45.43% WER / 19.17% CER | −31.6% WER / −43.0% CER |
| **Final `whisper-hi-lora`** | **10,000 clips (15.57 hrs, 2,000 steps, `lr=5e-4` cosine)** | **26.44% WER** / **8.52% CER** | **29.33% WER** / **11.92% CER** | **−55.8% WER (−37.04 pts)** / **−64.5% CER (−21.70 pts)** |

The narrow gap between in-domain Kathbath validation (`26.44% WER`) and unseen FLEURS test (`29.33% WER`) confirms the adapter generalized across speakers, recording conditions, and domains rather than memorizing the training distribution.

---

## 1. Base Model & Fine-Tuning Strategy

* **Base Model:** `openai/whisper-small` (Apache 2.0, 244M–245M parameters, 12 encoder + 12 decoder layers, `d_model=768`, 12 attention heads).
* **Why Whisper-Small:** `tiny`/`base` underfit Hindi phonetics, while `large-v3` exceeds free T4 GPU memory for fast iteration and introduces heavier inference latency for voice applications. `whisper-small` hits the practical middle ground for real-time ASR.
* **Why LoRA (`r=32`, `alpha=64`):** Full fine-tuning on limited Hindi hours risks catastrophic forgetting and burns VRAM. LoRA trains only **3,538,944 parameters (1.44% of total weights)**, producing a **14.2 MB** `adapter_model.safetensors` checkpoint that merges directly into the base weights (`merge_and_unload()`) with zero extra inference overhead.

---

## 2. Dataset & Zero-Leakage Evaluation Setup

Training and final evaluation were separated across two completely independent corpora:

| Split | Dataset | Clips | Audio Duration | Role |
| :--- | :--- | :---: | :---: | :--- |
| **Train** | `ai4bharat/Kathbath` (`hindi/train`) | 10,000 | 15.57 hrs | Indian Hindi speech across diverse speakers and accents |
| **Validation** | `ai4bharat/Kathbath` (`hindi/valid`) | 300 | 0.50 hrs | In-domain checkpoint selection (`load_best_model_at_end=True` on `eval_loss`) |
| **Test (OOD)** | `google/fleurs` (`hi_in/test`) | 417 | 1.33 hrs | Unseen out-of-distribution benchmark |

### Devanagari-Safe Text Normalization
Whisper's default multilingual basic normalizer can strip or distort Devanagari vowel signs (*matras*) and diacritics, skewing WER/CER scores. Both predictions and ground-truth references were normalized using custom Unicode **NFC** normalization that strips punctuation and zero-width joiners (`ZWNJ`/`ZWJ`) while leaving all Devanagari characters and *matras* untouched.

---

## 3. Training Configuration & Convergence

* **Hardware:** Single NVIDIA Tesla T4 GPU (Kaggle), `fp16` mixed precision
* **Task Conditioning:** `language="hindi"`, `task="transcribe"`
* **Hyperparameters:** Effective batch size `16`, `max_steps=2000` (~3.2 epochs), cosine learning rate schedule starting at `5e-4`, evaluation and checkpointing every 250 steps
* **Runtime & Convergence:** Completed in **61.9 minutes (3,713s)**. Validation loss converged smoothly from `0.3242` (epoch 0.4) to **`0.2039`** (epoch 3.2) with stable gradient norms (`0.54–1.75`) and no divergence.

---

## 4. Qualitative Comparison & Error Analysis

### Unseen FLEURS Test Samples
* **Scientific / Domain Vocabulary (Sample 1):**
  * **Ground Truth:** `कुछ अणुओं में अस्थिर केंद्रक होता है जिसका मतलब यह है कि उनमें थोड़े या बिना किसी झटके से टूटने की प्रवृत्ति होती है`
  * **Base Whisper:** `अग्वो में आज़्ट्टर केंद्रख होता है जिसका मतला भी आजा की उन्मे थोडे या बिना किसी जटके से तुटर्ने की प्रवत्ती होती है`
  * **Fine-Tuned:** `कुछ अणुओं में अस्थिकेंद्रक होता है जिसका मतलब यहाँ कि उनमें थोड़े या बिना किसी झटके से टूटने की...`
* **Eliminating Decoder Repetition Loops (Sample 2):**
  * **Base Whisper:** Repeats tokens and garbles proper nouns (`गरीलेंड को बहुत कग जग... ऐरेक रेड रेड हत्या... निर वासित की आप या आप`).
  * **Fine-Tuned:** Produces clean, coherent Hindi without loops (`ग्रीनलैंड को बहुत कम जगह बसाया गया था नोर्स सगास में वे कहते हैं कि एरिक रीड हत्या के लिए आइसलैंड से निर्वासित...`).
* **Everyday News / Descriptive Speech (Sample 4):**
  * **Ground Truth:** `टेलीविज़न रिपोर्टों में प्लांट से निकलने वाला सफेद धुआं दिखाया गया है`
  * **Base Whisper:** `तेलीविश्न रिपोटो में प्लॉट से निकलने वाला सबे दुए दुए गया हैर`
  * **Fine-Tuned:** `टेलीविजन रिपोर्टों में प्लांट से निकलने वाला सफेत दुआं दिखाया गया है`

### Live Microphone Inference Observations
During live Gradio testing on a built-in laptop microphone, two lightweight inference tweaks made a noticeable difference over raw decoding:
1. **Audio Pre-processing:** Laptop mic clips have lower gain and longer silent edges than studio datasets. Removing DC offset, trimming silence (`librosa.effects.trim(..., top_db=25)`), and peak-normalizing amplitude before feature extraction stabilized live recognition.
2. **Beam Search (`num_beams=5`):** Replacing greedy decoding (`num_beams=1`) prevented early phonetic lock-in on muffled consonants.

| Spoken Hindi Sentence (Live Mic) | Base `openai/whisper-small` | Fine-Tuned `whisper-hi-lora` |
| :--- | :--- | :--- |
| `आज बाहर मौसम बहुत ही ज्यादा खराब है` | `आज बाहर मुसम बहुत ही जाडा खराब है` | **`आज बाहर मौसम बहुत ही ज्यादा खराब है`** |
| `आज सुबह चार बजे काफी कोहरा था और आठ बजे काफी ठंड होगी` | `आज सुबा चार भजी कापी कोरा था और आध भजी कापी तन्ध होगी` | **`आज सुबह चार बजी काफी कोहरा था और आठबजी काफी ठंड होगी`** |

---

## 5. Quick Inference Snippet

```python
import numpy as np
import librosa
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from peft import PeftModel

BASE_ID = "openai/whisper-small"
ADAPTER_ID = "Shreyansh122/whisper-hi-lora"

processor = WhisperProcessor.from_pretrained(BASE_ID, language="hindi", task="transcribe")
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_ID)
model = PeftModel.from_pretrained(base_model, ADAPTER_ID).merge_and_unload().to("cuda").eval()
model.generation_config.forced_decoder_ids = None

def transcribe_hindi(audio_path: str) -> str:
    y, sr = librosa.load(audio_path, sr=16000)
    y = y - np.mean(y)
    trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(trimmed) > sr * 0.3:
        y = trimmed
    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    feats = processor.feature_extractor(y, sampling_rate=16000, return_tensors="pt").input_features.to("cuda")
    with torch.no_grad():
        ids = model.generate(feats, language="hindi", task="transcribe", num_beams=5, do_sample=False, max_new_tokens=225)
    return processor.tokenizer.batch_decode(ids, skip_special_tokens=True)[0]
```

---

## 6. Limitations & Next Steps

* **Number-Formatting Mismatch:** Kathbath writes numbers as Devanagari words (`सत्तर`) whereas FLEURS uses Arabic numerals (`70`), inflating raw WER even when speech recognition is correct. Adding a lightweight Hindi inverse-text-normalization (ITN) pass would fix both scoring noise and production readability.
* **Rare Proper Nouns & Hinglish Code-Switching:** Live mic tests showed clean gains on pure Hindi, while English loanwords (e.g., *slow*) and rare location names occasionally drift phonetically. Mixing conversational Hinglish corpora into training would address real-world Indian voice queries directly.
* **Background Noise & Channel Robustness:** Both Kathbath and FLEURS are relatively clean read speech. Adding on-the-fly SNR noise augmentation (10–25 dB) and telephony codec simulation during training is the direct next step for production call audio.
* **Data Scaling:** This run used 15.57 hours (10k clips) to fit free-tier compute; scaling to the full Kathbath Hindi corpus (~135 hours) should push unseen FLEURS WER below 20%.
