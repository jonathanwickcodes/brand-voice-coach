# 🗣️ Brand Voice Coach (Gradio + HF Transformers)

Paste any draft copy → get a lint report (readability, punctuation, forbidden words) and an on‑brand rewrite using a small open model. Runs on free CPU tiers — **no paid API keys**.

## Features
- Linting: FK grade, long sentences, aggressive punctuation, ALL‑CAPS, forbidden words.
- Rewrite: FLAN‑T5 small with your brand voice + guardrails.
- All on CPU (Hugging Face Transformers).

## Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Open the URL printed by Gradio (usually http://127.0.0.1:7860).

## Deploy free on Hugging Face Spaces (CPU Basic)
1. Create a **new Space** → **Gradio** template.
2. Upload `app.py` and `requirements.txt` (drag & drop or push from Git).
3. Hardware: **CPU Basic** (free). No secrets needed.
4. Click **Commit** → the Space builds and launches.

### Tips
- First boot downloads `google/flan-t5-small` (fast). If you want richer rewrites and have more RAM, try `google/flan-t5-base` by changing `DEFAULT_MODEL` in `app.py`.
- If the Space hits RAM limits, stick to *small* and keep drafts under a few paragraphs.

## Customize lint rules
Enter lines like:
```
forbid: revolutionary, game-changing, cutting-edge
no_exclamations
max_grade: 9
sentence_max: 26
```
These control the pre‑rewrite lint and also inform the rewrite guardrails.
