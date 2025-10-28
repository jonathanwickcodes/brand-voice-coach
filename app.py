import gradio as gr
import re, textstat
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEFAULT_MODEL = "google/flan-t5-small"

tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(DEFAULT_MODEL)

def parse_rules(raw: str):
    rules = {"forbid": [], "max_grade": 10, "no_exclamations": False, "sentence_max": None}
    if not raw:
        return rules
    for line in raw.splitlines():
        s = line.strip().lower()
        if not s: 
            continue
        if s.startswith("forbid:"):
            words = [w.strip().strip(",") for w in s.split(":",1)[1].split(",")]
            rules["forbid"].extend([w for w in words if w])
        elif s.startswith("max_grade:"):
            try:
                rules["max_grade"] = int(s.split(":",1)[1].strip())
            except:
                pass
        elif s.startswith("sentence_max:"):
            try:
                rules["sentence_max"] = int(s.split(":",1)[1].strip())
            except:
                pass
        elif "no_exclam" in s:
            rules["no_exclamations"] = True
    return rules

def split_sentences(text: str):
    return [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]

def lint(text: str, rule_text: str):
    issues = []
    rules = parse_rules(rule_text)

    if not text.strip():
        return "No text provided.", []

    grade = textstat.flesch_kincaid_grade(text)
    if grade > rules["max_grade"]:
        issues.append(f"Reading level high (FK grade {grade:.1f} > {rules['max_grade']}).")

    if rules["no_exclamations"] and re.search(r"!{1,}", text):
        issues.append("Contains exclamation marks (disallowed).")

    if re.search(r"[!?]{3,}", text):
        issues.append("Aggressive punctuation (3+ ! or ?).")

    caps = re.findall(r"\b[A-Z]{5,}\b", text)
    if caps:
        issues.append(f"All-caps words detected: {', '.join(sorted(set(caps))[:5])}")

    if rules["sentence_max"]:
        long_sents = [s for s in split_sentences(text) if len(s.split()) > rules["sentence_max"]]
        if long_sents:
            issues.append(f"{len(long_sents)} sentence(s) exceed {rules['sentence_max']} words.")

    forbids = []
    for w in rules["forbid"]:
        if re.search(rf"\b{re.escape(w)}\b", text, flags=re.I):
            forbids.append(w)
    if forbids:
        issues.append("Uses forbidden words: " + ", ".join(sorted(set(forbids))))

    signals = {
        "flesch_kincaid_grade": float(f"{grade:.2f}"),
        "char_count": len(text),
        "word_count": len(text.split())
    }
    return ("\n".join(f"- {i}" for i in issues) or "No issues found."), signals

def rewrite(text: str, voice: str, rule_text: str):
    rules = parse_rules(rule_text)
    guardrails = [
        "Keep the original meaning and claims accurate.",
        "Prefer short sentences and clear verbs.",
        "Avoid hype and vague adjectives.",
        "Do not invent data, names, or quotes.",
    ]
    if rules["no_exclamations"]:
        guardrails.append("Do not use exclamation marks.")
    if rules["forbid"]:
        guardrails.append("Avoid these words: " + ", ".join(rules["forbid"]))

    instr = (
        "Rewrite the text into the specified brand voice. "
        "Return only the rewritten copy without preface or lists."
    )
    prompt = f"""{instr}

Brand voice guidelines:
{voice.strip() or "Warm, clear, confident. Prefer active voice. Professional but friendly."}

Guardrails:
- """ + "\n- ".join(guardrails) + f"""

Original text:
{text.strip()}

Rewritten:
"""

    inputs = tok(prompt, return_tensors="pt", truncation=True)
    out = model.generate(**inputs, max_new_tokens=400, do_sample=True, top_p=0.9, temperature=0.7, pad_token_id=tok.eos_token_id)
    rewritten = tok.decode(out[0], skip_special_tokens=True).strip()
    return rewritten

def run(draft, voice, rules):
    lint_report, signals = lint(draft, rules)
    improved = rewrite(draft, voice, rules) if draft.strip() else ""
    signals_md = f"**FK Grade:** {signals.get('flesch_kincaid_grade','-')}  •  **Words:** {signals.get('word_count','-')}  •  **Chars:** {signals.get('char_count','-')}"
    return lint_report, signals_md, improved

EXAMPLE_VOICE = """Concise, helpful, and human. Prefer active voice. Sentence length 8–18 words.
Avoid: 'revolutionary', 'game-changing', 'cutting-edge'. Use concrete benefits."""
EXAMPLE_RULES = """forbid: revolutionary, game-changing, cutting-edge
no_exclamations
max_grade: 9
sentence_max: 26"""

with gr.Blocks(title="Brand Voice Coach") as demo:
    gr.Markdown("# 🗣️ Brand Voice Coach\nPaste any draft; get lint feedback and an on‑brand rewrite.")
    with gr.Row():
        with gr.Column():
            draft = gr.Textbox(label="Draft", lines=10, placeholder="Paste your draft copy here...")
            voice = gr.Textbox(label="Brand Voice (examples/rules)", lines=4, value=EXAMPLE_VOICE)
            rules = gr.Textbox(label="Lint Rules (optional)", lines=4, value=EXAMPLE_RULES)
            go = gr.Button("Rewrite")
        with gr.Column():
            lint_md = gr.Markdown()
            signals_md = gr.Markdown()
            improved = gr.Textbox(label="Rewritten Copy", lines=12)

    go.click(run, inputs=[draft, voice, rules], outputs=[lint_md, signals_md, improved])
    gr.Examples(
        examples=[
            ["Our platform is a revolutionary, game-changing solution!!! It dramatically optimizes synergy across your ecosystem to unlock unprecedented value and accelerate hypergrowth.", EXAMPLE_VOICE, EXAMPLE_RULES],
            ["We release features fast but customers feel lost. Help me say: we ship quickly, keep docs updated, and listen to feedback.", EXAMPLE_VOICE, EXAMPLE_RULES],
        ],
        inputs=[draft, voice, rules],
        label="Try an example"
    )

if __name__ == "__main__":
    demo.launch()
