# Pix_Osint 📷

**Photo intelligence for OSINT.** One image in, a structured report out — built
from four layers, none of which invents facts.

| Layer | What it does | Needs |
|---|---|---|
| **1 · EXIF** | Device make/model, GPS, dates, software, lens — when present | local, free |
| **2 · Encoding fingerprint** | When EXIF is gone, reads the JPEG structure (quantization tables, app markers, quality) to tell an original camera file from one re-encoded by social media or an editor | local, free |
| **3 · AI scene analysis** | Distinctive elements, location & time clues, each tied to the evidence for it, with what to verify | an AI key (optional) |
| **4 · Reverse-search pivot** | Pre-filled links + a perceptual hash, to find where else the image appears | local, free |

Everything except the AI layer runs **locally and free**. The AI layer is
**off until you add a key**.

---

## Install

```bash
git clone https://github.com/CyberTrappeur/Pix_Osint.git
cd Pix_Osint
pip install -r requirements.txt
```

## Usage

```bash
python pix_osint.py photo.jpg                           # EXIF + fingerprint + reverse-search
python pix_osint.py photo.jpg --ai                      # scene analysis (default provider)
python pix_osint.py photo.jpg --ai --provider openai    # pick a provider
python pix_osint.py photo.jpg --url https://...         # pre-fill reverse-search by image URL
python pix_osint.py photo.jpg --ai --json out.json

python pix_osint.py --setup                             # choose provider + store key
python pix_osint.py --list-models --provider mistral    # list a provider's models
```

### The AI layer (optional) — bring any model

The scene analysis talks to **any OpenAI-compatible endpoint**, which is nearly
every provider today plus local runners. Presets are built in:

| Provider | Key env var | Notes |
|---|---|---|
| `gemini` | `GEMINI_API_KEY` | best quality-per-image; via Google's OpenAI-compatible endpoint |
| `openai` | `OPENAI_API_KEY` | |
| `anthropic` | `ANTHROPIC_API_KEY` | via Anthropic's OpenAI-compatible endpoint |
| `deepseek` | `DEEPSEEK_API_KEY` | use a vision-capable model |
| `mistral` | `MISTRAL_API_KEY` | Pixtral models |
| `ollama` | — | local, free; e.g. `--model llava` |

Anything else: `--base-url https://…/v1 --model <name>`. Choose the provider and
store your key with `python pix_osint.py --setup`.

**Two things you never hard-code:** the model name (set it with `--model` /
`PIXSCOPE_MODEL`, or discover it with `--list-models`) and the provider (swap it
with `--provider`). Model names change often; the OpenAI-compatible request
schema rarely does — so this almost never needs a code change. Cost is a
fraction of a cent to a couple of cents per image, and you must pick a model
that **accepts images** (vision / multimodal).

## Honest limits — read these

- **Camera brand from pixels alone is limited.** With EXIF, the device is named
  outright. Without it, the fingerprint describes the file's *processing* (was it
  re-encoded by WhatsApp? edited in Photoshop?), not reliably the device model.
  The tool says so instead of guessing a brand.
- **AI vision is confidently wrong often enough to matter.** Every AI inference
  here is a **lead to verify**, tied to the evidence behind it — never a verdict.
  A location or date from the model is a hypothesis to confirm elsewhere, not a
  fact. Shadows give a time-of-day range for a *known* place, not an exact date.
- **Reverse search can't auto-upload a local file** (platform limitation). The
  tool gives you the pre-filled links / the engines to drop the file on; with
  `--url` it pre-fills the query.

---

## ⚖️ Legal & responsible use

Pix_Osint is published for **verification, authorized investigation, and auditing
your own images** — the work journalists, fact-checkers and investigators do.

- Use it on images you have the **right** to analyze, or where you have
  **authorization**. Do not use it to locate, profile, or de-anonymize a
  **private individual** who has not consented.
- An image, especially with location or a face, is **personal data**. Processing
  it engages privacy law (GDPR, PIPA/PIPEDA). Have a lawful basis.
- Treat every output as a **lead, not proof**, before making any public claim.
- The AI layer sends the image to Google's API; don't send material you aren't
  allowed to share with a third party.
- Provided **"as is"**, without warranty (see [LICENSE](LICENSE)). **You alone**
  are responsible for how you use it and for complying with all applicable laws
  and the terms of any API you enable.

> Verify, don't accuse. Analyze what's yours or what you're authorized to.
> Leads, not verdicts. If in doubt, don't.

## License

MIT — see [LICENSE](LICENSE).
