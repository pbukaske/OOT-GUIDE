# Ocarina Guide

Ask a question about The Legend of Zelda: Ocarina of Time and get an answer drawn only from the Wikibooks guide, with links to the sections used.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Paste an API key in the sidebar, or set `ANTHROPIC_API_KEY` first. To use another provider, change the model in the sidebar (`provider/model`) and use that provider's key.

The first run downloads the guide to `data/guide.json`. Run `python guide.py` to refresh it. Set `GUIDE_CONTACT` to your email or project URL so Wikimedia can identify your traffic.

## How it works

1. `guide.py` downloads the guide through the Wikibooks API, splits it by section, and builds a BM25 keyword index.
2. `rag.py` is the DSPy pipeline. One step turns the question into searches, and another answers from the passages found.
3. If the model cites no real passage, the app says it couldn't find the answer.
4. `app.py` is the Streamlit chat.

## Test it

```bash
pytest
```

The tests use made-up guide text and a scripted model, so they need no key or network.

## License note

Guide text is by Wikibooks contributors under CC BY-SA 4.0. Keep the credit in the sidebar. This is an unofficial project, not affiliated with Nintendo.
