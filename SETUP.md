# Running Scholar Agent on your machine

From a fresh clone to a first answer in five steps. Everything runs on a
CPU too; an NVIDIA GPU makes it much faster.

## 1. Get the code

```bash
git clone https://github.com/Agentic-AI-Research-Assistant/scholar-agent.git
cd scholar-agent
```

## 2. Create the Python environment

Python 3.10 is required (the pinned library versions need it).

```bash
conda create -n scholar python=3.10 -y
conda activate scholar
pip install -r requirements.txt
```

## 3. Add your OpenAI key

The generator and claim splitting use the OpenAI API, so you need your own key.

```bash
cp .env.example .env
```

Open `.env` and replace `sk-...` with your key. `.env` is ignored by git, so the
key is never committed. All other settings (model, paths, number of abstracts,
support threshold) are in the same file and work as they are.

## 4. Download the weights and build the corpus

```bash
python -m scripts.setup
```

This downloads the trained models from the Hugging Face Hub (`WEIGHTS_REPO` in
`.env`), builds the SciFact corpus of 5,183 abstracts, and checks everything.
It is safe to run again; it only does what is still missing. When it ends with
"Ready", you are set. `python -m scripts.setup --check` repeats the check without
changing anything.

## 5. Ask a question

```bash
python -m pipeline.agent "Does glucose restriction extend lifespan in yeast?"
```

The first run takes longer, since the retriever embeds all abstracts at startup.
Useful options: `--k 10` (more abstracts), `--json` (the full result),
`--no-verify` (skip verification), `--graph` (print the pipeline graph).

## What runs where

| Step | Component | Weights |
| --- | --- | --- |
| Retrieval | fine-tuned MiniLM bi-encoder (`pipeline/retriever.py`) | `weights/retrieval` |
| Entity extraction | 5 × BERT-medium ensemble (`extraction/extractor.py`) | `weights/extraction` |
| Answer, claim splitting, revision | OpenAI model (`pipeline/generator.py`) | via API |
| Verification | BERT-mini classifier (`verification/infer.py`) | `weights/verification` |

The steps are orchestrated with LangGraph (`pipeline/graph.py`).

## For maintainers: publishing new weights

After retraining, upload the `weights/` folder (needs a Hugging Face write token):

```bash
hf auth login
python -m scripts.upload_weights --repo <user or org>/scholar-agent-weights
```

Then set `WEIGHTS_REPO` in `.env.example` to that repository and commit.
