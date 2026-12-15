# Multimodal Agentic System for Arabic Sign Language Recognition and Interpretation

University project (Master Data Science and AI). A system that reads **Arabic sign-language letters** from images, spells **words** from sequences of letters, and exposes everything through an **MCP server** used by two interchangeable agents: a rule-based agent and an LLM agent (Gemini).

![Architecture](docs/architecture.png)

*Editable version: [`docs/architecture.svg`](docs/architecture.svg).*

## How it works

| Phase | Component | What it does |
|---|---|---|
| 1 | **CNN** | Classifies one 64×64 grayscale image into one of the **32 Arabic letter signs** (ArASL). Three Conv3×3+BatchNorm+ReLU blocks (32×2, 64×2, 128×1 filters, each followed by MaxPooling and Dropout), Dense 256, Dense 32 softmax, 2.2 M parameters. The final model is *v2*: fine-tuned with strong augmentation (30 % of every batch left clean). |
| 2 | **RNN** | Reads the sequence of CNN probability vectors (padded to 10×32) and corrects letters the CNN is unsure about: Masking, Bidirectional **GRU** (64 units), Dropout 0.3, skip connection, Dense 32 softmax at every position. Words longer than 10 signs are read with overlapping windows. It was trained on synthetic sequences built from the CNN's own outputs, with noise drawn from the CNN's real mistakes, on a 20 k Arabic word list. |
| 3 | **MCP server** | Python MCP server over stdio. Tools: `recognize_sign`, `compose_word`, `check_dictionary`. Resources: `arsl://letters` (32 classes and their letters) and `arsl://dictionary` (301 words with their sign classes). |
| 3 | **Agents** | *Rule-based `SignAgent`* and *LLM agent* (Gemini function calling). Both are clients of the **same** server. |
| 4 | **Evaluation** | Letter and word accuracy, real photos, robustness tests (below). |

### Preprocessing (inside the server)
- **Photos:** grayscale, scale to [0, 1], tone matching to the dataset (background 0.822, contrast 0.167), pad to a square, resize to 64×64.
- **Dataset files:** polarity fix (invert when the border is dark), autocontrast for flat images, pad, resize.

### Agent rules
1. One image: CNN only. If its confidence is below 0.95, the other candidates (top 3) are listed.
2. Several images: CNN on every image, then the RNN on the sequence.
3. If the lowest confidence is below **0.95**: dictionary check. A word is accepted only if it changes **at most half** of the letters, and only letters the CNN was unsure about.
4. Final word: the CNN word if every letter is at least 0.95, otherwise the RNN word. A dictionary match overrides both. The source (CNN, RNN or dictionary) is always reported.

The LLM agent follows the same rules, written in its system prompt, and decides which MCP tools to call. It refers to images by number; the probability vectors stay on the client side.

## Results

All numbers are printed by the notebooks in [`notebooks/`](notebooks).

**Dataset.** ArASL_Database_54K_Final: 54,049 images, 32 classes, stratified split 70 / 15 / 15 (seed 42), 8,108 test images.

**CNN, on the 8,108 test images**

| Test set | Accuracy |
|---|---|
| Clean | 98.3 % |
| Hard (strong augmentation) | 94.7 % |

**Real photos** (32 real photos, one per letter, taken outside the dataset): **24 / 32** top-1, **32 / 32** top-3. The gap with the dataset (98 %) shows the domain shift between the curated dataset and real photos.

**Words** (301 test words, each spelled with images; the dictionary holds the same 301 words)

| Method | Real photos | Dataset images |
|---|---|---|
| CNN only | 51.5 % | 94.7 % |
| CNN + RNN | 50.2 % | 94.4 % |
| Agent, word in the dictionary | 94.0 % | 97.0 % |
| Agent, word **not** in the dictionary | 45.8 % | 94.7 % |

How to read this honestly:
- The "word in the dictionary" row is a **closed-vocabulary** result: the true word is always among the 301 candidates, so it is an upper bound, not an open-vocabulary accuracy.
- On clean input the RNN does not beat the CNN. Its gain appears on noisy sequences (synthetic noisy test sets: word accuracy 44.3 % for the CNN alone, 50.6 % with the GRU).
- When the word is not in the dictionary, the agent is below the RNN alone (45.8 % against 50.2 % on photos): a dictionary can "correct" a word into a wrong one.

### Robustness (CNN only, 32 real photos)
Run with [`tests/robustness_cells.py`](tests/robustness_cells.py).

| Condition | Top-1 | Top-3 |
|---|---|---|
| Original photos | 24 / 32 | 32 / 32 |
| Brightness ×0.5 | 24 / 32 | 32 / 32 |
| Brightness ×0.2 | 23 / 32 | 32 / 32 |
| Smaller (60 %) and shifted | 17 / 32 | 23 / 32 |
| One third of the image hidden | 14 / 32 | 25 / 32 |
| Mirrored (simulates a left-handed signer) | 6 / 32 | 10 / 32 |

The tone-matching preprocessing absorbs lighting changes. Framing, occlusion and **left-handed signers** are real weaknesses.

## Limitations
- Static letters only: no dynamic signs, no video, no sentences.
- Small real-photo sample (32 images, one per letter): treat photo figures as indicative.
- The CNN is overconfident outside its classes: a rotated letter or a blend of two letters can reach 88–98 % confidence. There is no "unknown sign" output.
- No hand detection: framing and occlusion hurt, and an image with no hand still returns a letter.
- The RNN was trained on synthetic sequences from a 20 k word list; the 301 test words were held out. The final CNN was chosen using test and photo results, so the reported numbers are slightly optimistic.
- The 15-letter word in the demo is not recovered: long words are read with windows and the dictionary holds only 301 words.

## Repository structure

```
notebooks/
  01_cnn_asl_classifier.ipynb   Phase 1: dataset, CNN, augmentation, v1/v2, export
  02_rnn_asl.ipynb              Phase 2: synthetic sequences, GRU vs LSTM, export
  03_mcp_llm_agents.ipynb       Phase 3-4: MCP server, rule-based and LLM agents, evaluation
mcp_server/arsl_server.py       The MCP server (same code as notebook 03)
config.example.json             Paths read by the server
models/                         Trained files (see models/README.md)
data/                           Vocabulary and test photos (see data/README.md)
tests/robustness_cells.py       Robustness and agent tests, as notebook cells
docs/architecture.{svg,png}     Architecture figure
```

## Getting the trained models
The CNN file (27 MB) is larger than GitHub's 25 MB web-upload limit, so it is published in the **Releases** page of this repository (`arasl_cnn_final.keras`). Download it into `models/`. The other model files are in `models/`.

## Running it

**On Kaggle (as developed).** The notebooks use Kaggle paths (`/kaggle/input/...`): attach the ArASL dataset and your own copies of the model files, then adjust the path cells at the top of each notebook. Run 01, then 02, then 03. Notebook 03 installs `mcp>=2,<3` and `google-genai`, and needs a Gemini API key stored as a Kaggle secret or typed at the prompt. **Never commit an API key.**

**Locally (MCP server only).**
```bash
pip install -r requirements.txt
# from the repository root, with the files from models/README.md and data/README.md in place
python mcp_server/arsl_server.py config.example.json
```
The server speaks MCP over stdio, so it is normally started by a client (`mcp.client.stdio.stdio_client`), as in notebook 03. Tested with `mcp` 2.x.

## Credits
- Dataset: ArASL (Arabic Alphabet Sign Language) database, 54,049 images, 32 classes. Cite the original authors and the Kaggle mirror you used. <!-- add the exact citation -->
- 20 k Arabic word list: <!-- state the source -->
- Authors: <!-- your names -->
