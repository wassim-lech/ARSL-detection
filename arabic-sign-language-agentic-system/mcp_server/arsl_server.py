"""ArSL MCP server: tools recognize_sign, compose_word, check_dictionary; resources arsl://letters, arsl://dictionary.
Run from the repository root: python mcp_server/arsl_server.py config.example.json (the MCP client starts it over stdio)."""
import json, pickle, sys
from typing import Any
import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras
from mcp.server.mcpserver import MCPServer

with open(sys.argv[1]) as f:
    CFG = json.load(f)
with open(CFG["meta"], "rb") as f:
    META = pickle.load(f)
with open(CFG["rnn_cfg"], encoding="utf-8") as f:
    RCFG = json.load(f)
with open(CFG["vocab"], encoding="utf-8") as f:
    VOCAB = json.load(f)

CLASSES = list(META["class_names"])
assert CLASSES == RCFG["classes"], "CNN and RNN class order differ"
IDX2AR, MAX_LEN, SIZE = RCFG["idx2ar"], RCFG["max_len"], META["img_size"]
# Photo tone constants measured by the CNN notebook (not stored in this cnn_meta.pkl)
REF_BG, REF_STD = META.get("ref_bg", 0.822), META.get("ref_std", 0.167)
MAX_SIGNS = 50
cnn = keras.models.load_model(CFG["cnn"], compile=False)
rnn = keras.models.load_model(CFG["rnn"], compile=False)

# ---------- preprocessing: must match the CNN notebook ----------
def border(x):
    return np.concatenate([x[0], x[-1], x[:, 0], x[:, -1]])

def preprocess(path, is_photo):
    img = Image.open(path).convert("L")
    if not is_photo and np.asarray(img).std() / 255.0 < META["auto_std_thr"]:
        img = ImageOps.autocontrast(img, cutoff=1)
    x = np.asarray(img, dtype=np.float32) / 255.0
    if is_photo:    # match the dataset's background level and contrast
        x = np.clip((x - np.median(border(x))) / (x.std() + 1e-6) * REF_STD + REF_BG, 0, 1)
        x = x.astype(np.float32)
    elif border(x).mean() < META["polarity_threshold"]:
        x = 1.0 - x  # dataset files: dark backgrounds are inverted
    h, w = x.shape
    if h != w:       # pad to a square
        s = max(h, w)
        canvas = np.full((s, s), np.median(border(x)), np.float32)
        t, l = (s - h) // 2, (s - w) // 2
        canvas[t:t + h, l:l + w] = x
        x = canvas
    if x.shape != (SIZE, SIZE):
        x = np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((SIZE, SIZE)),
                       dtype=np.float32) / 255.0
    return x[None, ..., None]

mcp = MCPServer("arsl")

# ---------- tools ----------
@mcp.tool()
def recognize_sign(image_path: str, is_photo: bool = False) -> dict[str, Any]:
    """Recognize one Arabic sign letter from an image. Set is_photo=True for camera photos."""
    p = np.asarray(cnn(preprocess(image_path, is_photo), training=False))[0]
    top = [{"class": CLASSES[i], "letter": IDX2AR[i], "confidence": float(p[i])}
           for i in p.argsort()[::-1][:3]]
    return {**top[0], "top3": top, "probabilities": p.tolist()}

@mcp.tool()
def compose_word(probabilities: list[list[float]]) -> dict[str, Any]:
    """Compose a word from the ordered CNN probability vectors, using the RNN.
    Sequences longer than the RNN input are read through overlapping windows."""
    P = np.asarray(probabilities, np.float32)
    n = len(P)
    if not 2 <= n <= MAX_SIGNS or P.shape[1] != len(CLASSES):
        raise ValueError(f"Expected 2 to {MAX_SIGNS} vectors of {len(CLASSES)} probabilities")
    starts = list(range(max(1, n - MAX_LEN + 1)))
    X = np.zeros((len(starts), MAX_LEN, len(CLASSES)), np.float32)
    for k, s in enumerate(starts):
        X[k, :min(n, MAX_LEN)] = P[s:s + MAX_LEN]
    Y = np.asarray(rnn(X, training=False))
    out = []
    for t in range(n):      # use the window in which position t is the most central
        valid = [k for k, s in enumerate(starts) if s <= t < s + MAX_LEN]
        k = min(valid, key=lambda k: abs(t - starts[k] - (MAX_LEN - 1) / 2))
        out.append(Y[k, t - starts[k]])
    out = np.array(out)
    idx = out.argmax(1)
    return {"word": "".join(IDX2AR[i] for i in idx),
            "classes": [CLASSES[i] for i in idx],
            "confidences": out.max(1).astype(float).tolist()}

# ---------- dictionary check (used by the LLM agent) ----------
CONF_THRESHOLD, MAX_CHANGE, MIN_PROB = 0.95, 0.5, 0.001
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

@mcp.tool()
def check_dictionary(probabilities: list[list[float]]) -> dict[str, Any]:
    """Find the dictionary word that best explains the CNN probability vectors of a spelled word.
    A word is accepted only if it changes at most half of the letters, and only letters the CNN
    was unsure about. Returns found=false when no compatible word exists."""
    P = np.asarray(probabilities, np.float32)
    n = len(P)
    if n < 2 or P.shape[1] != len(CLASSES):
        raise ValueError(f"Expected at least 2 vectors of {len(CLASSES)} probabilities")
    logp = np.log(0.95 * P + 0.05 / P.shape[1])
    best, best_score, best_changed = None, -np.inf, []
    for entry in VOCAB:
        ids = [CLASS_INDEX[c] for c in entry["classes"]]
        if len(ids) != n:
            continue
        changed = [t for t, i in enumerate(ids) if i != P[t].argmax()]
        if len(changed) > max(1, int(n * MAX_CHANGE)):
            continue
        if any(P[t].max() >= CONF_THRESHOLD or P[t, ids[t]] < MIN_PROB for t in changed):
            continue
        score = float(logp[np.arange(n), ids].sum())
        if score > best_score:
            best, best_score, best_changed = entry, score, changed
    if best is None:
        return {"found": False}
    return {"found": True, "word": best["arabic"], "classes": best["classes"],
            "changed_positions": [t + 1 for t in best_changed], "log_score": round(best_score, 3)}

# ---------- resources ----------
@mcp.resource("arsl://letters", mime_type="application/json")
def letters() -> str:
    """The sign classes and their Arabic letters, in model order."""
    return json.dumps([{"class": c, "letter": a} for c, a in zip(CLASSES, IDX2AR)], ensure_ascii=False)

@mcp.resource("arsl://dictionary", mime_type="application/json")
def dictionary() -> str:
    """The Arabic dictionary: each word with its sequence of sign classes."""
    return json.dumps(VOCAB, ensure_ascii=False)

if __name__ == "__main__":
    mcp.run("stdio")
