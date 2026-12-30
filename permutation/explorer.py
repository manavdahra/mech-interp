"""Interactive attention view, drawn by explorer.html and explorer.js."""
import html, json, uuid
from pathlib import Path
import torch
from IPython.display import HTML

HERE = Path(__file__).parent

@torch.no_grad()
def explore(models, texts, chars, title, start, save_to=None):
    """models: {name: model}, texts: {name: one sequence of token ids}, chars: the character for each token id,
    start: the token selected at first. model(x) must return (next-token scores, attention pattern).
    save_to: optional file for a copy that opens in any browser."""
    label = lambda i: chars[i].replace(" ", "_")

    def view(model, x):
        scores, pattern = model(x[None])
        probability, best = scores[0].softmax(-1).max(-1)
        return dict(tokens=[label(i) for i in x.tolist()],
                    guesses=[[label(b), round(p, 3)] for b, p in zip(best.tolist(), probability.tolist())],
                    attention=[[round(w, 3) for w in row] for row in pattern[0].tolist()])

    data = dict(title=title, start=start, models=list(models), texts=list(texts),
                views=[[view(m, x) for x in texts.values()] for m in models.values()])
    # a notebook output has to be self-contained, so the script and data are placed inside the page
    fill = {"ID": f"explorer-{uuid.uuid4().hex[:8]}", "SCRIPT": (HERE / "explorer.js").read_text(encoding="utf-8"),
            "DATA": json.dumps(data).replace("<", "\\u003c")}
    page = (HERE / "explorer.html").read_text(encoding="utf-8")
    for key, value in fill.items(): page = page.replace("{{" + key + "}}", value)
    if save_to: Path(save_to).write_text(f'<!DOCTYPE html>\n<meta charset="utf-8">\n<title>{html.escape(title)}</title>\n{page}', encoding="utf-8")
    return HTML(page)
