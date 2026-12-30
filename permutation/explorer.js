// Draws the interactive attention view.
//
// root: the .explorer element from explorer.html
// data: { title, start, models, texts, views }
//   start                    token selected at first (counting from 0)
//   models, texts            names for the buttons
//   views[model][text]       { tokens, guesses, attention }
//     guesses[i]             [token, probability]: the model's best guess for what follows token i
//     attention[i][j]        how much the head looks from token i to token j

function drawExplorer(root, data) {
  const TOKEN_WIDTH = 27;
  const TOKEN_Y = 152;       // baseline of the row of tokens
  const MIN_WEIGHT = 0.03;   // hide weaker arrows

  const svg = root.querySelector("svg");
  const controls = root.querySelector(".controls");
  const tipId = root.id + "-tip";
  const tokenX = (i) => 24 + i * TOKEN_WIDTH;

  // what is currently selected
  let model = 0;
  let text = 0;
  let target = data.start;   // the token being predicted

  function svgElement(tag, attributes, text) {
    const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function addButton(label, selected, onClick) {
    const button = document.createElement("button");
    button.textContent = label;
    button.setAttribute("aria-pressed", selected);
    button.onclick = () => { onClick(); draw(); };
    controls.append(button);
  }

  function addButtons(heading, names, selected, onSelect) {
    if (names.length < 2) return;
    const label = document.createElement("span");
    label.textContent = heading;
    controls.append(label);
    names.forEach((name, i) => addButton(name, i === selected, () => onSelect(i)));
  }

  function drawControls() {
    controls.replaceChildren();
    addButtons("Model:", data.models, model, (i) => { model = i; });
    addButtons("Letters:", data.texts, text, (i) => { text = i; });
  }

  function drawArrowTip() {
    const marker = svgElement("marker", {
      id: tipId, viewBox: "0 0 10 10", refX: 9, refY: 5,
      markerWidth: 14, markerHeight: 14, markerUnits: "userSpaceOnUse", orient: "auto",
    });
    marker.append(svgElement("path", { class: "arrow-tip", d: "M0,0 L10,5 L0,10 z" }));
    svg.append(marker);
  }

  function drawArrow(source, weight) {
    const from = tokenX(source);
    const to = tokenX(target);
    const bottom = TOKEN_Y - 18;
    const top = bottom - Math.min(165, 28 + (target - source) * 9);
    svg.append(svgElement("path", {
      class: "arrow",
      d: `M${from},${bottom} C${from},${top} ${to},${top} ${to},${bottom}`,
      "stroke-width": 1 + 4 * weight,
      "stroke-opacity": 0.3 + 0.7 * weight,
      "marker-end": `url(#${tipId})`,
    }));
    svg.append(svgElement("text", { class: "weight", x: from, y: TOKEN_Y + 24 }, `${Math.round(100 * weight)}%`));
  }

  function drawToken(token, i) {
    const state = i === target ? "selected" : i > target ? "future" : "";
    const group = svgElement("g", { class: `token ${state}` });
    group.append(svgElement("rect", { x: tokenX(i) - TOKEN_WIDTH / 2 + 1, y: TOKEN_Y - 15, width: TOKEN_WIDTH - 2, height: 24, rx: 4 }));
    group.append(svgElement("text", { x: tokenX(i), y: TOKEN_Y + 3 }, token));

    if (i > 0) {             // nothing comes before the first token, so it cannot be predicted
      const select = () => { if (target !== i) { target = i; draw(); } };
      group.addEventListener("mouseenter", select);
      group.addEventListener("click", select);
    }
    svg.append(group);
  }

  function draw() {
    const view = data.views[model][text];
    drawControls();

    svg.replaceChildren();
    svg.setAttribute("width", tokenX(view.tokens.length));
    svg.setAttribute("height", TOKEN_Y + 48);
    drawArrowTip();

    // the head reads from the token just before the one it predicts
    const reader = target - 1;
    view.attention[reader].forEach((weight, source) => {
      if (source <= reader && weight >= MIN_WEIGHT) drawArrow(source, weight);
    });
    view.tokens.forEach(drawToken);

    const [guess, probability] = view.guesses[reader];
    root.querySelector(".guess").textContent =
      `Predicting “${view.tokens[target]}”. The model's best guess: “${guess}” (${Math.round(100 * probability)}% sure).`;
  }

  root.querySelector(".title").textContent = data.title;
  draw();
}
