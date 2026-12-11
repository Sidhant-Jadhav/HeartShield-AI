"use strict";

const data = JSON.parse(document.getElementById("prediction-data").textContent);
const byId = id => document.getElementById(id);
const form = byId("predict-form");
const resultHint = byId("result-hint");
const predictionContent = byId("prediction-content");
const error = byId("prediction-error");
const models = new Map(data.models.map(model => [model.id, model]));
const modeNames = {central: "Centralized baseline", iid: "Federated · IID", noniid: "Federated · Non-IID"};
const baselineModels = data.models.filter(model => model.privacy_label === "No added privacy");
const privacySettings = ["No added privacy", "Light", "Moderate", "Strong", "Strongest"];
const federatedSeries = {iid: "Federated IID", noniid: "Federated Non-IID"};
const performanceMetrics = {
  auc: {label: "Telling the two groups apart", description: "Higher bars mean the predictions did a better job of separating study records with and without recorded disease."},
  accuracy: {label: "Correct predictions", description: "Higher is better. This shows the share of study records classified correctly."},
  precision: {label: "Correct flags for disease", description: "Higher is better. Of the records flagged as having disease, this shows the share that carried that label in the study."},
  recall: {label: "Disease cases found", description: "Higher is better. Of all the records with disease in the study, this shows the share that were correctly flagged."},
  f1: {label: "Balance of flags and cases found", description: "Higher is better. This rewards finding more cases while keeping mistaken flags low."},
  brier: {label: "Error in predicted chances", description: "Lower is better. This measures how far the predicted chances were from the recorded outcomes."}
};
const listFormatter = new Intl.ListFormat("en", {style: "long", type: "conjunction"});
const comparisonIds = new Set(baselineModels.map(model => model.id));
const graphSelection = new Set(comparisonIds);
const graphScores = data.graph_scores;
const graphColors = [
  "#1e6658", "#3558a0", "#793c98", "#9a3560", "#58742d", "#156d81",
  "#ad5428", "#765509", "#453873", "#b13a48", "#187775"
];
let graphLines = [];
let graphProfile = 0;
const globalSelect = byId("global-model");
const globalChartMax = Math.max(Number.EPSILON, ...data.models.flatMap(model => model.importance));
// Compare Models uses the last submitted answers. Form edits clear this snapshot.
let submittedProfile = null;

const measurementIds = ["ap_hi", "ap_lo", "cholesterol", "gluc"];
const habitIds = ["smoke", "alco", "active"];
const inputLabels = {
  gender: "Gender as recorded",
  ap_hi: "Upper blood pressure",
  ap_lo: "Lower blood pressure",
  gluc: "Blood sugar category",
  smoke: "Do they smoke?",
  alco: "Do they drink alcohol?",
  active: "Are they physically active?"
};

function buildFields() {
  for (const field of data.inputs) {
    const label = document.createElement("label");
    label.htmlFor = field.id;
    label.textContent = (inputLabels[field.id] ?? field.label) + (field.unit ? " (" + field.unit + ")" : "");
    const input = document.createElement(field.options ? "select" : "input");
    Object.assign(input, {id: field.id, name: field.id, required: true});
    if (field.options) {
      const placeholder = new Option("Choose…", "", true, true);
      placeholder.disabled = true;
      input.add(placeholder);
      field.options.forEach((name, index) => input.add(new Option(name, field.first + index)));
    } else {
      Object.assign(input, {type: "number", min: field.min, max: field.max, step: field.step});
    }
    label.append(input);
    const section = measurementIds.includes(field.id) ? "measurement" :
      habitIds.includes(field.id) ? "habit" : "profile";
    byId(section + "-fields").append(label);
  }
}

function clearPrediction(message = "The three predictions and their explanations will appear here.") {
  submittedProfile = null;
  resultHint.textContent = message;
  resultHint.hidden = false;
  predictionContent.hidden = true;
  error.hidden = true;
}

function modelName(model) {
  return model.mode === "central" ? modeNames.central : modeNames[model.mode] + " · " + model.privacy_label;
}

function buildModelMenus() {
  for (const [mode, name] of Object.entries(modeNames)) {
    const options = document.createElement("optgroup");
    options.label = name;
    const choices = document.createElement("fieldset");
    choices.className = "comparison-choices";
    const legend = document.createElement("legend");
    legend.textContent = mode === "central" ? "Centralized" : name;
    choices.append(legend);
    for (const model of data.models.filter(model => model.mode === mode)) {
      const isDefault = model.id === data.default;
      options.append(new Option(modelName(model), model.id, isDefault, isDefault));

      const label = document.createElement("label");
      const checkbox = document.createElement("input");
      Object.assign(checkbox, {type: "checkbox", value: model.id, checked: comparisonIds.has(model.id)});
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) comparisonIds.add(model.id);
        else comparisonIds.delete(model.id);
        renderComparison();
      });
      label.append(checkbox, mode === "central" ? name : model.privacy_label);
      choices.append(label);
    }
    globalSelect.append(options);
    byId("comparison-selectors").append(choices);
  }
}

function encodeGroup(group, value) {
  // Match src/data.py. The descriptor order must match the saved weights.
  if (group.ramps) {
    return group.ramps.map(([low, high]) => Math.max(0, Math.min(1, (value - low) / (high - low))) - .5);
  }
  return group.levels.map(level => Number(value === level) - .5);
}

function describeDetail(id, values) {
  const details = {
    age: "an age of " + values.age + " years",
    gender: (values.gender === 1 ? "female" : "male") + " as the recorded gender",
    bmi: "a height of " + values.height + " cm together with a weight of " + values.weight + " kg",
    ap_hi: "an upper blood pressure reading of " + values.ap_hi,
    ap_lo: "a lower blood pressure reading of " + values.ap_lo,
    smoke: values.smoke ? "reporting smoking" : "reporting no smoking",
    alco: values.alco ? "reporting alcohol use" : "reporting no alcohol use",
    active: values.active ? "reporting physical activity" : "reporting no physical activity"
  };
  if (id in details) return details[id];
  const name = id === "gluc" ? "blood sugar" : "cholesterol";
  const category = data.inputs.find(field => field.id === id).options[values[id] - 1].toLowerCase();
  return name + " marked “" + category + "”";
}

function effectDirection(value) {
  if (Math.abs(value) < .0005) return "minimal";
  return value < 0 ? "negative" : "positive";
}

function explainProfile(values, positive, probability, ranked) {
  // Use the same three leading inputs and directions as the SHAP chart.
  const byDirection = new Map();
  for (const {id, value} of ranked.slice(0, 3)) {
    const direction = effectDirection(value);
    if (!byDirection.has(direction)) byDirection.set(direction, []);
    byDirection.get(direction).push(describeDetail(id, values));
  }
  const effects = {
    positive: " pointed toward study records with cardiovascular disease.",
    negative: " pointed toward study records without cardiovascular disease.",
    minimal: " made very little difference to this prediction."
  };
  const sentences = Array.from(byDirection, ([direction, details]) => {
    const subject = listFormatter.format(details);
    return subject.charAt(0).toUpperCase() + subject.slice(1) + effects[direction];
  });
  const group = positive ? "with cardiovascular disease." : "without cardiovascular disease.";
  const overall = Math.abs(probability - data.threshold) < .07
    ? "It was a close call. Taken together, the answers leaned toward study records "
    : "Taken together, the answers were a closer match to study records ";
  return [...sentences, overall + group].join(" ");
}

function calculate(values, model) {
  const {weights} = model;
  const {reference} = data;
  const referenceLogit = reference.reduce((total, value, index) => total + value * weights[index], 0);
  let columnIndex = 1; // Skip the intercept, which is already in referenceLogit.
  const contributions = data.groups.map(group => {
    let groupShap = 0;
    for (const encoded of encodeGroup(group, values[group.id])) {
      // Exact SHAP for these additive model terms is the weighted reference difference.
      groupShap += (encoded - reference[columnIndex]) * weights[columnIndex];
      columnIndex++;
    }
    return {id: group.id, value: groupShap};
  });
  const logit = referenceLogit + contributions.reduce((total, item) => total + item.value, 0);
  const probability = 1 / (1 + Math.exp(-logit));
  return {positive: probability >= data.threshold, probability, contributions};
}

function shapLabel(group) {
  const labels = {ap_hi: "Upper blood pressure", ap_lo: "Lower blood pressure",
    gluc: "Blood sugar", bmi: "Height and weight"};
  return labels[group.id] ?? group.label;
}

function renderBars(container, ordered, directional) {
  // Local bars share a centre line. Global bars share a scale across all models.
  const maximum = directional ? Math.max(Number.EPSILON, ...ordered.map(item => Math.abs(item.value))) :
    globalChartMax;
  const rows = ordered.map(({label, value}) => {
    const row = document.createElement("li");
    const name = document.createElement("span");
    name.className = "feature-name";
    name.textContent = label;
    const track = document.createElement("span");
    track.className = "shap-track" + (directional ? " split" : "");
    track.setAttribute("aria-hidden", "true");
    const bar = document.createElement("i");
    const width = Math.abs(value) / maximum * (directional ? 50 : 100);
    bar.className = directional ? (value < 0 ? "without" : "with") : "magnitude";
    bar.style.width = width + "%";
    bar.style.left = (directional ? 50 - (value < 0 ? width : 0) : 0) + "%";
    track.append(bar);
    row.append(name, track);
    if (directional) {
      const direction = document.createElement("span");
      const effect = effectDirection(value);
      direction.className = "direction-label " + effect;
      direction.textContent = {minimal: "Near zero", negative: "← Without disease", positive: "With disease →"}[effect];
      row.append(direction);
    }
    return row;
  });
  container.replaceChildren(...rows);
}

function renderTable(container, headers, rows) {
  const heading = document.createElement("thead");
  const headingRow = heading.insertRow();
  for (const title of headers) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = title;
    headingRow.append(cell);
  }
  const body = document.createElement("tbody");
  for (const [name, ...cells] of rows) {
    const row = body.insertRow();
    const first = document.createElement("th");
    first.scope = "row";
    first.textContent = name;
    row.append(first);
    for (const value of cells) row.insertCell().append(value);
  }
  container.replaceChildren(heading, body);
}

function formatScore(value) {
  return value === null ? "—" : value.toFixed(3);
}

function formatPercent(value) {
  return (value * 100).toFixed(1) + "%";
}

function predictionLabel(positive) {
  return positive ? "With recorded cardiovascular disease" : "Without recorded cardiovascular disease";
}

function renderBaselinePredictions() {
  const cards = baselineModels.map(model => {
    const {positive} = calculate(submittedProfile, model);
    const card = document.createElement("article");
    card.className = positive ? "outcome-box positive" : "outcome-box";

    const heading = document.createElement("h3");
    heading.textContent = modeNames[model.mode];
    const outcome = document.createElement("p");
    outcome.className = "outcome";
    outcome.textContent = predictionLabel(positive);
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.explain = model.id;
    button.setAttribute("aria-controls", "prediction-details");
    button.setAttribute("aria-label", "View explanation for " + modeNames[model.mode]);
    button.textContent = "View explanation";
    button.addEventListener("click", () => {
      renderExplanation(model);
      focusSection("explanation-heading");
    });
    card.append(heading, outcome, button);
    return card;
  });
  byId("baseline-predictions").replaceChildren(...cards);
  renderExplanation(baselineModels[0]);
  resultHint.hidden = true;
  predictionContent.hidden = false;
}

function renderExplanation(model) {
  const {positive, probability, contributions} = calculate(submittedProfile, model);
  const ranked = contributions.map((item, index) => ({...item, label: shapLabel(data.groups[index])}))
    .sort((left, right) => Math.abs(right.value) - Math.abs(left.value));
  for (const button of byId("baseline-predictions").querySelectorAll("[data-explain]")) {
    button.setAttribute("aria-pressed", String(button.dataset.explain === model.id));
  }
  byId("result-model").textContent = modelName(model);
  byId("reason").textContent = explainProfile(submittedProfile, positive, probability, ranked);
  renderBars(byId("local-shap"), ranked, true);
  renderTable(byId("shap-values"), ["Input", "SHAP contribution"],
    ranked.map(item => [item.label, (item.value > 0 ? "+" : "") + item.value.toFixed(4)]));
}

function focusSection(headingId) {
  const heading = byId(headingId);
  heading.focus({preventScroll: true});
  heading.scrollIntoView({block: "start"});
}

function predict() {
  clearPrediction();
  const values = Object.fromEntries(data.inputs.map(field => [field.id, Number(byId(field.id).value)]));
  values.bmi = values.weight / (values.height / 100) ** 2;
  if (values.ap_hi <= values.ap_lo) {
    error.textContent = "Check the pressure readings. The upper number should be higher than the lower number.";
    error.hidden = false;
    return;
  }
  if (values.bmi < data.bmi_range[0] || values.bmi > data.bmi_range[1]) {
    error.textContent = "Check the height and weight. This combination is outside the range supported by the demo.";
    error.hidden = false;
    return;
  }
  submittedProfile = values;
  renderBaselinePredictions();
  focusSection("result-heading");
}

function renderComparison() {
  const ready = Boolean(submittedProfile) && comparisonIds.size >= 2;
  byId("comparison-start").hidden = Boolean(submittedProfile);
  byId("comparison-results").hidden = !ready;
  const status = byId("comparison-status");
  if (!submittedProfile) {
    status.textContent = "Submit a profile on Overview to see predictions here.";
    return;
  }
  if (!ready) {
    status.textContent = "Select at least two models to compare their predictions.";
    return;
  }
  status.textContent = "Showing " + comparisonIds.size + " predictions for the same profile.";
  const rows = data.models.filter(model => comparisonIds.has(model.id)).map(model => {
    const {positive} = calculate(submittedProfile, model);
    const button = document.createElement("button");
    button.type = "button";
    button.setAttribute("aria-label", "Explain " + modelName(model));
    button.textContent = "Explain";
    button.addEventListener("click", () => {
      renderExplanation(model);
      location.hash = "prediction-details";
    });
    return [modelName(model), predictionLabel(positive), button];
  });
  renderTable(byId("comparison-table"), ["Model", "Prediction", "Why?"], rows);
}

function renderPerformance() {
  const mode = byId("model-family").value;
  const shown = data.models.filter(model => mode === "all" || model.mode === mode);
  const headers = ["Model", "ROC-AUC", "Accuracy", "Precision", "Recall", "F1", "Brier"];
  const rows = shown.map(model => {
    const metrics = ["auc", "accuracy", "precision", "recall", "f1", "brier"]
      .map(key => formatScore(model.metrics[key]));
    return [modelName(model), ...metrics];
  });
  renderTable(byId("test-table"), headers, rows);
}

function renderStudyChart(figure, groups, series, {format, percentage = false, baseline = null, groupOrder = privacySettings}) {
  const legend = document.createElement("ul");
  legend.className = "study-legend";
  for (const [key, label] of Object.entries(series)) {
    const item = document.createElement("li");
    item.className = "series-" + key;
    item.textContent = label;
    legend.append(item);
  }
  if (Number.isFinite(baseline)) {
    const item = document.createElement("li");
    item.className = "series-baseline";
    item.textContent = "Centralized baseline · " + format(baseline);
    legend.append(item);
  }

  const scale = document.createElement("div");
  scale.className = "study-axis";
  scale.setAttribute("aria-hidden", "true");
  const ticks = percentage ? ["0%", "25%", "50%", "75%", "100%"] : ["0", "0.25", "0.50", "0.75", "1"];
  for (const tick of ticks) {
    const label = document.createElement("span");
    label.textContent = tick;
    scale.append(label);
  }

  const bars = document.createElement("ul");
  bars.className = "study-bars";
  bars.setAttribute("role", "list");
  for (const groupName of groupOrder) {
    const values = groups[groupName];
    if (!values) continue;
    const group = document.createElement("li");
    const name = document.createElement("h3");
    name.textContent = groupName;
    const stack = document.createElement("div");
    for (const [key, label] of Object.entries(series)) {
      const value = values[key];
      if (!Number.isFinite(value)) continue;
      const barRow = document.createElement("div");
      barRow.className = "study-bar-row series-" + key;
      const track = document.createElement("span");
      track.className = "study-bar-track";
      track.setAttribute("aria-hidden", "true");
      const bar = document.createElement("span");
      bar.className = "study-bar-value";
      bar.style.width = (value * 100) + "%";
      track.append(bar);
      if (Number.isFinite(baseline)) {
        track.classList.add("has-baseline");
        track.style.setProperty("--baseline-position", (baseline * 100) + "%");
      }
      const reading = document.createElement("span");
      reading.className = "study-reading";
      const seriesName = document.createElement("span");
      seriesName.className = "sr-only";
      seriesName.textContent = label + " ";
      reading.append(seriesName, format(value));
      barRow.append(track, reading);
      stack.append(barRow);
    }
    group.append(name, stack);
    bars.append(group);
  }
  figure.replaceChildren(legend, scale, bars);
}

function buildGraphChoices() {
  const choices = data.models.map(model => {
    const label = document.createElement("label");
    const checkbox = document.createElement("input");
    checkbox.type = "checkbox";
    checkbox.checked = graphSelection.has(model.id);
    checkbox.addEventListener("change", () => {
      if (checkbox.checked) graphSelection.add(model.id);
      else graphSelection.delete(model.id);
      updateGraphSelection();
    });
    label.append(checkbox, modelName(model));
    return label;
  });
  byId("graph-models").replaceChildren(...choices);
  updateGraphSelection();
}

function updateGraphSelection() {
  const count = graphSelection.size;
  byId("graph-status").textContent = count < 2 ? "Choose at least two models." : count + " models selected.";
  byId("graph-output").hidden = true;
}

function linePlotBounds(width, height) {
  return {left: 49, right: width - 15, top: 13, bottom: height - 42};
}

function drawPredictionLines() {
  const canvas = byId("profile-chart");
  const {width, height} = canvas.getBoundingClientRect();
  if (!graphLines.length || width === 0 || height === 0) return;
  const ratio = window.devicePixelRatio || 1;
  const drawWidth = Math.round(width * ratio);
  const drawHeight = Math.round(height * ratio);
  if (canvas.width !== drawWidth) canvas.width = drawWidth;
  if (canvas.height !== drawHeight) canvas.height = drawHeight;
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, width, height);

  const {left, right, top, bottom} = linePlotBounds(width, height);
  const last = graphLines[0].scores.length - 1;
  const x = index => left + (index / Math.max(1, last)) * (right - left);
  const y = score => bottom - score * (bottom - top);

  context.font = "12px system-ui, sans-serif";
  context.fillStyle = "#425851";
  context.textBaseline = "middle";
  context.textAlign = "right";
  context.lineWidth = 1;
  context.strokeStyle = "#dbe6e1";
  for (let percentage = 0; percentage <= 100; percentage += 25) {
    const height = y(percentage / 100);
    context.beginPath();
    context.moveTo(left, height);
    context.lineTo(right, height);
    context.stroke();
    context.fillText(percentage + "%", left - 7, height);
  }
  context.textAlign = "center";
  const tickCount = width < 450 ? 4 : 7;
  const ticks = new Set(Array.from({length: tickCount}, (_, index) => Math.round(index * last / (tickCount - 1))));
  for (const index of ticks) context.fillText(index + 1, x(index), bottom + 13);
  context.fillText("Held-out profile", (left + right) / 2, bottom + 32);

  context.strokeStyle = "#61736b";
  context.setLineDash([3, 4]);
  context.beginPath();
  context.moveTo(x(graphProfile), top);
  context.lineTo(x(graphProfile), bottom);
  context.stroke();

  for (const {scores, color, dash} of graphLines) {
    context.strokeStyle = color;
    context.lineWidth = 2.2;
    context.lineJoin = "round";
    context.setLineDash(dash);
    context.beginPath();
    scores.forEach((score, index) => {
      if (index === 0) context.moveTo(x(index), y(score));
      else context.lineTo(x(index), y(score));
    });
    context.stroke();

    context.setLineDash([]);
    context.beginPath();
    context.arc(x(graphProfile), y(scores[graphProfile]), 3.5, 0, Math.PI * 2);
    context.fillStyle = "#fff";
    context.fill();
    context.stroke();
  }
}

function inspectGraphProfile(index) {
  graphProfile = index;
  const number = index + 1;
  const label = "Profile " + number + " of " + graphLines[0].scores.length;
  const control = byId("graph-profile-number");
  control.value = number;
  control.setAttribute("aria-valuetext", label);
  byId("graph-profile-label").textContent = label;
  for (const {scores, reading} of graphLines) {
    reading.textContent = (100 * scores[index]).toFixed(2) + "%";
  }
  drawPredictionLines();
}

function renderPredictionGraph() {
  if (graphSelection.size < 2) {
    updateGraphSelection();
    return false;
  }
  graphLines = data.models.map((model, index) => {
    if (!graphSelection.has(model.id)) return null;
    const color = graphColors[index];
    const item = document.createElement("li");
    item.style.setProperty("--line-color", color);
    const label = document.createElement("span");
    label.textContent = modelName(model);
    const reading = document.createElement("strong");
    item.append(label, reading);
    const dash = index === 0 ? [] : index % 2 ? [7, 3] : [3, 3];
    return {scores: graphScores[model.id], color, dash, item, reading};
  }).filter(Boolean);

  byId("graph-values").replaceChildren(...graphLines.map(line => line.item));
  byId("graph-output").hidden = false;
  const count = graphLines[0].scores.length;
  byId("graph-profile-number").max = count;
  inspectGraphProfile(Math.min(graphProfile, count - 1));
  return true;
}

function setupPredictionGraph() {
  if (!Object.keys(graphScores).length) return;
  document.querySelectorAll("[data-graph-link]").forEach(link => { link.hidden = false; });
  byId("graph-form").addEventListener("submit", event => {
    event.preventDefault();
    if (renderPredictionGraph()) focusSection("graph-result-heading");
  });
  byId("graph-profile-number").addEventListener("input", event => {
    inspectGraphProfile(Number(event.target.value) - 1);
  });
  const canvas = byId("profile-chart");
  const inspectPointer = event => {
    const bounds = canvas.getBoundingClientRect();
    const {left, right} = linePlotBounds(bounds.width, bounds.height);
    const last = graphLines[0].scores.length - 1;
    const index = Math.round((event.clientX - bounds.left - left) / (right - left) * last);
    inspectGraphProfile(Math.max(0, Math.min(last, index)));
  };
  canvas.addEventListener("pointermove", event => {
    if (event.pointerType === "mouse") inspectPointer(event);
  });
  canvas.addEventListener("pointerdown", inspectPointer);
  new ResizeObserver(drawPredictionLines).observe(canvas);
  const profileButton = byId("profile-graph-button");
  profileButton.hidden = false;
  profileButton.addEventListener("click", () => {
    graphSelection.clear();
    for (const model of comparisonIds) graphSelection.add(model);
    buildGraphChoices();
    renderPredictionGraph();
    location.hash = "compare-graph";
  });
  buildGraphChoices();
  graphProfile = Math.floor(Object.values(graphScores)[0].length / 2);
  renderPredictionGraph();
}

function renderPerformanceChart() {
  const metric = byId("performance-metric").value;
  const {description} = performanceMetrics[metric];
  const groups = {};
  for (const model of data.models) {
    if (model.mode === "central") continue;
    (groups[model.privacy_label] ??= {})[model.mode] = model.metrics[metric];
  }
  const baseline = baselineModels.find(model => model.mode === "central")?.metrics[metric];
  byId("performance-description").textContent = description;
  renderStudyChart(byId("performance-chart"), groups, federatedSeries, {format: formatScore, baseline});
  const noPrivacy = groups["No added privacy"];
  const strongest = groups.Strongest;
  // A drop in error is an improvement, while a drop in the other scores is a loss.
  const direction = metric === "brier" ? -1 : 1;
  const iidChange = direction * (strongest.iid - noPrivacy.iid);
  const noniidChange = direction * (strongest.noniid - noPrivacy.noniid);
  const describeChange = change => {
    if (Math.abs(change) < .0005) return "performed about the same";
    return change > 0 ? "performed better" : "performed worse";
  };
  const iidResult = describeChange(iidChange);
  const noniidResult = describeChange(noniidChange);
  let summary = "Compared with no added privacy, at the strongest setting ";
  if (iidResult === noniidResult) {
    summary += "both client groups " + iidResult + ".";
    if (iidChange < 0 && noniidChange < 0 && Math.abs(iidChange - noniidChange) >= .0005) {
      summary += noniidChange < iidChange
        ? " The drop was larger when clients had different mixes of patients."
        : " The drop was larger when clients had similar mixes of patients.";
    }
  } else {
    summary += "clients with similar patient mixes " + iidResult +
      " and clients with different patient mixes " + noniidResult + ".";
  }
  byId("performance-summary").textContent = summary;
}

function renderGlobal() {
  const model = models.get(globalSelect.value);
  const ranked = data.groups.map((group, index) => ({label: shapLabel(group), value: model.importance[index]}))
    .sort((left, right) => right.value - left.value);
  renderBars(byId("global-shap"), ranked, false);
  renderTable(byId("global-values"), ["Input", "Mean absolute SHAP"],
    ranked.map(item => [item.label, item.value.toFixed(4)]));
}

function renderStability() {
  const comparison = byId("agreement-kind").value;
  const metric = byId("stability-metric").value;
  const comparisons = data.stability.filter(row => row.kind === comparison);
  const acrossSplits = comparison === "IID vs Non-IID";
  const groups = {};
  for (const row of comparisons) {
    // The right model supplies the privacy setting in all three comparison modes.
    const model = models.get(row.right);
    (groups[model.privacy_label] ??= {})[acrossSplits ? "paired" : model.mode] = row[metric];
  }
  const series = acrossSplits ? {paired: "IID vs Non-IID"} : federatedSeries;
  renderStudyChart(byId("stability-chart"), groups, series, {format: formatPercent, percentage: true});

  byId("stability-description").textContent = metric === "local_top3"
    ? "Higher bars mean the explanations picked more of the same top three inputs for each profile."
    : "Higher bars mean the explanations picked more of the same top three inputs across the test set.";
  const context = {
    "Repeat runs": "This compares explanations from training the same setup more than once.",
    "Privacy vs no DP": "This compares each setup’s explanations with its explanations before adding privacy.",
    "IID vs Non-IID": "This compares explanations from clients with similar and different patient mixes at the same privacy setting."
  };
  const reference = comparison === "Privacy vs no DP" ? "Light" : "No added privacy";
  const strongest = groups.Strongest;
  const changes = Object.keys(series).map(key => strongest[key] - groups[reference][key]);
  let agreement;
  if (changes.every(change => Math.abs(change) < .0005)) {
    agreement = "The explanations agreed about as much";
  } else if (changes.every(change => change < 0)) {
    agreement = "The explanations had fewer top inputs in common";
  } else if (changes.every(change => change > 0)) {
    agreement = "The explanations had more top inputs in common";
  }
  const baselineLabel = reference === "Light" ? "light privacy" : "no added privacy";
  const takeaway = agreement
    ? agreement + " at the strongest privacy setting compared with " + baselineLabel + "."
    : "Agreement between the top inputs changed differently for the two client groups.";
  byId("stability-summary").textContent = context[comparison] + " " + takeaway;

  const rows = comparisons.map(row => {
    const left = modelName(models.get(row.left));
    const right = modelName(models.get(row.right));
    return [row.left === row.right ? left : left + " vs " + right,
      formatPercent(row.top3), formatScore(row.spearman), formatPercent(row.local_top3)];
  });
  renderTable(byId("agreement-table"),
    ["Comparison", "Global top feature match", "Full ranking agreement", "Per-profile top feature match"], rows);
}

function showPage() {
  if (location.hash === "#main") {
    byId("main").focus();
    return;
  }
  const hash = location.hash;
  const section = hash === "#about" ? "about" :
    hash === "#compare-graph" && !byId("profile-graph-button").hidden ? "graph" :
    ["#models", "#experiments", "#compare-predictions", "#study-charts", "#algorithm-comparison"].includes(hash) ? "models" : "overview";
  for (const name of ["overview", "models", "graph", "about"]) byId(name).hidden = name !== section;
  document.querySelectorAll("nav a").forEach(link => {
    if (link.hash === (section === "graph" ? "#compare-graph" : "#" + section)) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (section === "models") {
    renderComparison();
    renderPerformanceChart();
    renderPerformance();
    renderGlobal();
    renderStability();
  }
  if (hash === "#compare-predictions") focusSection("comparison-heading");
  else if (section === "graph") {
    focusSection("graph-heading");
    drawPredictionLines();
  }
  else if (hash === "#study-charts") focusSection("performance-heading");
  else if (hash === "#prediction-details" && submittedProfile) focusSection("explanation-heading");
  else window.scrollTo(0, 0);
}

buildFields();
buildModelMenus();
setupPredictionGraph();
for (const [key, {label}] of Object.entries(performanceMetrics)) {
  byId("performance-metric").add(new Option(label, key));
}
form.addEventListener("submit", event => { event.preventDefault(); predict(); });
form.addEventListener("input", () => clearPrediction("Select Show prediction to use the updated profile."));
form.addEventListener("reset", () => clearPrediction());
byId("compare-button").addEventListener("click", () => { location.hash = "compare-predictions"; });
byId("model-family").addEventListener("change", renderPerformance);
byId("performance-metric").addEventListener("change", renderPerformanceChart);
globalSelect.addEventListener("change", renderGlobal);
byId("agreement-kind").addEventListener("change", renderStability);
byId("stability-metric").addEventListener("change", renderStability);
document.querySelectorAll("[data-example]").forEach(button => button.addEventListener("click", () => {
  const profile = data.presets[button.dataset.example];
  data.inputs.forEach((field, index) => { byId(field.id).value = profile[index]; });
  clearPrediction("Example loaded. Select Show prediction when ready.");
}));
window.addEventListener("hashchange", showPage);
showPage();
