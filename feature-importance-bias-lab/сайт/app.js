"use strict";

const rows = window.CLEVELAND_RESULTS;
const runs = new Map();
for (const row of rows) {
  if (!runs.has(row.experiment_id)) runs.set(row.experiment_id, []);
  runs.get(row.experiment_id).push(row);
}
const methods = {
  mdi: { label: "MDI", score: "mdi", description: "Доля уменьшения нечистоты Джини в деревьях." },
  pi: { label: "Permutation Importance", score: "pi_mean", description: "Среднее падение ROC-AUC после 30 перемешиваний признака на тесте." },
  mdi_oob: { label: "MDI-OOB", score: "mdi_oob", description: "Средний знаковый вклад на записях вне обучающей выборки каждого дерева." },
};
const labels = {
  age: "Возраст", sex: "Пол", cp: "Тип боли в груди", trestbps: "Давление в покое",
  chol: "Холестерин", fbs: "Сахар натощак", restecg: "ЭКГ в покое",
  thalach: "Максимальный пульс", exang: "Стенокардия при нагрузке",
  oldpeak: "Депрессия сегмента ST", slope: "Наклон сегмента ST",
  ca: "Число крупных сосудов", thal: "Перфузия миокарда",
};
const baseline = runs.get("E00");
const number = (value, digits = 2) => value == null ? "—" : value.toLocaleString("ru-RU", {
  minimumFractionDigits: digits, maximumFractionDigits: digits,
});
const signed = (value, digits = 0) => value == null ? "—" : (value > 0 ? "+" : "") + number(value, digits);
const find = (id) => document.getElementById(id);
const parameters = new URLSearchParams(location.search);
let active = runs.has(parameters.get("experiment")) ? parameters.get("experiment") : "E00";
let method = Object.hasOwn(methods, parameters.get("method")) ? parameters.get("method") : "mdi";

function node(tag, content, className) {
  const element = document.createElement(tag);
  if (content != null) element.textContent = content;
  if (className) element.className = className;
  return element;
}

function runLabel(id) {
  const row = runs.get(id)[0];
  if (id === "E00") return "Базовая модель";
  const cardinality = "k = " + row.requested_cardinality;
  if (id.startsWith("N")) return cardinality;
  return cardinality + ", r = " + number(row.requested_correlation, 1);
}

function runLink(id, sidebar) {
  const link = node("a", null, sidebar ? "run-link" : "");
  link.href = "?experiment=" + id;
  link.dataset.experiment = id;
  if (sidebar) {
    link.append(node("b", id), node("span", runLabel(id)));
    link.setAttribute("aria-label", id + ", " + runLabel(id));
  } else {
    link.textContent = id;
  }
  return link;
}

function renderNavigation() {
  const ids = [...runs.keys()];
  const groups = [
    ["Контроль", ["E00"]],
    ["Связь с возрастом", ids.filter((id) => id.startsWith("E") && id !== "E00")],
    ["Независимый шум", ids.filter((id) => id.startsWith("N"))],
  ];
  for (const [label, group] of groups) {
    const section = node("section", null, "nav-group");
    const list = node("div");
    list.append(...group.map((id) => runLink(id, true)));
    section.append(node("h2", label), list);
    find("experiments").append(section);
  }
}

function renderMetrics(row) {
  const definitions = [
    ["ROC-AUC", 1, 4], ["Accuracy", 100, 1], ["Recall", 100, 1], ["F1-score", 1, 4],
  ];
  const entries = definitions.map(([label, multiplier, digits]) => {
    const card = node("div", null, "metric");
    const unit = multiplier === 100 ? " %" : "";
    const delta = (row[label] - baseline[0][label]) * multiplier;
    const deltaUnit = multiplier === 100 ? " п. п." : "";
    card.append(
      node("span", label),
      node("strong", number(row[label] * multiplier, digits) + unit),
      node("small", active === "E00" ? "Контрольный запуск" : signed(delta, digits) + deltaUnit + " к E00"),
    );
    return card;
  });
  find("metrics").replaceChildren(...entries);
}

function renderImportance(data) {
  const selected = methods[method];
  const ordered = [...data].sort((a, b) => a[method + "_rank"] - b[method + "_rank"]);
  const low = Math.min(0, ...ordered.map((row) => row[selected.score]));
  const high = Math.max(0, ...ordered.map((row) => row[selected.score]));
  const range = high - low || 1;
  const position = (value) => (value - low) / range * 100;
  const zero = position(0);
  const scale = node("div", null, "chart-scale");
  const ticks = node("div", null, "chart-ticks");
  const origin = node("span", "0", "tick tick-origin");
  if (zero === 0) origin.classList.add("tick-min");
  else if (zero === 100) origin.classList.add("tick-max");
  else origin.style.left = zero + "%";
  ticks.append(origin);
  if (low < 0 && zero >= 22) {
    ticks.append(node("span", number(low, 4), "tick tick-min"));
  }
  if (high > 0 && zero <= 78) {
    ticks.append(node("span", number(high, 4), "tick tick-max"));
  }
  scale.append(ticks);

  const bars = ordered.map((row) => {
    const value = row[selected.score];
    const name = labels[row.feature] ?? (active.startsWith("N") ? "Шумовой признак" : "Синтетический признак");
    const item = node("div", null, "bar-row");
    const label = node("span", name, "feature");
    label.title = row.feature;
    const track = node("span", null, "bar-track");
    track.setAttribute("aria-hidden", "true");
    const axis = node("span", null, "bar-zero");
    axis.style.left = zero + "%";
    const bar = node("span", null, "bar");
    bar.classList.toggle("negative", value < 0);
    bar.style.left = Math.min(zero, position(value)) + "%";
    bar.style.width = Math.abs(position(value) - zero) + "%";
    track.append(axis, bar);
    const score = node("span", number(value, 4), "value");
    item.append(label, track, score);
    return item;
  });
  find("method-description").textContent = selected.description;
  find("chart").replaceChildren(scale, ...bars);
  find("chart-note").textContent = low < 0
    ? "Отрицательные оценки идут от нуля влево, положительные — вправо."
    : "Положительные оценки идут от нуля вправо.";
}

function renderStability(row, age) {
  const values = [
    ["Средний абсолютный сдвиг рангов", number(row[method + "_mean_absolute_rank_shift"], 2) + " места"],
    ["Корреляция Спирмена к E00", number(row[method + "_spearman"], 3)],
  ];
  find("stability").replaceChildren(...values.map(([label, metric]) => {
    const pair = node("div");
    pair.append(node("dt", label), node("dd", metric));
    return pair;
  }));
  const currentRank = number(age[method + "_rank"], 0);
  const ageShift = signed(age[method + "_rank_shift"], 0);
  const detail = find("age-detail");
  detail.replaceChildren(
    node("strong", "Возраст (age)"),
    node("p", "Ранг среди всех признаков — " + currentRank + ". Сдвиг среди исходных признаков — " + ageShift + "."),
  );
}

function renderOverview() {
  const items = [...runs.entries()].map(([id, data]) => {
    const row = data[0];
    const item = node("tr", null, id === active ? "selected" : "");
    const first = node("td");
    first.append(runLink(id, false));
    item.append(first);
    const categories = row.train_cardinality == null ? "—" : row.train_cardinality + " / " + row.test_cardinality;
    const values = [
      categories, number(row.test_correlation_with_age, 3),
      number(row["ROC-AUC"], 4), number(row.Recall * 100, 1) + " %",
      number(row[method + "_mean_absolute_rank_shift"], 2),
    ];
    item.append(...values.map((value) => node("td", value)));
    return item;
  });
  find("overview-rows").replaceChildren(...items);
}

function render() {
  const data = runs.get(active);
  const row = data[0];
  find("experiment-code").textContent = active;
  find("experiment-title").textContent = active === "E00" ? "Базовый эксперимент" :
    active.startsWith("N") ? "Контроль с независимым шумом" : "Признак, связанный с возрастом";
  const detail = active === "E00" ? "13 исходных признаков Cleveland. Точка отсчёта для остальных запусков." :
    "Категорий на обучении / тесте — " + row.train_cardinality + " / " + row.test_cardinality +
    ". Связь с возрастом на тесте — " + number(row.test_correlation_with_age, 3) + ".";
  find("experiment-description").textContent = detail;
  renderMetrics(row);
  renderImportance(data);
  renderStability(row, data.find((entry) => entry.feature === "age"));
  renderOverview();
  for (const link of document.querySelectorAll("[data-experiment]")) {
    if (link.dataset.experiment === active) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  }
  for (const button of find("methods").children) {
    button.setAttribute("aria-pressed", String(button.dataset.method === method));
  }
  find("status").textContent = active + ", " + methods[method].label;
}

function select(id, metric) {
  active = id;
  method = metric;
  const url = new URL(location.href);
  url.searchParams.set("experiment", active);
  url.searchParams.set("method", method);
  try { history.replaceState(null, "", url); } catch { /* Local file previews still work. */ }
  render();
}

renderNavigation();
for (const [key, spec] of Object.entries(methods)) {
  const button = node("button", spec.label);
  button.type = "button";
  button.dataset.method = key;
  button.addEventListener("click", () => select(active, key));
  find("methods").append(button);
}
document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-experiment]");
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
  event.preventDefault();
  const fromTable = link.closest("#overview");
  select(link.dataset.experiment, method);
  if (fromTable) {
    const title = find("experiment-title");
    title.tabIndex = -1;
    title.focus();
  }
});
render();
