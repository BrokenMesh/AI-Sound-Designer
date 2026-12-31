import { openEditor, editorOpen } from "/editor.js";

export const find = (selector, root = document) => root.querySelector(selector);

export function make(tag, settings = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(settings)) {
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key in node && key !== "list") node[key] = value;
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

export async function ask(path, body) {
  const options = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const reply = await fetch(path, options);
  const data = await reply.json();
  if (!reply.ok) throw new Error((data.problems || ["The tool does not answer"]).join("\n"));
  return data;
}

const state = { board: null, feedback: null, place: 0, last: null, rows: new Map() };
const player = { context: null, sounds: new Map(), active: null };

async function loadSound(key) {
  if (!player.sounds.has(key)) {
    player.sounds.set(key, fetch(`/audio/${key}.wav`).then((reply) => reply.arrayBuffer()).then((data) => player.context.decodeAudioData(data)));
  }
  return player.sounds.get(key);
}

export function stop() {
  if (!player.active) return;
  const { source, frame, ended } = player.active;
  player.active = null;
  cancelAnimationFrame(frame);
  source.onended = null;
  try { source.stop(); } catch { /* already stopped */ }
  ended();
}

export async function play(render, { onplace = () => {}, onend = () => {}, from = 0 } = {}) {
  stop();
  if (!render || render.problems) return;
  player.context ??= new AudioContext();
  await player.context.resume();
  const buffer = await loadSound(render.key);
  stop();

  const source = player.context.createBufferSource();
  const volume = player.context.createGain();
  source.buffer = buffer;
  source.loop = find("#loop").checked;
  volume.gain.value = find("#match").checked ? Math.min(1, 10 ** ((quietest() - render.loudness) / 20)) : 1;
  source.connect(volume).connect(player.context.destination);

  const started = player.context.currentTime - from * buffer.duration;
  const active = { source, frame: 0, ended: () => { onplace(null); onend(); } };
  player.active = active;
  source.onended = () => { if (player.active === active) { player.active = null; cancelAnimationFrame(active.frame); active.ended(); } };
  source.start(0, from * buffer.duration);

  const follow = () => {
    if (player.active !== active) return;
    onplace(((player.context.currentTime - started) % buffer.duration) / buffer.duration);
    active.frame = requestAnimationFrame(follow);
  };
  follow();
}

function decision() { return state.board.decisions[state.place]; }

function quietest() {
  const levels = decision().variants.map((variant) => variant.render.loudness).filter((level) => level > -60);
  return levels.length ? Math.max(Math.min(...levels), -30) : -20;
}

function answerOf(id = decision().id) {
  return state.feedback.decisions[id] ??= { chosen: [], note: "", more: false, variants: {} };
}

function entryOf(variant) { return answerOf().variants[variant.id] ??= { note: "", rating: 0 }; }

let saving;
function save() {
  clearTimeout(saving);
  find("#saved").textContent = "Saving";
  saving = setTimeout(async () => {
    try {
      await ask("/api/feedback", state.feedback);
      find("#saved").textContent = "All notes saved";
    } catch {
      find("#saved").textContent = "Not saved. Is the tool still running?";
    }
  }, 300);
}

const LOW = [36, 84, 150], MIDDLE = [120, 60, 130], HIGH = [226, 112, 40];
function toneColor(tone) {
  const [a, b, u] = tone < 0.5 ? [LOW, MIDDLE, tone * 2] : [MIDDLE, HIGH, tone * 2 - 1];
  return `rgb(${a.map((value, index) => Math.round(value + (b[index] - value) * u)).join()})`;
}

export function drawWave(canvas, render, share = 1, place = null) {
  const ratio = devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !render || render.problems) return;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const pen = canvas.getContext("2d");
  pen.scale(ratio, ratio);

  const used = Math.max(6, width * share), count = render.low.length, middle = height / 2;
  pen.fillStyle = "#e6eaee";
  pen.fillRect(0, middle - 0.5, width, 1);
  for (let x = 0; x < used; x++) {
    const first = Math.floor(x / used * count), last = Math.max(first + 1, Math.ceil((x + 1) / used * count));
    const top = Math.max(...render.high.slice(first, last)), bottom = Math.min(...render.low.slice(first, last));
    pen.fillStyle = toneColor(render.tones[first]);
    pen.fillRect(x, middle - top * middle, 1, Math.max(1, (top - bottom) * middle));
  }
  if (place !== null) {
    pen.fillStyle = "#16202b";
    pen.fillRect(Math.min(used * place, width - 2), 0, 2, height);
  }
}

function drawRail() {
  state.warned = false;
  find("#finish").textContent = "Send to AI";
  const nav = find("#decisions");
  nav.replaceChildren();
  let group = null, decided = 0;
  state.board.decisions.forEach((item, index) => {
    if (item.group !== group && item.group) nav.append(make("h3", {}, item.group));
    group = item.group;
    const answer = state.feedback.decisions[item.id] || { chosen: [] };
    const names = item.variants.filter((variant) => (answer.chosen || []).includes(variant.id)).map((variant) => variant.name);
    decided += names.length || answer.more ? 1 : 0;
    nav.append(make("button", { "aria-current": String(index === state.place), onclick: () => show(index) },
      item.title, make("small", {}, answer.more ? "New variants wanted" : names.join(", ") || "Open"), make("span", { class: "mark" }, names.length ? "✓" : answer.more ? "↻" : "")));
  });
  find("#progress").textContent = `${decided} of ${state.board.decisions.length} decided`;
}

function choose(variant) {
  const answer = answerOf(), limit = decision().pick;
  if (answer.chosen.includes(variant.id)) answer.chosen = answer.chosen.filter((id) => id !== variant.id);
  else answer.chosen = [...answer.chosen, variant.id].slice(-limit);
  if (answer.chosen.length) answer.more = false;
  find("#more").checked = answer.more;
  refresh();
  save();
}

function rate(variant, value) {
  const entry = entryOf(variant);
  entry.rating = entry.rating === value ? 0 : value;
  refresh();
  save();
}

function refresh() {
  const answer = answerOf();
  for (const [id, row] of state.rows) {
    const chosen = answer.chosen.includes(id), entry = answer.variants[id] || {};
    row.node.classList.toggle("chosen", chosen);
    row.choose.textContent = chosen ? "Chosen" : "Choose";
    row.choose.setAttribute("aria-pressed", chosen);
    row.like.setAttribute("aria-pressed", entry.rating === 1);
    row.dislike.setAttribute("aria-pressed", entry.rating === -1);
    row.edit.setAttribute("aria-pressed", editorOpen() === id);
  }
  drawRail();
}

function playVariant(variant, onend, from = 0) {
  const row = state.rows.get(variant.id);
  if (!row) return;
  state.last = variant;
  play(variant.render, {
    from, onend: () => { row.node.classList.remove("playing"); onend?.(); },
    onplace: (place) => { row.node.classList.toggle("playing", place !== null); drawWave(row.wave, variant.render, row.share, place); },
  });
}

function playAll(index = 0) {
  const variants = decision().variants.filter((variant) => !variant.render.problems), here = state.place;
  if (index >= variants.length) return;
  find("#loop").checked = false;
  let finished = false;
  playVariant(variants[index], () => {
    if (finished || state.place !== here) return;
    finished = true;
    if (!player.active) setTimeout(() => { if (!player.active && state.place === here) playAll(index + 1); }, 350);
  });
}

async function edit(variant) {
  stop();
  document.body.classList.add("editing");
  await openEditor(variant, {
    onsaved: async (created) => {
      state.board = await ask("/api/board").then((board) => ({ ...board, feedback: undefined }));
      const answer = answerOf();
      answer.chosen = [...answer.chosen.filter((id) => id !== variant.id), created.id].slice(-decision().pick);
      show(state.place, true);
      save();
    },
    onclosed: () => { document.body.classList.remove("editing"); show(state.place, true); },
  });
  show(state.place, true);
}

function variantRow(variant, index, longest) {
  const entry = answerOf().variants[variant.id] || {};
  const share = (variant.render.seconds || 0) / longest;
  const row = { share };
  const note = make("textarea", { class: "note", rows: 2, value: entry.note || "", hidden: !entry.note, placeholder: "What should be different?", "aria-label": `Note for ${variant.name}`,
    oninput: () => { entryOf(variant).note = note.value; save(); } });

  row.wave = make("canvas", { class: "wave", title: "Click to play from here", onclick: (event) => playVariant(variant, null, Math.min(0.98, event.offsetX / Math.max(1, row.wave.clientWidth * share))) });
  row.like = make("button", { class: "quiet", title: "Good direction", "aria-label": "Good direction", onclick: () => rate(variant, 1) }, "👍");
  row.dislike = make("button", { class: "quiet", title: "Wrong direction", "aria-label": "Wrong direction", onclick: () => rate(variant, -1) }, "👎");
  row.edit = make("button", { onclick: () => edit(variant) }, "Edit");
  row.choose = make("button", { class: "choose", onclick: () => choose(variant) }, "Choose");
  row.note = () => { note.hidden = false; note.focus(); };

  const tag = variant.editedFrom ? "Your edit" : variant.fresh ? "New" : "";
  const source = variant.editedFrom || variant.basedOn;
  const details = [variant.description, source ? `Based on ${source.replace(".sound.yaml", "")}` : ""].filter(Boolean).join(". ");
  row.node = make("li", { class: "variant" },
    make("button", { class: "play", "aria-label": `Play ${variant.name}`, onclick: () => playVariant(variant) }, String(index + 1)),
    make("div", { class: "text" }, make("h3", {}, variant.name, tag ? make("span", { class: "tag" }, tag) : null), make("p", {}, details || (variant.render.words || []).slice(0, 4).join(", "))),
    row.wave,
    make("div", { class: "actions" }, row.like, row.dislike, make("button", { onclick: row.note }, "Note"), row.edit, row.choose),
    note, variant.render.problems ? make("p", { class: "problems" }, variant.render.problems.join("\n")) : null);
  state.rows.set(variant.id, row);
  return row.node;
}

function show(index, stay = false) {
  stop();
  state.place = Math.max(0, Math.min(index, state.board.decisions.length - 1));
  const item = decision(), answer = answerOf();
  if (!stay) { state.last = null; find("#main").scrollTop = 0; }

  find("#group").textContent = item.group;
  find("#title").textContent = item.title;
  find("#context").textContent = item.context;
  find("#message").textContent = item.message || state.board.message;
  find("#images").replaceChildren(...item.images.map((source) => make("img", { src: source, alt: item.title })));
  find("#decision-note").value = answer.note || "";
  find("#more").checked = Boolean(answer.more);

  const longest = Math.max(0.05, ...item.variants.map((variant) => variant.render.seconds || 0));
  state.rows.clear();
  find("#variants").replaceChildren(...item.variants.map((variant, place) => variantRow(variant, place, longest)));
  refresh();
  redraw();
}

function redraw() {
  if (!state.board) return;
  for (const variant of decision().variants) {
    const row = state.rows.get(variant.id);
    if (row) drawWave(row.wave, variant.render, row.share);
  }
}

function onKey(event) {
  if (event.target.closest("textarea, input, select, #editor") || event.ctrlKey || event.metaKey || event.altKey) return;
  const variants = decision().variants, digit = Number(event.key);
  const actions = {
    " ": () => player.active ? stop() : playVariant(state.last || variants[0]),
    Enter: () => state.last && choose(state.last), e: () => state.last && edit(state.last), n: () => state.last && state.rows.get(state.last.id).note(),
    ArrowDown: () => show(state.place + 1), ArrowRight: () => show(state.place + 1), ArrowUp: () => show(state.place - 1), ArrowLeft: () => show(state.place - 1),
  };
  const action = digit >= 1 && variants[digit - 1] ? () => playVariant(variants[digit - 1]) : event.key === "0" && variants[9] ? () => playVariant(variants[9]) : actions[event.key];
  if (!action || (event.target.closest("button") && [" ", "Enter"].includes(event.key) && !state.last)) return;
  event.preventDefault();
  action();
}

async function finish() {
  const left = state.board.decisions.filter((item) => { const answer = state.feedback.decisions[item.id]; return !answer || (!answer.chosen.length && !answer.more && !answer.note); });
  if (left.length && !state.warned) {
    state.warned = true;
    find("#finish").textContent = "Send anyway";
    find("#saved").textContent = `Still open: ${left.map((item) => item.title).join(", ")}`;
    return;
  }
  clearTimeout(saving);
  try {
    await ask("/api/finish", state.feedback);
    stop();
    find("#done").hidden = false;
  } catch (error) {
    find("#saved").textContent = `Not sent: ${error.message}`;
  }
}

async function start() {
  state.board = await ask("/api/board");
  state.feedback = { note: "", decisions: {}, ...state.board.feedback };
  document.title = state.board.title;
  find("#board-title").textContent = state.board.title;
  find("#board-note").value = state.feedback.note || "";

  find("#board-note").addEventListener("input", (event) => { state.feedback.note = event.target.value; save(); });
  find("#decision-note").addEventListener("input", (event) => { answerOf().note = event.target.value; save(); });
  find("#more").addEventListener("change", (event) => { answerOf().more = event.target.checked; if (event.target.checked) answerOf().chosen = []; refresh(); save(); });
  find("#play-all").addEventListener("click", () => playAll());
  find("#loop").addEventListener("change", stop);
  find("#finish").addEventListener("click", finish);
  addEventListener("keydown", onKey);
  new ResizeObserver(redraw).observe(find("#main"));
  show(0);
}

start().catch((error) => { find("#main").textContent = `The board could not be loaded: ${error.message}`; });
