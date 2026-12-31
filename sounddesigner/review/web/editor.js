import { ask, drawWave, find, make, play, stop } from "/app.js";

const work = { variant: null, sound: null, original: null, render: null, handlers: {}, open: new Set(), text: false, turn: 0, drafts: new Map() };
let units = null, waiting = null;

export const editorOpen = () => work.variant?.id ?? null;

const copy = (value) => structuredClone(value);
const named = (list) => Object.fromEntries(list.map((item) => [item.name, item]));
const isMap = (value) => value !== null && typeof value === "object" && !Array.isArray(value);

export async function openEditor(variant, handlers) {
  if (work.variant) work.drafts.set(work.variant.id, work.sound);
  units ??= await ask("/api/units").then((data) => ({ ...data, synth: named(data.synths), effect: named(data.effects), preset: named(data.presets) }));
  const { sound } = await ask(`/api/sound?id=${encodeURIComponent(variant.id)}`);
  Object.assign(work, { variant, original: copy(sound), sound: work.drafts.get(variant.id) || copy(sound), render: variant.render, handlers, open: new Set(["knobs", "layers.0"]), text: false });
  build();
  if (work.drafts.has(variant.id)) changed(false);
}

function close() {
  stop();
  work.variant = null;
  find("#editor").hidden = true;
  work.handlers.onclosed();
}

const isChanged = () => JSON.stringify(work.sound) !== JSON.stringify(work.original);

function build() {
  const panel = find("#editor");
  panel.hidden = false;
  const name = make("input", { type: "text", id: "edit-name", value: `${work.variant.name.replace(/ \(edit\)$/, "")} (edit)`, "aria-label": "Name of the new variant" });
  panel.replaceChildren(
    make("header", {},
      make("div", { class: "row" }, make("div", { class: "grow" }, name), make("button", { class: "primary", id: "edit-save", onclick: store }, "Save as variant"), make("button", { onclick: close }, "Close")),
      make("canvas", { class: "wave", id: "edit-wave", onclick: () => listen(work.render) }),
      make("div", { class: "row" },
        make("button", { onclick: () => listen(work.render) }, "Play edit"), make("button", { onclick: () => listen(work.variant.render) }, "Play original"),
        make("label", {}, make("input", { type: "checkbox", id: "edit-auto", checked: true }), " Auto play"),
        make("button", { class: "quiet", onclick: reset }, "Undo all"),
        make("button", { class: "quiet", id: "edit-mode", onclick: switchMode }, "Show text")),
      make("p", { class: "status", id: "edit-status", role: "status" })),
    make("div", { class: "body", id: "edit-body" }));
  fill();
  requestAnimationFrame(() => drawWave(find("#edit-wave"), work.render));
}

function listen(render) {
  play(render, { onplace: (place) => { if (work.variant && render === work.render) drawWave(find("#edit-wave"), render, 1, place); } });
}

function reset() {
  work.sound = copy(work.original);
  fill();
  changed();
}

async function switchMode() {
  if (work.text && !(await readText())) return;
  work.text = !work.text;
  find("#edit-mode").textContent = work.text ? "Show controls" : "Show text";
  await fill();
}

async function readText() {
  try {
    work.sound = (await ask("/api/parse", { text: find("#edit-text").value })).sound;
    return true;
  } catch (error) {
    tell(error.message, true);
    return false;
  }
}

function tell(text, bad = false) {
  const status = find("#edit-status");
  if (!status) return;
  status.textContent = text;
  status.classList.toggle("bad", bad);
}

function changed(sounding = true) {
  clearTimeout(waiting);
  tell("Calculating");
  waiting = setTimeout(async () => {
    const turn = ++work.turn, variant = work.variant;
    if (!variant) return;
    try {
      const render = await ask("/api/render", { id: variant.id, sound: work.sound });
      if (turn !== work.turn || work.variant !== variant) return;
      if (render.problems) return tell(render.problems.join("\n"), true);
      work.render = render;
      drawWave(find("#edit-wave"), render);
      tell([`${render.seconds.toFixed(2)} s`, ...render.words.slice(1, 4), ...render.warnings].join(", "));
      if (sounding && find("#edit-auto").checked) listen(render);
    } catch (error) {
      tell(error.message, true);
    }
  }, 220);
}

async function store() {
  if (work.text && !(await readText())) return;
  if (!isChanged()) return tell("Nothing changed yet. Move a control first.", true);
  try {
    const created = await ask("/api/save", { id: work.variant.id, sound: work.sound, name: find("#edit-name").value.trim() || work.variant.name });
    const handlers = work.handlers;
    work.drafts.delete(work.variant.id);
    work.variant = null;
    find("#editor").hidden = true;
    document.body.classList.remove("editing");
    await handlers.onsaved(created);
  } catch (error) {
    tell(error.message, true);
  }
}

async function fill() {
  const body = find("#edit-body"), top = body.scrollTop;
  if (work.text) {
    const { text } = await ask("/api/text", { sound: work.sound });
    body.replaceChildren(make("textarea", { class: "source", id: "edit-text", value: text, spellcheck: false, "aria-label": "Sound as text", oninput: async () => { if (await readText()) changed(); } }));
    return;
  }
  body.replaceChildren(...[knobsPart(work.sound), ...layerParts(work.sound, "layers"), addLayer(work.sound), effectsPart(work.sound, "effects", "Effects on everything"), soundPart()].filter(Boolean));
  body.scrollTop = top;
}

function part(key, title, kind, buttons, ...content) {
  return make("details", { class: "part", open: work.open.has(key), ontoggle: (event) => event.target.open ? work.open.add(key) : work.open.delete(key) },
    make("summary", {}, make("span", { class: "grow" }, title, kind ? make("span", { class: "kind" }, kind) : null), ...buttons), ...content);
}

function small(text, title, action, pressed) {
  const settings = { title, "aria-label": title, onclick: (event) => { event.preventDefault(); action(); } };
  if (pressed !== undefined) settings["aria-pressed"] = pressed;
  return make("button", settings, text);
}

const tidy = (value) => Number(Number(value).toPrecision(4));

function slider(label, title, value, low, high, log, write, whole = false) {
  const bend = log && low > 0;
  const toPlace = (number) => bend ? Math.log(number / low) / Math.log(high / low) : (number - low) / (high - low);
  const toNumber = (place) => { const number = bend ? low * (high / low) ** place : low + (high - low) * place; return whole ? Math.round(number) : tidy(number); };
  const field = make("input", { type: "number", value: tidy(value), step: "any", min: low, max: high, "aria-label": label,
    onchange: () => { const number = Math.min(high, Math.max(low, Number(field.value))); field.value = number; bar.value = toPlace(number); write(number); } });
  const bar = make("input", { type: "range", min: 0, max: 1, step: 0.002, value: toPlace(value), "aria-label": label, oninput: () => { field.value = toNumber(Number(bar.value)); write(Number(field.value)); } });
  return make("label", { class: "control", title }, make("span", {}, label), bar, field);
}

function textField(label, title, value, write) {
  const plain = typeof value === "string";
  const field = make("input", { type: "text", value: plain ? value : JSON.stringify(value), onchange: () => {
    if (plain) return write(field.value);
    try { write(JSON.parse(field.value)); } catch { tell(`${label}: write it like ${JSON.stringify(value)}`, true); }
  } });
  return make("label", { class: "control wide", title }, make("span", {}, label), field);
}

function workRange(param, value) {
  if (param.unit === "Hz") return [Math.max(param.low || 20, 20), param.high];
  const reach = Math.max(Math.abs(value) * 4, Math.abs(Number(param.default) || 0) * 4, 1);
  return [Math.max(param.low, -reach), Math.min(param.high, reach)];
}

function control(param, holder, after = () => {}) {
  const value = holder[param.name] ?? param.default;
  const title = `${param.text}${param.unit ? ` (${param.unit})` : ""}`;
  const write = (next) => { holder[param.name] = next; after(); changed(); };

  const label = param.unit && param.unit.length < 7 ? `${param.name}, ${param.unit}` : param.name;

  if (typeof value === "string" && value.startsWith("=")) return [textField(param.name, `${title}, follows a knob`, value, write)];
  if (param.kind === "flag") {
    return [make("label", { class: "control check", title }, make("span", {}, param.name), make("input", { type: "checkbox", checked: value, onchange: (event) => write(event.target.checked) }))];
  }
  if (param.kind === "choice") {
    const menu = make("select", { onchange: () => write(menu.value) }, ...param.choices.map((option) => make("option", { value: option, selected: option === value }, option)));
    return [make("label", { class: "control wide", title }, make("span", {}, param.name), menu)];
  }
  if (param.kind === "number" || param.kind === "whole") {
    if (typeof value === "number") return [slider(label, title, value, ...workRange(param, value), param.unit === "Hz", write, param.kind === "whole")];
    if (isMap(value)) return motion(param, value, title);
  }
  return [textField(param.name, title, value, write)];
}

function motion(param, value, title) {
  const rows = [];
  for (const [key, inner] of Object.entries(value)) {
    if (["from", "to", "value"].includes(key) && typeof inner === "number") {
      rows.push(slider(`${param.name} ${key === "value" ? "" : key}`, title, inner, ...workRange(param, inner), param.unit === "Hz", (next) => { value[key] = next; changed(); }));
    } else if (["time", "delay"].includes(key) && typeof inner === "number") {
      rows.push(slider(`${param.name} ${key}`, `${title}, seconds`, inner, 0, Math.max(1, inner * 3), false, (next) => { value[key] = next; changed(); }));
    } else if (["lfo", "wobble"].includes(key) && isMap(inner)) {
      for (const [name, high] of [["rate", 40], ["depth", param.unit === "Hz" ? 24 : Math.max(1, Math.abs(inner.depth) * 3)]]) {
        if (typeof inner[name] === "number") rows.push(slider(`${param.name} ${key} ${name}`, `${title}, ${key} ${name}`, inner[name], name === "rate" ? 0.05 : 0, Math.max(high, inner[name]), name === "rate", (next) => { inner[name] = next; changed(); }));
      }
    } else {
      rows.push(textField(`${param.name} ${key}`, title, inner, (next) => { value[key] = next; changed(); }));
    }
  }
  return rows;
}

function knobRows(known, read, write) {
  return Object.entries(known).map(([name, knob]) => {
    const value = read(name) ?? knob.value;
    if (typeof value === "number" && "low" in knob) return slider(name, knob.text || name, value, knob.low, knob.high, knob.low > 0 && knob.high / knob.low > 8, (next) => { write(name, next); changed(); });
    return textField(name, knob.text || name, value, (next) => { write(name, next); changed(); });
  });
}

function knobsPart(sound) {
  if (!sound.knobs) return null;
  const known = Object.fromEntries(Object.entries(sound.knobs).map(([name, knob]) => {
    if (isMap(knob) && "value" in knob) return [name, knob];
    return [name, typeof knob === "number" ? { value: knob, low: 0, high: Math.max(1, knob * 2) } : { value: knob }];
  }));
  return part("knobs", "Main controls", "", [], ...knobRows(known, () => undefined, (name, value) => {
    sound.knobs[name] = isMap(sound.knobs[name]) && "value" in sound.knobs[name] ? { ...sound.knobs[name], value } : value;
  }));
}

function soundPart() {
  const known = named(units.sound);
  const another = () => { work.sound.seed = Math.floor(Math.random() * 100000) + 1; fill(); changed(); };
  return part("sound", "Whole sound", "", [], make("div", { class: "row" }, make("button", { onclick: another, title: "Same settings, other random details" }, "Another random take")),
    ...["duration", "loop", "fade_out"].flatMap((name) => control({ ...known[name], high: { duration: 20, loop: 5, fade_out: 5 }[name] }, work.sound)));
}

function layerParts(holder, path) {
  return (holder.layers || []).map((layer, index) => layerPart(holder, layer, index, `${path}.${index}`));
}

function layerPart(holder, layer, index, key) {
  const source = layer.source, unit = units.synth[source.type];
  const kind = source.type === "preset" ? source.name : source.type;
  const again = () => { fill(); changed(); };
  const buttons = [
    small("Mute", "Leave this layer out", () => { layer.mute ? delete layer.mute : layer.mute = true; again(); }, Boolean(layer.mute)),
    small("Solo", "Hear only this layer", () => { layer.solo ? delete layer.solo : layer.solo = true; again(); }, Boolean(layer.solo)),
    small("Remove", "Remove this layer", () => { holder.layers.splice(index, 1); again(); }),
  ];

  const content = named(units.layer);
  const rows = ["gain", "pitch", "start", "length", "pan"].filter((name) => content[name]).flatMap((name) => control(name === "gain" ? { ...content.gain, low: -48, high: 24 } : content[name], layer));
  const parts = [];

  if (source.type === "preset") {
    const known = units.preset[source.name]?.knobs || {};
    parts.push(...knobRows(known, (name) => source.knobs?.[name], (name, value) => { source.knobs = { ...source.knobs, [name]: value }; }));
    parts.push(make("div", { class: "row" }, make("button", { onclick: async () => { Object.assign(layer, (await ask("/api/unpack", { layer })).layer); again(); } }, "Open building block in single layers")));
  } else if (source.type === "group") {
    parts.push(...layerParts(source, key), addLayer(source));
  } else if (unit) {
    parts.push(...unit.params.flatMap((param) => control(param, source)));
  }

  parts.push(make("h4", {}, "Volume, pitch and position"), ...rows, make("h4", {}, "Volume over time"));
  if (layer.env) parts.push(...units.env.filter((param) => param.name !== "points" || layer.env.points).flatMap((param) => control(param, layer.env)));
  else parts.push(make("div", { class: "row" }, make("button", { onclick: () => { layer.env = { attack: 0.005, decay: 0.4 }; again(); } }, "Add envelope")));
  if (layer.repeat) parts.push(make("h4", {}, "Repeat"), ...units.repeat.filter((param) => param.kind !== "list" || layer.repeat[param.name]).flatMap((param) => control(param, layer.repeat)));
  parts.push(effectsPart(layer, `${key}.effects`, "Effects"));
  return part(key, layer.name || kind, layer.name && layer.name !== kind ? kind : "", buttons, ...parts);
}

function effectsPart(holder, key, title) {
  const again = () => { if (!holder.effects?.length) delete holder.effects; fill(); changed(); };
  const parts = (holder.effects || []).map((raw, index) => part(`${key}.${index}`, raw.type, "", [
    small("Off", "Bypass this effect", () => { raw.skip ? delete raw.skip : raw.skip = true; again(); }, Boolean(raw.skip)),
    small("Up", "Move up", () => { if (index) { holder.effects.splice(index - 1, 0, holder.effects.splice(index, 1)[0]); again(); } }),
    small("Remove", "Remove this effect", () => { holder.effects.splice(index, 1); again(); }),
  ], ...(units.effect[raw.type]?.params || []).flatMap((param) => control(param, raw))));

  const menu = make("select", { "aria-label": "Add effect", onchange: () => {
    holder.effects = [...(holder.effects || []), { type: menu.value }];
    work.open.add(`${key}.${holder.effects.length - 1}`);
    again();
  } }, make("option", { value: "" }, "Add effect"), ...grouped(units.effects));
  return make("div", {}, make("h4", {}, title), ...parts, make("div", { class: "add" }, menu));
}

function grouped(list) {
  const groups = new Map();
  for (const item of list) groups.set(item.group, [...(groups.get(item.group) || []), item]);
  return [...groups].map(([label, entries]) => make("optgroup", { label }, ...entries.map((item) => make("option", { value: item.name, title: item.text }, `${item.name}: ${item.text.slice(0, 70)}`))));
}

function addLayer(holder) {
  const box = make("div", { class: "add" });
  const add = (source, name) => { holder.layers.push({ name, source, gain: -6 }); fill(); changed(); };
  const menu = make("select", { "aria-label": "Add layer", onchange: () => {
    const [kind, name] = menu.value.split("/");
    if (kind === "library") { menu.value = ""; return box.append(libraryBox(add)); }
    add(kind === "preset" ? { type: "preset", name } : { type: name }, name);
  } }, make("option", { value: "" }, "Add layer"), make("option", { value: "library/" }, "Recording from the sound library"),
  ...grouped(units.presets.map((item) => ({ ...item, group: `Building block, ${item.group}` }))), ...grouped(units.synths.filter((item) => !["preset", "group", "sample"].includes(item.name)).map((item) => ({ ...item, group: `Synth, ${item.group}` }))));
  for (const option of menu.querySelectorAll("optgroup option")) option.value = `${option.parentNode.label.startsWith("Building") ? "preset" : "synth"}/${option.value}`;
  box.append(menu);
  return box;
}

function libraryBox(add) {
  const list = make("ul", { class: "found" });
  let typing;
  const field = make("input", { type: "text", placeholder: "Search recordings, for example: door metal", "aria-label": "Search recordings", oninput: () => {
    clearTimeout(typing);
    typing = setTimeout(async () => {
      const found = await ask(`/api/library?q=${encodeURIComponent(field.value)}`);
      list.replaceChildren(...found.map((item) => make("li", {}, make("span", { title: item.id }, item.id.split("/").pop()), `${item.seconds} s`,
        make("button", { onclick: async () => {
          tell("Loading recording");
          const render = await ask("/api/render", { id: work.variant.id, sound: { duration: Math.min(12, Math.max(0.1, item.seconds || 12)), layers: [{ source: { type: "sample", file: item.id } }] } });
          render.problems ? tell(render.problems.join("\n"), true) : (tell(""), play(render));
        } }, "Play"),
        make("button", { onclick: () => add({ type: "sample", file: item.id }, "recording") }, "Add"))));
      if (!found.length) list.replaceChildren(make("li", {}, "Nothing found. Add folders with: sounddesigner library add <folder>"));
    }, 250);
  } });
  setTimeout(() => field.focus());
  return make("div", {}, field, list);
}
