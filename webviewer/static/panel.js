// Small DOM component helpers for the side panels.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") el.className = value;
    else if (key === "html") el.innerHTML = value;
    else if (key.startsWith("on")) el.addEventListener(key.slice(2).toLowerCase(), value);
    else el.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    el.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return el;
}

export const ICONS = {
  dice: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="3"/><circle cx="8.5" cy="8.5" r="1" fill="currentColor"/><circle cx="15.5" cy="15.5" r="1" fill="currentColor"/><circle cx="15.5" cy="8.5" r="1" fill="currentColor"/><circle cx="8.5" cy="15.5" r="1" fill="currentColor"/></svg>',
  reset: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>',
  copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15V5a2 2 0 0 1 2-2h10"/></svg>',
  play: '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 4.5v15l12.5-7.5z"/></svg>',
  pause: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4.5" width="4" height="15" rx="1"/><rect x="14" y="4.5" width="4" height="15" rx="1"/></svg>',
  prev: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="2.5" height="14" rx="1"/><path d="M19 5v14L9 12z"/></svg>',
  next: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="16.5" y="5" width="2.5" height="14" rx="1"/><path d="M5 5v14l10-7z"/></svg>',
};

export function button({ label, icon, onClick, title }) {
  return h("button", {
    class: "btn", type: "button", title,
    onClick: (e) => { e.preventDefault(); e.stopPropagation(); onClick?.(e); },
  }, icon ? h("span", { html: ICONS[icon], style: "display:inline-flex" }) : null, label ?? "");
}

// Collapsible section; `actions` are buttons shown in the summary line.
export function section(title, { open = true, sub = false, actions = [] } = {}) {
  const body = h("div", { class: "section-body" });
  const summary = h("summary", {}, title, actions.length ? h("span", { class: "summary-actions" }, actions) : null);
  const el = h("details", { class: sub ? "section sub" : "section", open }, summary, body);
  return { el, body };
}

function decimalsOf(step) {
  const s = String(step);
  return s.includes(".") ? s.split(".")[1].length : 0;
}

// Slider with a fill from 0 (or the nearest bound) to the value, an editable number,
// and double-click to reset to `reset` (default 0).
export function slider({ label, min, max, step, value = 0, reset = 0, onInput, title, compact = false }) {
  const decimals = decimalsOf(step);
  const range = h("input", { type: "range", min, max, step, value, "aria-label": label });
  const num = h("input", { type: "number", min, max, step, "aria-label": label });
  const row = h("div", { class: compact ? "row slider-row compact" : "row slider-row",
    title: [title || label, "Double-click the slider to reset"].join("\n") },
    h("label", {}, label), range, num);

  let lo = min, hi = max;
  const clamp = (v) => Math.min(hi, Math.max(lo, v));
  const paint = (v) => {
    const t = (x) => ((Math.min(hi, Math.max(lo, x)) - lo) / (hi - lo)) * 100;
    const zero = t(0), cur = t(v);
    range.style.setProperty("--lo", `${Math.min(zero, cur)}%`);
    range.style.setProperty("--hi", `${Math.max(zero, cur)}%`);
  };
  const set = (v) => {
    v = clamp(Number(v) || 0);
    range.value = v;
    num.value = v.toFixed(decimals);
    paint(v);
    return v;
  };
  const emit = (v) => onInput?.(set(v));
  range.addEventListener("input", () => emit(range.value));
  range.addEventListener("dblclick", () => emit(reset));
  num.addEventListener("change", () => emit(num.value));
  set(value);
  return {
    el: row, set,
    get: () => Number(range.value),
    setRange: (a, b) => {
      lo = a; hi = b;
      for (const el of [range, num]) { el.min = a; el.max = b; }
      return set(range.value);
    },
  };
}

export function select({ label, options, value, onChange, title }) {
  const sel = h("select", { "aria-label": label },
    options.map(([val, text]) => h("option", { value: val }, text)));
  sel.value = value;
  sel.addEventListener("change", () => onChange?.(sel.value));
  return { el: h("div", { class: "row", title }, h("label", {}, label), sel), get: () => sel.value, set: (v) => { sel.value = v; } };
}

export function toggle({ label, value, onChange, title }) {
  const input = h("input", { type: "checkbox" });
  input.checked = !!value;
  input.addEventListener("change", () => onChange?.(input.checked));
  const row = h("label", { class: "switch-row", title },
    h("span", { class: "row-label" }, label), h("span", { class: "switch" }, input, h("span")));
  return { el: row, set: (v) => { input.checked = !!v; } };
}

export function colorInput({ label, value, onInput }) {
  const input = h("input", { type: "color", value, "aria-label": label });
  input.addEventListener("input", () => onInput?.(input.value));
  return { el: h("label", { class: "color-row" }, h("span", { class: "row-label" }, label), input), set: (v) => { input.value = v; } };
}

export function segmented({ options, value, onChange }) {
  const buttons = {};
  const el = h("div", { class: "segmented", role: "radiogroup" });
  const set = (v) => { for (const [k, b] of Object.entries(buttons)) b.classList.toggle("active", k === v); };
  for (const opt of options) {
    buttons[opt] = h("button", { type: "button", role: "radio", onClick: () => { set(opt); onChange?.(opt); } }, opt);
    el.append(buttons[opt]);
  }
  set(value);
  return { el, set };
}

export function toast(container, { title, message, level = "info", duration = 6000 }) {
  const el = h("div", { class: `toast ${level}`, role: "status" },
    title ? h("div", { style: "font-weight:600" }, title) : null,
    message ? h("div", {}, message) : null);
  container.append(el);
  setTimeout(() => el.remove(), duration);
  while (container.children.length > 4) container.firstChild.remove();
}
