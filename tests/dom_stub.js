// Enough of a DOM to run the page's script in node and see it fail loudly.
// Not a browser: it checks that the code executes and that the geometry it
// computes is finite, which is what silently breaks when a view is added.

function element(id) {
  const node = {
    id,
    attributes: {},
    children: [],
    style: {},
    classes: new Set(),
    textContentValue: "",
    setAttribute(k, v) { this.attributes[k] = v; },
    getAttribute(k) { return this.attributes[k]; },
    appendChild(child) {
      if (child.isFragment) this.children.push(...child.children);
      else this.children.push(child);
      return child;
    },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    removeEventListener() {},
    setPointerCapture() {},
    releasePointerCapture() {},
    focus() {},
    blur() {},
    listeners: {},
    classList: {
      add: (c) => node.classes.add(c),
      remove: (c) => node.classes.delete(c),
      toggle: (c, on) => (on ? node.classes.add(c) : node.classes.delete(c)),
      contains: (c) => node.classes.has(c),
    },
    get firstChild() { return this.children[0]; },
    get lastChild() { return this.children[this.children.length - 1]; },
  };
  Object.defineProperty(node, "textContent", {
    get() { return node.textContentValue; },
    set(v) { node.textContentValue = v; if (v === "") node.children.length = 0; },
  });
  Object.defineProperty(node, "innerHTML", {
    get() { return node.innerHTMLValue || ""; },
    set(v) {
      node.innerHTMLValue = v;
      // The page writes "<b></b><span></span>" then fills the two children.
      node.children = (v.match(/<(\w+)>/g) || []).map((t) => element(t.slice(1, -1)));
    },
  });
  return node;
}

function install() {
  const registry = new Map();
  const document = {
    listeners: {},
    getElementById(id) {
      if (!registry.has(id)) registry.set(id, element(id));
      return registry.get(id);
    },
    createElement: (tag) => element(tag),
    createElementNS: (ns, tag) => element(tag),
    createDocumentFragment() {
      const frag = element("#fragment");
      frag.isFragment = true;
      return frag;
    },
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  };
  const window = {
    innerWidth: 1440,
    innerHeight: 900,
    listeners: {},
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
  };
  const frames = [];
  return {
    registry,
    document,
    window,
    frames,
    performance: { now: () => 0 },
    requestAnimationFrame: (fn) => frames.push(fn),
    cancelAnimationFrame: () => {},
    setTimeout: (fn) => fn,
    clearTimeout: () => {},
  };
}

module.exports = { install, element };
