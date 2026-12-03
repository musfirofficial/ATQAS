import { Marked } from "marked";

const markerPattern = /(?:\[|【)\s*sources?\s*[:#]?\s*(\d+(?:\s*[,;]\s*(?:source\s*)?\d+)*)\s*(?:\]|】)/i;
const unknownMarker = /(?:\[|【)\s*source\s+n\s*(?:\]|】)/i;

const citation = {
  name: "citation",
  level: "inline",
  start(src) {
    const positions = [src.search(markerPattern), src.search(unknownMarker)].filter(i => i >= 0);
    return positions.length ? Math.min(...positions) : undefined;
  },
  tokenizer(src) {
    if (!src.startsWith("[") && !src.startsWith("【")) return;
    const match = markerPattern.exec(src);
    if (match?.index === 0) return { type: "citation", raw: match[0], numbers: match[1].match(/\d+/g) };
    const unknown = unknownMarker.exec(src);
    if (unknown?.index === 0) return { type: "citation", raw: unknown[0], numbers: [] };
  },
};

// Recognize math before Markdown treats backslashes and underscores as escapes or emphasis.
const math = {
  name: "math",
  level: "inline",
  start(src) {
    return src.search(/\$|\\[([]|\((?=[\d\\])/);
  },
  tokenizer(src) {
    const display = /^(?:\$\$([\s\S]+?)\$\$|\\\[([\s\S]+?)\\\])/.exec(src);
    if (display) return { type: "math", raw: display[0], text: display[1] ?? display[2], display: true };
    const inline = /^(?:\\\((.+?)\\\)|\$(?!\s)((?:\\.|[^$\n])+?)(?<!\s)\$(?!\d))/.exec(src);
    if (inline) return { type: "math", raw: inline[0], text: inline[1] ?? inline[2] };
    // Some saved answers wrap TeX fractions and ordinals in ordinary parentheses.
    const bare = /^\((\d+\/\d+\^\{\\text\{(?:st|nd|rd|th)\}\})\)/.exec(src);
    if (bare) return { type: "math", raw: bare[0], text: bare[1] };
  },
};

export const markdown = new Marked({ gfm: true, extensions: [citation, math] });
