import React, { Fragment, useMemo } from "react";
import katex from "katex";
import "katex/dist/katex.min.css";
import { markdown } from "./math.js";

export function sourceName(source) {
  return source.title || source.document || "Textbook";
}

function safeHref(value) {
  try {
    const url = new URL(value);
    if (["https:", "http:", "mailto:"].includes(url.protocol)) return url.href;
  } catch { /* Incomplete streamed links remain plain text. */ }
}

export default function Answer({ text, citations }) {
  const tokens = useMemo(() => markdown.lexer(text), [text]);
  const sources = new Map((citations || []).map((source) => [String(source.source), source]));

  function renderCitation(number) {
    const source = sources.get(String(Number(number)));
    if (!source) return <small className="citation-unavailable">Source unavailable</small>;
    const page = source.book_page ?? source.pdf_page;
    return <span className="inline-source">{sourceName(source)}{page != null && ` · p. ${page}`}</span>;
  }

  function inlineText(value) {
    return value.split(/((?:\[|【)\s*Source\s+\d+\s*(?:\]|】))/gi).map((part, index) => {
      const match = /^(?:\[|【)\s*Source\s+(\d+)\s*(?:\]|】)$/i.exec(part);
      return match ? <React.Fragment key={index}>{renderCitation(match[1])}</React.Fragment> : part;
    });
  }

  function nodes(items) {
    return items.map((token, i) => <Fragment key={i}>{render(token)}</Fragment>);
  }

  function render(t) {
    switch (t.type) {
      case "math": {
        const html = katex.renderToString(t.text, {
          displayMode: Boolean(t.display), trust: false, throwOnError: false, maxExpand: 500,
        });
        return <span className={t.display ? "display-math" : "inline-math"} dangerouslySetInnerHTML={{ __html: html }} />;
      }
      case "citation": return t.numbers.length
        ? t.numbers.map((n, i) => <Fragment key={i}>{i > 0 && " "}{renderCitation(n)}</Fragment>)
        : renderCitation(null);
      case "space": return null;
      case "text": return t.tokens ? nodes(t.tokens) : inlineText(t.text);
      case "paragraph": return <p>{nodes(t.tokens)}</p>;
      case "heading": {
        const Tag = `h${Math.min(6, t.depth + 1)}`;
        return <Tag>{nodes(t.tokens)}</Tag>;
      }
      case "strong": return <strong>{nodes(t.tokens)}</strong>;
      case "em": return <em>{nodes(t.tokens)}</em>;
      case "del": return <del>{nodes(t.tokens)}</del>;
      case "codespan": return <code>{t.text}</code>;
      case "code": return <pre><code>{t.text}</code></pre>;
      case "blockquote": return <blockquote>{nodes(t.tokens)}</blockquote>;
      case "br": return <br />;
      case "hr": return <hr />;
      case "list": {
        const Tag = t.ordered ? "ol" : "ul";
        return <Tag start={t.ordered ? t.start : undefined}>{t.items.map((item, i) =>
          <li key={i}>{item.task && <input type="checkbox" disabled checked={item.checked} />}{nodes(item.tokens)}</li>)}</Tag>;
      }
      case "table": return <div className="table-scroll"><table>
        <thead><tr>{t.header.map((cell, i) => <th scope="col" key={i} style={{ textAlign: t.align[i] }}>{nodes(cell.tokens)}</th>)}</tr></thead>
        <tbody>{t.rows.map((row, i) => <tr key={i}>{row.map((cell, j) =>
          <td key={j} style={{ textAlign: t.align[j] }}>{nodes(cell.tokens)}</td>)}</tr>)}</tbody>
      </table></div>;
      case "link": {
        const href = safeHref(t.href);
        return href ? <a href={href} rel="noreferrer">{nodes(t.tokens)}</a> : nodes(t.tokens);
      }
      case "image": return t.text;
      default: return t.text ?? t.raw;
    }
  }

  return <div className="answer">{nodes(tokens)}</div>;
}
