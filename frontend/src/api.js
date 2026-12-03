export function createApi(baseUrl, token, onExpired) {
  const root = baseUrl.trim().replace(/\/+$/, "").replace(/\/api\/v1$/, "") + "/api/v1";

  async function request(path, { method = "GET", body, signal } = {}) {
    if (!baseUrl.trim()) throw new Error("The ATQAS API address hasn’t been configured.");
    const headers = {};
    if (token) headers.Authorization = `Bearer ${token}`;
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const response = await fetch(root + path, {
      method, headers, signal, body: body === undefined ? undefined : JSON.stringify(body),
    }).catch((error) => {
      if (error.name === "AbortError") throw error;
      throw new Error("Couldn’t reach the ATQAS API. Check your connection and try again.");
    });
    if (!response.ok) {
      const { detail } = await response.json().catch(() => ({}));
      if (response.status === 401 && token) onExpired();
      throw new Error(typeof detail === "string" ? detail : "The request could not be completed.");
    }
    return response;
  }

  async function json(path, options) {
    return (await request(path, options)).json();
  }

  async function list(path, signal) {
    const items = [];
    const limit = 100;
    for (let skip = 0; ; skip += limit) {
      const page = await json(`${path}?skip=${skip}&limit=${limit}`, { signal });
      if (!Array.isArray(page)) throw new Error("The API returned an unexpected catalog or chat list.");
      items.push(...page);
      if (page.length < limit) return items;
    }
  }

  return { request, json, list };
}

export function searchBooks(books, query) {
  const words = query.toLowerCase().trim().split(/\s+/);
  return books.filter((book) => {
    const label = [book.title, book.subject, book.grade != null && `grade ${book.grade}`, book.edition]
      .filter(Boolean).join(" ").toLowerCase();
    return words.every((word) => label.includes(word));
  });
}

export function getMention(text, cursor) {
  const match = text.slice(0, cursor).match(/(?:^|\s)@([^@\n]*)$/);
  if (!match) return null;
  return { start: cursor - match[1].length - 1, end: cursor, query: match[1] };
}

export async function readReply(response, onToken, onSourceLabels) {
  if (!response.body) throw new Error("The reply stream could not be opened.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let citations = [];
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) throw new Error("The reply was interrupted. Try again.");
      buffer += value;
      let boundary;
      while ((boundary = /\r?\n\r?\n/.exec(buffer))) {
        const event = buffer.slice(0, boundary.index).split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart()).join("\n");
        buffer = buffer.slice(boundary.index + boundary[0].length);
        if (!event) continue;
        if (event === "[DONE]") return citations;
        const data = JSON.parse(event);
        if (data.error) throw new Error(data.error);
        if (data.source_labels) onSourceLabels?.(data.source_labels);
        if (data.token) onToken(data.token);
        if (data.citations) citations = data.citations;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
