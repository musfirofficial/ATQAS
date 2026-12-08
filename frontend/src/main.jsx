import React, { useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowUp, AtSign, BookOpen, Globe2, LogOut, Menu, PanelLeftClose, PanelLeftOpen, MessageSquare, Plus, Search, Settings, Trash2, X,
} from "lucide-react";
import { ThinkingOrb } from "thinking-orbs";
import { createApi, getMention, readReply, searchBooks } from "./api.js";
import Answer, { sourceName } from "./Answer.jsx";
import "./styles.css";

const apiBase = import.meta.env.VITE_API_BASE_URL ?? (import.meta.env.DEV ? "http://127.0.0.1:8000" : "");
const authKey = "atqas-session";
const emptyChat = { messages: [] };

function Brand() {
  return <div className="brand"><span>ATQAS</span></div>;
}

function Account({ onSignIn }) {
  const [register, setRegister] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function submit(event) {
    event.preventDefault();
    const body = Object.fromEntries(new FormData(event.currentTarget));
    setBusy(true);
    setError("");
    try {
      const reply = await createApi(apiBase).json(register ? "/auth/register" : "/auth/login", { method: "POST", body });
      onSignIn({ token: reply.access_token, username: body.user_name });
    } catch (error) {
      setError(error.message);
    } finally {
      setBusy(false);
    }
  }

  return <main className="auth-page">
    <section className="auth-card">
      <Brand />
      <h1>{register ? "Create an account" : "Sign in to ATQAS"}</h1>
      <p>Your study space for Sri Lankan textbooks.</p>
      <form onSubmit={submit}>
        <label>Username<input name="user_name" autoComplete="username" required /></label>
        <label>Password<input name="password" type="password" minLength={8} required
          autoComplete={register ? "new-password" : "current-password"} /></label>
        {error && <p className="error" role="alert">{error}</p>}
        <button className="button primary" disabled={busy}>{register ? "Create account" : "Sign in"}</button>
      </form>
      <button className="text-button" onClick={() => { setRegister(!register); setError(""); }}>
        {register ? "Back to sign in" : "Create an account"}
      </button>
    </section>
  </main>;
}

function BookRow({ book, action, active, optionId, optionRef, disabled }) {
  const metadata = (optionId ? [book.edition] : [book.subject, book.grade != null && `Grade ${book.grade}`, book.edition]).filter(Boolean);
  return <button type="button" className="book-row" onClick={action} disabled={disabled}
    id={optionId} role={optionId ? "option" : undefined} aria-selected={optionId ? active : undefined}
    tabIndex={optionId ? -1 : undefined} ref={optionRef}
    onPointerDown={optionId ? (event) => event.preventDefault() : undefined}>
    {!optionId && <BookOpen size={17} />}<span><strong>{book.title}</strong>{metadata.length > 0 && <small>{metadata.join(" · ")}</small>}</span>
  </button>;
}

function BookResults({ catalog, books, retry, children }) {
  const status = catalog.loading && !catalog.books.length ? "Loading textbooks…"
    : !catalog.books.length ? "No published textbooks are available on this API yet."
    : !books.length ? "No textbooks match this search." : "";
  return <>
    {catalog.error && <div className="picker-status error" role="alert">{catalog.error} <button type="button" className="text-button" onClick={retry}>Retry</button></div>}
    {!catalog.error && status && <p className="picker-status" role="status">{status}</p>}
    {children}
  </>;
}

function NewChatDialog({ dialogRef, catalog, retry, onCreate, busy }) {
  const [search, setSearch] = useState("");
  const books = searchBooks(catalog.books, search);
  return <dialog ref={dialogRef} aria-labelledby="new-title" onClose={() => setSearch("")}>
    <div className="dialog-title"><h2 id="new-title">New chat</h2>
      <button className="icon-button" aria-label="Close" onClick={() => dialogRef.current.close()}><X size={20} /></button>
    </div>
    <button className="book-row universal-option" disabled={busy} onClick={() => onCreate(null)}>
      <Globe2 size={19} /><span><strong>All textbooks</strong><small>Search all textbooks. Use @ to focus a single message.</small></span>
    </button>
    <label htmlFor="book-search" className="picker-label">Choose a textbook</label>
    <div className="search-field"><Search size={17} /><input id="book-search" autoFocus type="search"
      placeholder="Search title, subject, or grade" value={search} onChange={(e) => setSearch(e.target.value)} /></div>
    <div className="book-results">
      <BookResults catalog={catalog} books={books} retry={retry}>
        {books.map((book) => <BookRow key={book.textbook_id} book={book} disabled={busy} action={() => onCreate(book)} />)}
      </BookResults>
    </div>
  </dialog>;
}

function Composer({ scoped, catalog, refreshCatalog, disabled, onSend }) {
  const [text, setText] = useState("");
  const [selection, setSelection] = useState(null);
  const [mention, setMention] = useState(null);
  const [index, setIndex] = useState(0);
  const input = useRef(null);
  const activeOption = useRef(null);
  const results = mention ? searchBooks(catalog.books, mention.query) : [];
  const activeIndex = Math.min(index, Math.max(0, results.length - 1));

  useEffect(() => { activeOption.current?.scrollIntoView({ block: "nearest" }); }, [activeIndex]);

  function updateMention(value, cursor) {
    const next = scoped ? null : getMention(value, cursor);
    if (next && !mention) refreshCatalog();
    setIndex(0);
    setMention(next);
  }

  function choose(book) {
    if (!mention) return;
    setText(text.slice(0, mention.start) + text.slice(mention.end));
    setSelection(book);
    setMention(null);
    requestAnimationFrame(() => {
      input.current?.focus();
      input.current?.setSelectionRange(mention.start, mention.start);
    });
  }

  function submit(event) {
    event.preventDefault();
    if (disabled || mention || !text.trim()) return;
    onSend(text.trim(), selection);
    setText("");
    setSelection(null);
  }

  function handleKeys(event) {
    if (event.nativeEvent.isComposing) return;
    if (mention && event.key === "Escape") {
      event.preventDefault();
      setMention(null);
    } else if (mention && results.length && ["ArrowDown", "ArrowUp"].includes(event.key)) {
      event.preventDefault();
      setIndex((activeIndex + (event.key === "ArrowDown" ? 1 : -1) + results.length) % results.length);
    } else if (mention && results.length && ["Enter", "Tab"].includes(event.key) && !event.shiftKey) {
      event.preventDefault();
      choose(results[activeIndex]);
    } else if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      if (!mention) event.currentTarget.form.requestSubmit();
    }
  }

  return <form className="composer" onSubmit={submit} onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) setMention(null);
  }}>
    {mention && !disabled && <div className="mention-menu">
      <div className="mention-label">Choose a textbook for this message</div>
      <div id="mention-results" className="book-results" role="listbox">
        <BookResults catalog={catalog} books={results} retry={refreshCatalog}>
          {results.map((book, i) => <BookRow key={book.textbook_id} book={book}
            optionId={`mention-${i}`} active={i === activeIndex}
            optionRef={i === activeIndex ? activeOption : undefined} action={() => choose(book)} />)}
        </BookResults>
      </div>
    </div>}
    <textarea ref={input} aria-label="Ask a question" rows="3" maxLength={4000}
      aria-controls={mention ? "mention-results" : undefined}
      aria-activedescendant={mention && results.length ? `mention-${activeIndex}` : undefined}
      placeholder="Ask a question about your textbooks…" readOnly={disabled} value={text}
      onChange={(event) => { setText(event.target.value); updateMention(event.target.value, event.target.selectionStart); }}
      onClick={(event) => updateMention(text, event.target.selectionStart)} onKeyDown={handleKeys} />
    <div className="composer-tools">
      {selection
        ? <div className="scope-chip"><AtSign size={15} /><span>{selection.title}</span>
          <button type="button" aria-label="Remove textbook filter" onClick={() => setSelection(null)}><X size={15} /></button></div>
        : scoped ? <div className="scope-chip"><BookOpen size={15} /><span>{scoped}</span></div>
          : <button className="mention-button" type="button" disabled={disabled} onClick={() => {
            const value = text.trimEnd() + (text.trim() ? " @" : "@");
            setText(value);
            updateMention(value, value.length);
            requestAnimationFrame(() => {
              input.current?.focus();
              input.current?.setSelectionRange(value.length, value.length);
            });
          }}><AtSign size={15} /> Mention textbook</button>}
      <button className="send" type="submit" aria-label="Send message" disabled={disabled || !text.trim()}><ArrowUp size={20} /></button>
    </div>
  </form>;
}

function ThinkingStatus() {
  return <p className="thinking-status">
    <ThinkingOrb state="breathing" size={20} theme="light" aria-hidden="true" />
    <span>Thinking…</span>
  </p>;
}

function Messages({ items, pending }) {
  const end = useRef(null);
  useEffect(() => { end.current?.scrollIntoView({ block: "end" }); }, [items]);
  return <div className="messages">
    {items.map((message, index) => <article key={message.message_id || index} className={`message ${message.role}`}>
      <span className="message-author">{message.role === "user" ? "You" : "ATQAS"}</span>
      {message.textbook_title && <span className="message-book">@{message.textbook_title}</span>}
      {message.role === "user" ? <p>{message.content}</p> :
        pending && index === items.length - 1 && !message.content ? <ThinkingStatus /> :
        <Answer text={message.content}
          citations={[...(message.sourceLabels || []), ...(message.citations || [])]} />}
      {message.citations?.length > 0 && <details className="citations"><summary>Sources ({message.citations.length})</summary>
        <ul>{message.citations.map((source) => <li key={source.source}>
          {[sourceName(source), source.chapter_title,
            source.book_page != null ? `p. ${source.book_page}` : source.pdf_page != null ? `PDF p. ${source.pdf_page}` : ""]
            .filter(Boolean).join(" · ")}
        </li>)}</ul>
      </details>}
    </article>)}
    <div ref={end} />
  </div>;
}

function getTitle(chat) {
  return chat?.summary || chat?.textbook_title || "All textbooks";
}

function Workspace({ session, signOut }) {
  const api = useMemo(() => createApi(apiBase, session.token, signOut), [session.token, signOut]);
  const [catalog, setCatalog] = useState({ books: [], loading: true, error: "" });
  const catalogRequest = useRef(null);
  const dialog = useRef(null);
  const stream = useRef(null);
  const [chats, setChats] = useState([]);
  const [active, setActive] = useState(emptyChat);
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem("atqas-sidebar") === "collapsed");
  const [sidebar, setSidebar] = useState(false);
  const [busy, setBusy] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(null);
  const locked = busy || pending;

  function refreshCatalog() {
    if (catalogRequest.current) return;
    const controller = new AbortController();
    catalogRequest.current = controller;
    setCatalog((current) => ({ ...current, loading: true, error: "" }));
    api.list("/textbooks/", controller.signal)
      .then((items) => setCatalog({ books: items.sort((a, b) => a.title.localeCompare(b.title)), loading: false, error: "" }))
      .catch((error) => {
        if (!controller.signal.aborted) setCatalog((current) => ({ ...current, loading: false, error: error.message }));
      })
      .finally(() => { if (catalogRequest.current === controller) catalogRequest.current = null; });
  }

  useEffect(() => {
    const controller = new AbortController();
    refreshCatalog();
    api.list("/chats/", controller.signal).then(setChats).catch((error) => {
      if (!controller.signal.aborted) setError(error.message);
    });
    return () => {
      controller.abort();
      catalogRequest.current?.abort();
      stream.current?.abort();
    };
  }, [api]);

  function openPicker() {
    setSidebar(false);
    setError("");
    refreshCatalog();
    dialog.current.showModal();
    dialog.current.querySelector("input").focus();
  }

  function startChat(book) {
    setError("");
    setRetry(null);
    setActive({
      ...emptyChat,
      draftId: crypto.randomUUID(),
      textbook_id: book?.textbook_id,
      textbook_title: book?.title,
    });
    dialog.current.close();
  }

  async function openChat(chatId) {
    setBusy(true);
    setSidebar(false);
    setError("");
    setRetry(null);
    try {
      setActive(await api.json(`/chats/${chatId}`));
    } catch (error) {
      setError(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function deleteChat(chat) {
    if (locked || !window.confirm(`Delete “${getTitle(chat)}” and its messages?`)) return;
    setBusy(true);
    setError("");
    try {
      await api.request(`/chats/${chat.chat_id}`, { method: "DELETE" });
      setChats((previous) => previous.filter((item) => item.chat_id !== chat.chat_id));
      if (chat.chat_id === active.chat_id) {
        setActive(emptyChat);
        setRetry(null);
      }
    } catch (error) {
      setError(error.message);
    } finally {
      setBusy(false);
    }
  }

  async function sendTurn(turn) {
    if (stream.current) return;
    const controller = new AbortController();
    stream.current = controller;
    setPending(true);
    setError("");
    setRetry(null);
    let chat = turn.chat;
    try {
      if (!chat.chat_id) {
        const savedChat = await api.json("/chats/", {
          method: "POST",
          body: chat.textbook_id ? { textbook_id: chat.textbook_id } : {},
          signal: controller.signal,
        });
        chat = { ...savedChat, messages: [] };
        setChats((previous) => [savedChat, ...previous]);
      }
      const original = chat.messages;
      const question = { role: "user", content: turn.body.content, textbook_title: turn.book?.title };
      let sourceLabels = [];
      const renderReply = (content, citations) => setActive({
        ...chat, messages: [...original, question, { role: "agent", content, citations, sourceLabels }],
      });
      renderReply("");
      const response = await api.request(`/chats/${chat.chat_id}/messages`, {
        method: "POST", body: turn.body, signal: controller.signal,
      });
      let answer = "";
      const citations = await readReply(response, (token) => { answer += token; renderReply(answer); }, (labels) => { sourceLabels = labels; });
      const summary = chat.summary || turn.body.content.slice(0, 60) + (turn.body.content.length > 60 ? "..." : "");
      chat = { ...chat, summary };
      renderReply(answer, citations);
      setChats((previous) => previous.map((item) => item.chat_id === chat.chat_id ? { ...item, summary } : item));
    } catch (error) {
      if (!controller.signal.aborted) {
        setActive(chat);
        setError(error.message);
        setRetry({ ...turn, chat });
      }
    } finally {
      stream.current = null;
      if (!controller.signal.aborted) setPending(false);
    }
  }

  function sendQuestion(content, book) {
    const body = { content, stream: true, request_id: crypto.randomUUID() };
    if (book) body.textbook_id = book.textbook_id;
    sendTurn({ chat: active, body, book });
  }

  const welcome = !active.messages.length;
  const composer = <Composer key={active.chat_id || active.draftId || "home"} scoped={active.textbook_title} catalog={catalog}
    refreshCatalog={refreshCatalog} disabled={locked} onSend={sendQuestion} />;

  return <div className={`workspace ${collapsed ? "rail-collapsed" : ""}`}>
    {sidebar && <button className="mobile-backdrop" aria-label="Close sidebar" onClick={() => setSidebar(false)} />}
    <aside id="chat-sidebar" className={`sidebar ${sidebar ? "open" : ""}`}>
      <div className="sidebar-heading">
        <button className="icon-button desktop-toggle" aria-controls="chat-sidebar" aria-expanded={!collapsed}
          aria-label={collapsed ? "Expand chat history" : "Collapse chat history"}
          title={collapsed ? "Expand chat history" : "Collapse chat history"}
          onClick={() => {
            localStorage.setItem("atqas-sidebar", collapsed ? "expanded" : "collapsed");
            setCollapsed(!collapsed);
          }}>{collapsed ? <PanelLeftOpen size={20} /> : <PanelLeftClose size={20} />}</button>
        <button className="icon-button mobile-toggle" aria-label="Close chat history" onClick={() => setSidebar(false)}><PanelLeftClose size={20} /></button>
      </div>
      <Brand />
      <div className="sidebar-actions">
        <button className="sidebar-action create-chat" aria-label="Create chat" title="Create chat"
          onClick={openPicker} disabled={locked}><Plus size={19} /><span>Create</span></button>
        <button className="sidebar-action" aria-label="Settings" title="Settings" disabled>
          <Settings size={19} /><span>Settings</span>
        </button>
      </div>
      <nav aria-label="Chat history">
        <h2>Recent chats</h2>
        {!chats.length && <p>No chats yet</p>}
        {chats.map((chat) => <div className="history-row" key={chat.chat_id}>
          <button className="chat-item" title={getTitle(chat)} disabled={locked}
            aria-current={chat.chat_id === active.chat_id ? "page" : undefined} onClick={() => openChat(chat.chat_id)}>
            {chat.textbook_id ? <BookOpen size={16} /> : <MessageSquare size={16} />}<span>{getTitle(chat)}</span>
          </button>
          <button className="row-delete" aria-label={`Delete ${getTitle(chat)}`} title="Delete chat"
            disabled={locked} onClick={() => deleteChat(chat)}><Trash2 size={16} /></button>
        </div>)}
      </nav>
      <button className="account" onClick={signOut} title="Sign out">
        <span className="initial">{session.username?.[0]?.toUpperCase() || "A"}</span>
        <span><strong>{session.username || "Account"}</strong><small>Sign out</small></span><LogOut size={17} />
      </button>
    </aside>
    <main className="main">
      <header className="topbar">
        <button className="icon-button mobile-toggle" aria-label="Show chat history" aria-controls="chat-sidebar" aria-expanded={sidebar} onClick={() => setSidebar(!sidebar)}><Menu size={23} /></button>
        <div className="chat-context">
          {active.textbook_id ? <BookOpen size={16} /> : <Globe2 size={16} />}
          <span>{active.textbook_title || "All textbooks"}</span>
        </div>
        <div className="toolbar">
          <button className="button top-new" disabled={locked} onClick={openPicker}><Plus size={17} /> New chat</button>
        </div>
      </header>
      {error && <div className="page-error error" role="alert">{error} {retry && <button className="text-button" disabled={locked} onClick={() => sendTurn(retry)}>Retry</button>}</div>}
      <div className={`chat-content ${welcome ? "welcome" : "ongoing"}`}>
        {welcome
          ? <div className="welcome-content">
              <h1>{active.textbook_title || "What are you studying?"}</h1>
            </div>
          : <div className="transcript" role="log" aria-label="Chat messages"><Messages items={active.messages} pending={pending} /></div>}
        <div className="compose-region">
          {composer}
          {welcome && !active.textbook_id && <button className="choose-book" type="button" onClick={openPicker} disabled={locked}>
            <BookOpen size={16} /> Start a chat with one textbook
          </button>}
        </div>
      </div>
    </main>
    <NewChatDialog dialogRef={dialog} catalog={catalog} retry={refreshCatalog} onCreate={startChat} busy={locked} />
  </div>;
}

function loadSession() {
  const stored = sessionStorage.getItem(authKey);
  if (!stored) return null;
  try { return JSON.parse(stored); } catch { return { token: stored }; }
}

function App() {
  const [session, setSession] = useState(loadSession);
  const signOut = React.useCallback(() => {
    sessionStorage.removeItem(authKey);
    setSession(null);
  }, []);
  return session?.token
    ? <Workspace session={session} signOut={signOut} />
    : <Account onSignIn={(value) => { sessionStorage.setItem(authKey, JSON.stringify(value)); setSession(value); }} />;
}

createRoot(document.getElementById("root")).render(<App />);
