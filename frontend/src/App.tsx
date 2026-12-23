import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
} from "react";
import {
  ApiError,
  type ChatMessage,
  type Citation,
  type SessionRecord,
  checkHealth,
  createSession,
  deleteSession,
  listSessions,
  loadMessages,
  streamChatMessage,
  request,
} from "./api";

type IconName =
  | "scale"
  | "plus"
  | "menu"
  | "close"
  | "send"
  | "chevron"
  | "trash"
  | "file"
  | "spark"
  | "shield"
  | "clock"
  | "arrow"
  | "sun"
  | "moon";

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true as const,
  };

  switch (name) {
    case "scale":
      return <svg {...common}><path d="M12 3v18M5 7h14M7 7l-4 7h8L7 7Zm10 0-4 7h8l-4-7ZM8 21h8" /></svg>;
    case "plus":
      return <svg {...common}><path d="M12 5v14M5 12h14" /></svg>;
    case "menu":
      return <svg {...common}><path d="M4 6h16M4 12h16M4 18h16" /></svg>;
    case "close":
      return <svg {...common}><path d="m6 6 12 12M18 6 6 18" /></svg>;
    case "send":
      return <svg {...common}><path d="m21 3-7.2 18-3.8-7.8L2 9.5 21 3Z" /><path d="M10 13 21 3" /></svg>;
    case "chevron":
      return <svg {...common}><path d="m9 18 6-6-6-6" /></svg>;
    case "trash":
      return <svg {...common}><path d="M4 7h16M10 11v6M14 11v6M5 7l1 14h12l1-14M9 7V4h6v3" /></svg>;
    case "file":
      return <svg {...common}><path d="M13 3H6a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V10Z" /><path d="M13 3v7h7M8 14h8M8 18h6" /></svg>;
    case "spark":
      return <svg {...common}><path d="m12 3 1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3ZM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8L19 16Z" /></svg>;
    case "shield":
      return <svg {...common}><path d="M12 3 20 6v5c0 5-3.4 8.5-8 10-4.6-1.5-8-5-8-10V6l8-3Z" /><path d="m8.5 12 2.2 2.2 4.8-5" /></svg>;
    case "clock":
      return <svg {...common}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></svg>;
    case "arrow":
      return <svg {...common}><path d="M7 17 17 7M7 7h10v10" /></svg>;
    case "sun":
      return <svg {...common}><circle cx="12" cy="12" r="4" /><path d="M12 2v2m0 16v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" /></svg>;
    case "moon":
      return <svg {...common}><path d="M20.9 13.1A8.5 8.5 0 0 1 10.9 3.1 8.5 8.5 0 1 0 20.9 13.1Z" /></svg>;
  }
}

const SUGGESTIONS = [
  {
    title: "Người thành niên",
    prompt: "Điều 20 Bộ luật Dân sự quy định gì về người thành niên?",
  },
  {
    title: "Quyền sử dụng đất",
    prompt: "Tìm quy định liên quan đến quyền và nghĩa vụ sử dụng đất.",
  },
  {
    title: "Hợp đồng lao động",
    prompt: "Công ty chấm dứt hợp đồng sau khi tôi nghỉ thai sản. Tôi có thể làm gì?",
  },
];

function formatDate(value: string) {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  return new Intl.DateTimeFormat("vi-VN", {
    day: "2-digit",
    month: "short",
  }).format(date);
}

function statusLabel(status: string | null) {
  switch (status) {
    case "answered": return "Đã tìm thấy căn cứ";
    case "needs_clarification": return "Cần làm rõ dữ kiện";
    case "insufficient_evidence": return "Chưa đủ căn cứ";
    case "partially_answered": return "Đã trả lời một phần";
    case "provider_error": return "Dịch vụ trả lời gặp lỗi";
    case "invalid_model_output": return "Không xác minh được phản hồi";
    case "retrieval_error": return "Tra cứu gặp lỗi";
    default: return "Phản hồi";
  }
}

function progressLabel(stage: string | null) {
  if (!stage) return "Đang xử lý yêu cầu…";
  if (stage.startsWith("retrieving_issue_")) {
    return `Đang tra cứu vấn đề ${stage.slice("retrieving_issue_".length)}…`;
  }
  const labels: Record<string, string> = {
    accepted: "Đã nhận yêu cầu…",
    received: "Đang chuẩn bị nội dung hội thoại…",
    classifying: "Đang xác định cách xử lý phù hợp…",
    planning: "Đang tách các vấn đề cần tra cứu…",
    retrieving: "Đang tìm tài liệu liên quan…",
    building_evidence: "Đang đối chiếu nguồn trong cơ sở dữ liệu…",
    checking_evidence: "Đang kiểm tra phạm vi căn cứ…",
    generating: "Đang soạn câu trả lời từ tài liệu…",
    validating: "Đang kiểm tra câu trả lời và trích dẫn…",
    repairing_citations: "Đang sửa định dạng trích dẫn…",
    verifying_claim_support: "Đang đối chiếu kết luận với tài liệu…",
    saving: "Đang lưu câu trả lời đã kiểm tra…",
    rendering: "Đang hiển thị câu trả lời đã kiểm tra…",
    recovering: "Đang kiểm tra kết quả sau gián đoạn kết nối…",
  };
  return labels[stage] || "Đang xử lý yêu cầu…";
}

function CitationPreview({ ids }: { ids: string[] }) {
  const [open, setOpen] = useState(false);
  const [sources, setSources] = useState<{chunk_id: string; citation_label: string | null; text: string}[]>([]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  async function toggle() {
    if (open) { setOpen(false); return; }
    setOpen(true);
    if (sources.length) return;
    setLoading(true); setError("");
    try { setSources(await Promise.all(ids.map(id => request<{chunk_id: string; citation_label: string | null; text: string}>(`/evidence/${id}`)))); }
    catch (problem) { setError(problem instanceof Error ? problem.message : "Không tải được nguồn."); }
    finally { setLoading(false); }
  }
  return <div className="citation-preview"><button type="button" onClick={() => void toggle()}>{open ? "Thu gọn nguồn" : "Xem nội dung nguồn"}</button>
    {open && <div>{loading && <p>Đang tải nguồn…</p>}{error && <p role="alert">{error}</p>}{sources.map(source => <div key={source.chunk_id}><strong>{source.citation_label}</strong><pre>{source.text}</pre></div>)}</div>}
  </div>;
}

function CitationValidity({ value }: { value: Citation["validity"] }) {
  if (!value) return <span className="citation-validity">Chưa có dữ liệu hiệu lực</span>;
  const day = (iso: string) => iso.split("-").reverse().join("/");
  const details = [
    value.document_type,
    `Ngày áp dụng ${day(value.applied_on)}`,
    value.effective_from && `Hiệu lực từ ${day(value.effective_from)}`,
    value.effective_to && `Đến hết ${day(value.effective_to)}`,
    value.scope_note,
    value.uncertain && "Chưa đủ dữ liệu xác nhận hiệu lực",
    value.amends.length > 0 && `Sửa đổi ${value.amends.join(", ")}`,
    value.replaces.length > 0 && `Thay thế ${value.replaces.join(", ")}`,
    value.amended_by.length > 0 && `Văn bản sửa đổi liên quan — ${value.amended_by.join(", ")} (chưa hợp nhất)`,
  ];
  return <span className="citation-validity">{details.filter(Boolean).join(" · ")}</span>;
}

function CitationList({ citations }: { citations: Citation[] }) {
  if (!citations.length) return null;

  const groups = new Map<
    string,
    {
      title: string;
      references: Map<
        string,
        {
          documentTitle: string;
          documentNumber: string | null;
          validity: Citation["validity"];
          locations: Map<string, Set<string>>;
          chunkIds: Set<string>;
        }
      >;
    }
  >();
  citations.forEach((citation) => {
    const groupKey = citation.issue_index ? `issue-${citation.issue_index}` : "main";
    const title = citation.issue_index
      ? `Phần ${citation.issue_index}`
      : "Nguồn đã dùng";
    if (!groups.has(groupKey)) groups.set(groupKey, { title, references: new Map() });

    const group = groups.get(groupKey)!;
    const documentTitle = citation.document_title || "Tài liệu pháp luật";
    const documentNumber = citation.document_number;
    const documentKey = `${documentTitle}\u0000${documentNumber || ""}`;
    if (!group.references.has(documentKey)) {
      group.references.set(documentKey, {
        documentTitle,
        documentNumber,
        validity: citation.validity,
        locations: new Map(),
        chunkIds: new Set(),
      });
    }

    const reference = group.references.get(documentKey)!;
    if (citation.validity?.uncertain) reference.validity = citation.validity;
    reference.chunkIds.add(citation.chunk_id);
    const article = citation.article_label?.trim() || "";
    let clause = citation.child_label?.trim() || "";
    if (article && clause.toLocaleLowerCase().startsWith(article.toLocaleLowerCase())) {
      clause = clause.slice(article.length).replace(/^[\s,·–-]+/, "");
    }
    const location = article || clause || "Văn bản";
    if (!reference.locations.has(location)) reference.locations.set(location, new Set());
    if (article && clause && clause.toLocaleLowerCase() !== article.toLocaleLowerCase()) {
      reference.locations.get(location)!.add(clause);
    }
  });

  return (
    <div className="citation-groups">
      {[...groups.entries()].map(([groupKey, group]) => (
        <section className="citation-group" key={groupKey}>
          {groupKey !== "main" && <div className="citation-group-title">{group.title}</div>}
          <div className="citation-list">
            {[...group.references.entries()].map(([key, reference]) => {
              const locations = [...reference.locations.entries()]
                .map(([article, clauses]) => [article, ...clauses].filter(Boolean).join(", "))
                .join("; ");
              const documentLabel = reference.documentNumber
                ? `${reference.documentTitle} (${reference.documentNumber})`
                : reference.documentTitle;
              return (
                <article className="citation-card" key={key}>
                  <span className="citation-icon"><Icon name="file" size={16} /></span>
                  <div className="citation-meta">
                    <span className="citation-name">Nguồn: {documentLabel}</span>
                    <span className="citation-detail">{locations}</span>
                    <CitationValidity value={reference.validity} />
                    <CitationPreview ids={[...reference.chunkIds]} />
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      ))}
    </div>
  );
}

const SESSIONS_RETRY_NOTICE = "Chưa tải được danh sách hội thoại. Hệ thống đang tự thử lại.";
const retryDelay = (attempt: number) => Math.min(2000 * 2 ** attempt, 10000);

function App({ userId }: { userId: string }) {
  const activeSessionKey = `vietlaw.activeSessionId.${userId}`;
  const [sessions, setSessions] = useState<SessionRecord[]>([]);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    localStorage.getItem("vietlaw.theme") === "dark" ? "dark" : "light",
  );
  const [activeSessionId, setActiveSessionId] = useState<string | null>(() =>
    localStorage.getItem(activeSessionKey),
  );
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loadingSessions, setLoadingSessions] = useState(true);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [isSending, setIsSending] = useState(false);
  const [streamStage, setStreamStage] = useState<string | null>(null);
  const [streamingMessageId, setStreamingMessageId] = useState<string | null>(null);
  const [apiReady, setApiReady] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const messageEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const historyRequestRef = useRef(0);
  const skipHistoryRequestForSessionRef = useRef<string | null>(null);

  useEffect(() => {
    localStorage.setItem("vietlaw.theme", theme);
    document.querySelector('meta[name="theme-color"]')?.setAttribute(
      "content",
      theme === "dark" ? "#111a23" : "#f7f8f8",
    );
  }, [theme]);

  const activeSession = useMemo(
    () => sessions.find((session) => session.id === activeSessionId) ?? null,
    [sessions, activeSessionId],
  );
  const filteredSessions = useMemo(() => {
    const query = filter.trim().toLocaleLowerCase("vi");
    if (!query) return sessions;
    return sessions.filter((session) => (session.title || "Cuộc trò chuyện mới")
      .toLocaleLowerCase("vi").includes(query));
  }, [filter, sessions]);

  const refreshSessions = useCallback(async () => {
    const rows = await listSessions();
    setSessions(rows);
    return rows;
  }, []);

  const openHistory = useCallback(async (sessionId: string) => {
    const requestId = ++historyRequestRef.current;
    setLoadingMessages(true);
    setNotice(null);
    try {
      const history = await loadMessages(sessionId);
      if (requestId !== historyRequestRef.current) return;
      setMessages(history.messages);
      setSessions((current) => {
        const exists = current.some((session) => session.id === history.session.id);
        const next = exists
          ? current.map((session) => session.id === history.session.id ? history.session : session)
          : [history.session, ...current];
        return next.sort((a, b) => b.updated_at.localeCompare(a.updated_at));
      });
    } catch (error) {
      if (requestId !== historyRequestRef.current) return;
      setMessages([]);
      setNotice(error instanceof Error ? error.message : "Không tải được lịch sử.");
    } finally {
      if (requestId === historyRequestRef.current) setLoadingMessages(false);
    }
  }, []);

  // Health and conversations load independently: one slow dependency must not hide the other.
  useEffect(() => {
    let cancelled = false;
    let timer = 0;
    async function connect() {
      for (let attempt = 0; !cancelled; attempt += 1) {
        try {
          const health = await checkHealth();
          if (health.status === "alive" && health.postgres === "connected") {
            if (!cancelled) setApiReady(true);
            return;
          }
        } catch {
          // The status indicator already shows that the API is not ready.
        }
        if (!cancelled) await new Promise<void>(resolve => { timer = window.setTimeout(resolve, retryDelay(attempt)); });
      }
    }
    void connect();
    return () => { cancelled = true; clearTimeout(timer); };
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer = 0;
    const saved = localStorage.getItem(activeSessionKey);
    async function loadSessions() {
      for (let attempt = 0; !cancelled; attempt += 1) {
        try {
          const rows = await refreshSessions();
          if (cancelled) return;
          // Do not close a conversation the user opened while this was loading.
          setActiveSessionId((current) => (
            current === saved && !rows.some((session) => session.id === current) ? null : current
          ));
          setNotice((current) => current === SESSIONS_RETRY_NOTICE ? null : current);
          break;
        } catch (error) {
          if (cancelled) return;
          if (error instanceof ApiError && error.status > 0 && error.status < 500) {
            setNotice(error.message);
            break;
          }
          // A single failure is common while the free API wakes up.
          if (attempt > 0) setNotice(SESSIONS_RETRY_NOTICE);
          await new Promise<void>(resolve => { timer = window.setTimeout(resolve, retryDelay(attempt)); });
        }
      }
      if (!cancelled) setLoadingSessions(false);
    }
    void loadSessions();
    return () => { cancelled = true; clearTimeout(timer); };
  }, []);

  useEffect(() => {
    if (activeSessionId) {
      localStorage.setItem(activeSessionKey, activeSessionId);
      if (skipHistoryRequestForSessionRef.current === activeSessionId) {
        skipHistoryRequestForSessionRef.current = null;
        return;
      }
      void openHistory(activeSessionId);
    } else {
      historyRequestRef.current += 1;
      setLoadingMessages(false);
      localStorage.removeItem(activeSessionKey);
      setMessages([]);
    }
  }, [activeSessionId, openHistory]);

  useEffect(() => {
    messageEndRef.current?.scrollIntoView({
      behavior: streamingMessageId ? "auto" : "smooth",
      block: "end",
    });
  }, [messages, isSending, streamStage, streamingMessageId]);

  const startNewChat = useCallback(() => {
    if (isSending) return;
    setActiveSessionId(null);
    setInput("");
    setNotice(null);
    setSidebarOpen(false);
    window.setTimeout(() => textareaRef.current?.focus(), 0);
  }, [isSending]);

  useEffect(() => {
    const handleShortcut = (event: globalThis.KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        startNewChat();
      }
    };
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [startNewChat]);

  const selectSession = (sessionId: string) => {
    setActiveSessionId(sessionId);
    setSidebarOpen(false);
  };

  const handleDelete = async (session: SessionRecord) => {
    if (isSending) return;
    if (!window.confirm(`Xóa cuộc trò chuyện “${session.title || "Cuộc trò chuyện mới"}”?`)) return;
    try {
      await deleteSession(session.id);
      const remaining = await refreshSessions();
      if (activeSessionId === session.id) {
        const next = remaining[0]?.id ?? null;
        setActiveSessionId(next);
        if (!next) setMessages([]);
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Không xóa được cuộc trò chuyện.");
    }
  };

  const handleSend = async (event?: FormEvent) => {
    event?.preventDefault();
    const content = input.trim();
    if (!content || isSending || loadingMessages) return;

    historyRequestRef.current += 1;
    setLoadingMessages(false);
    setIsSending(true);
    setStreamStage("accepted");
    setNotice(null);
    setInput("");
    if (textareaRef.current) textareaRef.current.style.height = "auto";

    let session = activeSession;
    let wasCreated = false;
    try {
      if (!session) {
        session = await createSession(content.slice(0, 72));
        wasCreated = true;
      }

      const pendingMessageId = `pending-${crypto.randomUUID()}`;
      const pendingUserMessage: ChatMessage = {
        id: pendingMessageId,
        session_id: session.id,
        sequence: (messages.at(-1)?.sequence ?? 0) + 1,
        turn_id: null,
        role: "user",
        content,
        status: null,
        citations: [],
        created_at: new Date().toISOString(),
      };
      setMessages((current) => [...current, pendingUserMessage]);

      const turn = await streamChatMessage(
        session.id,
        content,
        session.revision,
        setStreamStage,
      );

      setSessions((current) => {
        const other = current.filter((item) => item.id !== turn.session.id);
        return [turn.session, ...other];
      });
      const partialAssistantMessage: ChatMessage = {
        ...turn.assistant_message,
        content: "",
        citations: [],
      };
      setMessages((current) => {
        const base = wasCreated ? [] : current.filter(
          (message) => message.id !== pendingMessageId
            && message.turn_id !== turn.user_message.turn_id,
        );
        return [...base, turn.user_message, partialAssistantMessage];
      });
      if (turn.status === "provider_error" || turn.status === "invalid_model_output") {
        setNotice(statusLabel(turn.status));
      }
      setStreamingMessageId(turn.assistant_message.id);
      setStreamStage("rendering");
      const answerParts = turn.assistant_message.content.match(/\S+\s*/gu) || [turn.assistant_message.content];
      const partsPerFrame = Math.max(1, Math.ceil(answerParts.length / 72));
      let visibleAnswer = "";
      for (let index = 0; index < answerParts.length; index += partsPerFrame) {
        visibleAnswer += answerParts.slice(index, index + partsPerFrame).join("");
        const partialContent = visibleAnswer;
        setMessages((current) => current.map((message) => (
          message.id === turn.assistant_message.id
            ? { ...message, content: partialContent }
            : message
        )));
        await new Promise((resolve) => window.setTimeout(resolve, 16));
      }
      setMessages((current) => current.map((message) => (
        message.id === turn.assistant_message.id ? turn.assistant_message : message
      )));
      setStreamingMessageId(null);
      setStreamStage(null);
      if (wasCreated) {
        skipHistoryRequestForSessionRef.current = turn.session.id;
        setActiveSessionId(turn.session.id);
      }
    } catch (error) {
      const message = error instanceof ApiError
        ? error.message
        : error instanceof Error
          ? error.message
          : "Không gửi được câu hỏi.";
      setNotice(message);
      setStreamingMessageId(null);
      setStreamStage(null);
      if (wasCreated && session) setActiveSessionId(session.id);
      if (session) {
        try {
          const [history, rows] = await Promise.all([
            loadMessages(session.id),
            refreshSessions(),
          ]);
          setMessages(history.messages);
          setSessions(rows.map((row) => row.id === history.session.id ? history.session : row));
        } catch {
          // Keep the API error visible; the user can retry when the backend recovers.
        }
      }
    } finally {
      setIsSending(false);
      window.setTimeout(() => textareaRef.current?.focus(), 0);
    }
  };

  const handleTextareaKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void handleSend();
    }
  };

  const applySuggestion = (prompt: string) => {
    setInput(prompt);
    textareaRef.current?.focus();
  };

  return (
    <div className="app-shell" data-theme={theme}>
      {sidebarOpen && <button className="mobile-scrim" aria-label="Đóng menu" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar${sidebarOpen ? " is-open" : ""}`}>
        <div className="brand-row">
          <div className="brand-mark"><Icon name="scale" size={21} /></div>
          <div className="brand-copy">
            <span className="brand-name">vietlaw</span>
            <span className="brand-caption">LEGAL RESEARCH</span>
          </div>
          <button className="icon-button sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Đóng menu">
            <Icon name="close" />
          </button>
        </div>

        <button className="new-chat-button" onClick={startNewChat} disabled={isSending}>
          <Icon name="plus" size={17} />
          <span>Cuộc trò chuyện mới</span>
          <kbd>⌘ K</kbd>
        </button>

        <div className="sidebar-section-head">
          <span>LỊCH SỬ GẦN ĐÂY</span>
          <span className="session-count">{sessions.length}</span>
        </div>
        <label className="session-search">
          <Icon name="file" size={15} />
          <input
            aria-label="Tìm trong lịch sử"
            placeholder="Tìm cuộc trò chuyện"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
        </label>

        <nav className="session-list" aria-label="Các cuộc trò chuyện">
          {loadingSessions ? (
            <div className="sidebar-loading"><span /><span /><span /></div>
          ) : filteredSessions.length ? filteredSessions.map((session) => (
            <div className="session-row" key={session.id}>
              <button
                className={`session-item${session.id === activeSessionId ? " active" : ""}`}
                onClick={() => selectSession(session.id)}
                disabled={isSending || loadingMessages}
                aria-current={session.id === activeSessionId ? "page" : undefined}
              >
                <span className="session-item-icon"><Icon name="clock" size={15} /></span>
                <span className="session-item-copy">
                  <span className="session-item-title">{session.title || "Cuộc trò chuyện mới"}</span>
                  <span className="session-item-date">{formatDate(session.updated_at)}</span>
                </span>
              </button>
              <button
                className="session-delete"
                type="button"
                aria-label={`Xóa ${session.title || "cuộc trò chuyện"}`}
                disabled={isSending}
                onClick={() => void handleDelete(session)}
              >
                <Icon name="trash" size={15} />
              </button>
            </div>
          )) : (
            <div className="sidebar-empty">{filter ? "Không tìm thấy kết quả." : "Các cuộc trò chuyện sẽ xuất hiện ở đây."}</div>
          )}
        </nav>

        <div className="sidebar-bottom">
          <div className="data-note">
            <div className="data-note-icon"><Icon name="shield" size={17} /></div>
            <div>
              <strong>Tra cứu có căn cứ</strong>
              <span>Chỉ dùng tài liệu đã nạp</span>
            </div>
          </div>
          <div className="sidebar-status">
            <span className={`status-dot${apiReady ? " online" : ""}`} />
            <span>{apiReady ? "Hệ thống sẵn sàng" : "Đang kết nối…"}</span>
            <span className="status-endpoint">API</span>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Mở menu">
              <Icon name="menu" />
            </button>
            <div className="breadcrumb">
              <span>KHÔNG GIAN TRA CỨU</span>
              <Icon name="chevron" size={13} />
              <strong>{activeSession?.title || "Cuộc trò chuyện mới"}</strong>
            </div>
          </div>
          <div className="topbar-right">
            <span className="scope-pill"><span className="scope-dot" /> Nguồn trong cơ sở dữ liệu</span>
            <button
              className="icon-button theme-toggle"
              type="button"
              onClick={() => setTheme((current) => current === "dark" ? "light" : "dark")}
              aria-label={theme === "dark" ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối"}
              aria-pressed={theme === "dark"}
              title={theme === "dark" ? "Chuyển sang giao diện sáng" : "Chuyển sang giao diện tối"}
            >
              <Icon name={theme === "dark" ? "sun" : "moon"} />
            </button>
            <div className="user-avatar" aria-label="Người dùng">VL</div>
          </div>
        </header>

        {notice && (
          <div className="notice-banner" role="status">
            <span>{notice}</span>
            <button onClick={() => setNotice(null)} aria-label="Đóng thông báo"><Icon name="close" size={16} /></button>
          </div>
        )}

        <div className={`conversation-area${messages.length ? " has-messages" : ""}`}>
          {loadingMessages ? (
            <div className="history-loading" aria-label="Đang tải lịch sử">
              <span className="loading-orb"><Icon name="scale" size={25} /></span>
              <span>Đang mở cuộc trò chuyện…</span>
            </div>
          ) : messages.length ? (
            <div className="message-thread">
              <div className="thread-intro">
                <span className="thread-date"><Icon name="clock" size={13} /> LỊCH SỬ HỘI THOẠI</span>
                <h1>{activeSession?.title || "Cuộc trò chuyện"}</h1>
              </div>
              {messages.map((message) => (
                <MessageRow
                  key={message.id}
                  message={message}
                  streaming={message.id === streamingMessageId}
                />
              ))}
              {isSending && !streamingMessageId && <TypingIndicator stage={streamStage} />}
              <div ref={messageEndRef} />
            </div>
          ) : (
            <div className="welcome-view">
              <div className="welcome-orbit">
                <div className="orbit-ring orbit-ring-one" />
                <div className="orbit-ring orbit-ring-two" />
                <div className="welcome-emblem"><Icon name="scale" size={34} /></div>
                <span className="orbit-star star-one">✦</span>
                <span className="orbit-star star-two">✧</span>
              </div>
              <div className="welcome-copy">
                <span className="eyebrow"><Icon name="spark" size={14} /> VIETLAW · LEGAL ASSISTANT</span>
                <h1>Tra cứu pháp luật,<br /><em>có căn cứ.</em></h1>
                <p>Cứ nhập điều bạn muốn biết hoặc sự việc đang gặp. VietLaw sẽ tự xác định cách xử lý, tra cứu trong tài liệu đã nạp và chỉ rõ nguồn để bạn kiểm tra.</p>
              </div>
              <div className="suggestion-grid">
                {SUGGESTIONS.map((suggestion, index) => (
                  <button
                    className="suggestion-card"
                    key={suggestion.title}
                    onClick={() => applySuggestion(suggestion.prompt)}
                  >
                    <span className={`suggestion-icon suggestion-icon-${index}`}>
                      <Icon name={index === 2 ? "spark" : "file"} size={17} />
                    </span>
                    <span className="suggestion-copy">
                      <strong>{suggestion.title}</strong>
                      <span>{suggestion.prompt}</span>
                    </span>
                    <Icon name="arrow" size={15} />
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <footer className="composer-wrap">
          <form
            className="composer"
            onSubmit={(event) => void handleSend(event)}
          >
            <div className="composer-top-row">
              <span className="composer-guidance">Đặt câu hỏi hoặc mô tả tình huống, hệ thống sẽ tự xử lý</span>
              <span className="composer-limit">Tối đa 5.000 ký tự</span>
            </div>
            <div className="composer-input-row">
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(event) => {
                  setInput(event.target.value);
                  event.currentTarget.style.height = "auto";
                  event.currentTarget.style.height = `${Math.min(event.currentTarget.scrollHeight, 160)}px`;
                }}
                onKeyDown={handleTextareaKeyDown}
                placeholder="Nhập câu hỏi hoặc mô tả tình huống cần tra cứu…"
                maxLength={5000}
                rows={1}
                aria-label="Nội dung câu hỏi"
                disabled={isSending || loadingMessages}
              />
              <button className="send-button" type="submit" disabled={!input.trim() || isSending || loadingMessages} aria-label="Gửi câu hỏi">
                {isSending ? <span className="send-spinner" /> : <Icon name="send" size={18} />}
              </button>
            </div>
            <div className="composer-bottom-row">
              <span><kbd>Enter</kbd> gửi <span className="hint-divider">·</span> <kbd>Shift + Enter</kbd> xuống dòng</span>
              <span className="grounding-note"><Icon name="shield" size={13} /> Mỗi trích dẫn có thể mở để kiểm tra</span>
            </div>
          </form>
          <p className="footer-note">VietLaw hỗ trợ tra cứu luật pháp Việt Nam. VietLaw có thể mắc sai sót; vui lòng kiểm tra thông tin trước khi sử dụng.</p>
        </footer>
      </main>
    </div>
  );
}

function MessageRow({ message, streaming = false }: { message: ChatMessage; streaming?: boolean }) {
  const isUser = message.role === "user";
  return (
    <article className={`message-row ${isUser ? "from-user" : "from-assistant"}`}>
      {!isUser && <div className="assistant-avatar"><Icon name="scale" size={16} /></div>}
      <div className="message-column">
        <div className="message-author-row">
          <span className="message-author">{isUser ? "Bạn" : "VietLaw"}</span>
          <span className="message-time">{formatDate(message.created_at)}</span>
          {!isUser && message.status && (
            <span className={`answer-status status-${message.status}`}>
              <span className="answer-status-dot" />
              {streaming ? "Đang hiển thị câu trả lời đã kiểm tra" : statusLabel(message.status)}
            </span>
          )}
        </div>
        <div className={`message-bubble ${isUser ? "user-bubble" : "assistant-bubble"}`}>
          <div className="message-content">
            {message.content}
            {streaming && <span className="answer-stream-caret" aria-hidden="true" />}
          </div>
          {!isUser && !streaming && <CitationList citations={message.citations || []} />}
        </div>
      </div>
      {isUser && <div className="user-avatar">B</div>}
    </article>
  );
}

function TypingIndicator({ stage }: { stage: string | null }) {
  return (
    <div className="message-row from-assistant typing-row" aria-live="polite">
      <div className="assistant-avatar"><Icon name="scale" size={16} /></div>
      <div className="typing-card">
        <span>{progressLabel(stage)}</span>
        <span className="typing-dots"><i /><i /><i /></span>
      </div>
    </div>
  );
}

export default App;
