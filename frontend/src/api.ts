export interface SessionRecord {
  id: string;
  title: string | null;
  revision: number;
  created_at: string;
  updated_at: string;
}

export interface Citation {
  validity?: {
    applied_on: string;
    effective_from: string | null;
    effective_to: string | null;
    document_type: string | null;
    amends: string[];
    replaces: string[];
    amended_by: string[];
    uncertain: boolean;
    scope_note?: string;
  } | null;
  chunk_id: string;
  document_title: string;
  document_number: string | null;
  article_label: string | null;
  child_label: string | null;
  page_start: number | null;
  page_end: number | null;
  issue_index?: number;
  issue_status?: string;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  sequence: number;
  turn_id: string | null;
  role: "user" | "assistant";
  content: string;
  status: string | null;
  citations: Citation[];
  created_at: string;
}

export interface ChatIssue {
  index: number;
  status: string;
  answer: string | null;
  evidence_status: string;
  citations: Citation[];
}

export interface ChatTurn {
  session: SessionRecord;
  user_message: ChatMessage;
  assistant_message: ChatMessage;
  status: string;
  answer: string;
  issues: ChatIssue[];
  model: string | null;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  error: { code: string | null; type: string | null } | null;
}

interface HistoryPage {
  session: SessionRecord;
  messages: ChatMessage[];
  next_after_sequence: number | null;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string | null;

  constructor(message: string, status: number, code: string | null = null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

const MESSAGE_BY_ERROR_CODE: Record<string, string> = {
  authentication_required: "Bạn cần đăng nhập để tiếp tục.",
  invalid_token: "Phiên đăng nhập đã hết hạn. Hãy đăng nhập lại.",
  account_disabled: "Tài khoản đã bị vô hiệu hóa.",
  admin_required: "Thao tác này cần quyền quản trị.",
  active_turn_limit: "Một câu hỏi của bạn đang được xử lý. Hãy chờ hoàn tất.",
  rate_limit_exceeded: "Bạn gửi câu hỏi quá nhanh. Hãy thử lại sau một phút.",
  daily_quota_exceeded: "Bạn đã sử dụng hết số lượt hỏi trong ngày.",
  global_budget_exhausted: "Hệ thống đã đạt giới hạn sử dụng hôm nay.",
  turn_in_progress: "Câu hỏi đang được xử lý. Đang kiểm tra kết quả.",
  turn_interrupted: "Lượt xử lý bị gián đoạn. Hãy kiểm tra lịch sử trước khi gửi lại.",
  session_not_found: "Không tìm thấy cuộc trò chuyện này.",
  session_revision_conflict:
    "Cuộc trò chuyện vừa thay đổi. Đã tải lại lịch sử, hãy gửi lại câu hỏi.",
  session_changed_during_turn:
    "Cuộc trò chuyện đã thay đổi trong lúc xử lý. Hãy tải lại lịch sử.",
  storage_unavailable: "Không đọc hoặc lưu được dữ liệu hội thoại.",
  storage_write_failed: "Câu trả lời được tạo nhưng chưa lưu được vào lịch sử.",
  retrieval_unavailable: "Dịch vụ tra cứu hiện chưa sẵn sàng.",
  retrieval_provider_error: "Nhà cung cấp dịch vụ tra cứu đang gặp lỗi.",
  invalid_request: "Dữ liệu gửi lên chưa hợp lệ.",
  chat_stream_failed: "Luồng trả lời bị gián đoạn. Hãy tải lại lịch sử rồi thử lại.",
};

function apiErrorFromDetail(detail: any, status: number): ApiError {
  const code = typeof detail?.code === "string" ? detail.code : null;
  const message = code
    ? MESSAGE_BY_ERROR_CODE[code] || detail?.message
    : null;
  return new ApiError(
    message || `Yêu cầu thất bại (${status}). Hãy thử lại sau.`,
    status,
    code,
  );
}

let tokenProvider: (() => Promise<string | null>) | null = null;

// Public URL only. All VITE_* values are included in the browser bundle.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/+$/, "");

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export function setAccessTokenProvider(provider: (() => Promise<string | null>) | null) {
  tokenProvider = provider;
}

async function authHeaders(): Promise<Record<string, string>> {
  const token = await tokenProvider?.();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      // Free hosting may need time to wake up. Never retry a mutation blindly.
      signal: AbortSignal.timeout(init?.body instanceof FormData ? 120000 : 90000),
      ...init,
      headers: {
        ...(init?.body && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
        ...await authHeaders(),
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiError("Không kết nối được backend. Hãy kiểm tra dịch vụ đang chạy.", 0);
  }

  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (response.ok) return data as T;

  // A provider/model failure may still include a persisted assistant message.
  if (response.status === 502 && data?.assistant_message) {
    return data as T;
  }

  throw apiErrorFromDetail(data?.detail, response.status);
}

export function checkHealth(): Promise<{ status: string; postgres: string }> {
  return request("/health");
}

export function listSessions(): Promise<SessionRecord[]> {
  return request("/sessions");
}

export function createSession(title: string): Promise<SessionRecord> {
  return request("/sessions", {
    method: "POST",
    body: JSON.stringify({ title }),
  });
}

export async function loadMessages(sessionId: string): Promise<HistoryPage> {
  const first = await request<HistoryPage>(
    `/sessions/${sessionId}/messages?limit=100`,
  );
  const messages = [...first.messages];
  let cursor = first.next_after_sequence;
  let latestSession = first.session;

  while (cursor !== null) {
    const page = await request<HistoryPage>(
      `/sessions/${sessionId}/messages?after_sequence=${cursor}&limit=100`,
    );
    messages.push(...page.messages);
    latestSession = page.session;
    if (page.next_after_sequence === cursor) break;
    cursor = page.next_after_sequence;
  }

  return { session: latestSession, messages, next_after_sequence: null };
}

export async function streamChatMessage(
  sessionId: string,
  content: string,
  expectedRevision: number,
  onProgress: (stage: string) => void,
): Promise<ChatTurn> {
  const requestId = crypto.randomUUID();
  try {
    return await sendStream(sessionId, content, expectedRevision, onProgress, requestId);
  } catch (error) {
    if (error instanceof ApiError && error.status !== 0 && error.code !== "chat_stream_failed" && error.code !== "turn_in_progress") throw error;
    onProgress("recovering");
    const recoverUntil = Date.now() + 210000;
    for (let attempt = 0; attempt < 95 && Date.now() < recoverUntil; attempt += 1) {
      await new Promise(resolve => window.setTimeout(resolve, 2000));
      try {
        const turn = await request<{status: string; http_status: number; response: any}>(`/sessions/${sessionId}/requests/${requestId}`);
        if (turn.status === "running") continue;
        if (turn.response?.assistant_message) return turn.response as ChatTurn;
        throw apiErrorFromDetail(turn.response?.detail, turn.http_status || 503);
      } catch (pollError) {
        if (pollError instanceof ApiError && (pollError.status === 0 || (pollError.status === 404 && attempt < 3))) continue;
        throw pollError;
      }
    }
    throw new ApiError("Câu hỏi vẫn chưa hoàn tất. Hãy kiểm tra lịch sử trước khi gửi lại.", 0);
  }
}

async function sendStream(
  sessionId: string, content: string, expectedRevision: number,
  onProgress: (stage: string) => void, requestId: string,
): Promise<ChatTurn> {
  let response: Response;
  try {
    response = await fetch(apiUrl(`/sessions/${sessionId}/messages/stream`), {
      method: "POST",
      signal: AbortSignal.timeout(210000),
      headers: { "Content-Type": "application/json", ...await authHeaders() },
      body: JSON.stringify({
        content,
        message_type: "auto",
        expected_revision: expectedRevision,
        client_request_id: requestId,
      }),
    });
  } catch {
    throw new ApiError("Không kết nối được backend. Hãy kiểm tra dịch vụ đang chạy.", 0);
  }

  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw apiErrorFromDetail(data?.detail, response.status);
  }
  if (!response.body) {
    throw new ApiError("Backend không hỗ trợ luồng trả lời.", response.status);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let completed: ChatTurn | null = null;
  let streamError: ApiError | null = null;

  const consumeEvent = (block: string) => {
    let eventName = "message";
    const data: string[] = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) eventName = line.slice(6).trim();
      else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
    }
    if (!data.length) return;

    let payload: any;
    try {
      payload = JSON.parse(data.join("\n"));
    } catch {
      streamError = new ApiError("Backend gửi dữ liệu streaming không hợp lệ.", response.status);
      return;
    }

    if (eventName === "progress" && typeof payload.stage === "string") {
      onProgress(payload.stage);
    } else if (eventName === "complete") {
      completed = payload as ChatTurn;
    } else if (eventName === "error") {
      streamError = apiErrorFromDetail(payload.detail, payload.status_code || response.status);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";
    blocks.forEach(consumeEvent);
    if (done) {
      if (buffer.trim()) consumeEvent(buffer);
      break;
    }
  }

  if (streamError) throw streamError;
  if (!completed) {
    throw new ApiError("Luồng trả lời kết thúc trước khi có câu trả lời hoàn chỉnh.", response.status, "chat_stream_failed");
  }
  return completed;
}

export function deleteSession(sessionId: string): Promise<void> {
  return request(`/sessions/${sessionId}`, { method: "DELETE" });
}
