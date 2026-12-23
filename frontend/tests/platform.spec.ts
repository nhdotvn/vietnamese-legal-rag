import { test, expect, type Page } from "@playwright/test";

async function fixture(page: Page, role: "admin" | "user" = "user", withSource = false, unknown = false, demo?: { number: string; kind: string; start: string; note: string }) {
  const id = "11111111-1111-4111-8111-111111111111";
  const now = new Date().toISOString();
  let signedIn = false;
  const sessions: any[] = [];
  const user = { id, email: "user@example.test", aud: "authenticated", role: "authenticated", app_metadata: {}, user_metadata: {}, created_at: now };
  await page.route("http://127.0.0.1:54321/**", async route => {
    const request = route.request();
    if (request.method() === "OPTIONS") return route.fulfill({ status: 204, headers: { "Access-Control-Allow-Origin": "*", "Access-Control-Allow-Headers": "*", "Access-Control-Allow-Methods": "POST,GET,OPTIONS" } });
    signedIn = !request.url().includes("logout");
    return route.fulfill({ json: request.url().includes("token") ? { access_token: "test-access-token", refresh_token: "test-refresh-token", token_type: "bearer", expires_in: 3600, user } : { user }, headers: { "Access-Control-Allow-Origin": "*" } });
  });
  await page.route("**/api/**", async route => {
    const request = route.request();
    if (process.env.VITE_API_BASE_URL) {
      expect(request.url().startsWith(`${process.env.VITE_API_BASE_URL.replace(/\/+$/, "")}/`)).toBe(true);
    }
    const path = new URL(request.url()).pathname.replace(/^\/api/, "");
    if (path === "/auth/config") return route.fulfill({ json: { mode: "supabase", url: "http://127.0.0.1:54321", publishable_key: "test-public-key" } });
    if (!signedIn || request.headers().authorization !== "Bearer test-access-token") return route.fulfill({ status: 401, json: { detail: { code: "authentication_required" } } });
    if (path === "/me") return route.fulfill({ json: { id, email: user.email, role, is_active: true } });
    if (path === `/evidence/${id}`) return route.fulfill({ json: { chunk_id: id, citation_label: "Điều 1", text: "Nội dung nguồn thử nghiệm." } });
    if (path === "/health") return route.fulfill({ json: { status: "alive", postgres: "connected", qdrant: "connected" } });
    if (path === "/sessions" && request.method() === "GET") return route.fulfill({ json: sessions });
    if (path === "/sessions" && request.method() === "POST") {
      const session = { id: crypto.randomUUID(), title: request.postDataJSON().title, revision: 0, created_at: now, updated_at: now };
      sessions.push(session); return route.fulfill({ status: 201, json: session });
    }
    if (path.endsWith("/messages/stream")) {
      const body = request.postDataJSON();
      if (!body.client_request_id) return route.fulfill({ status: 400 });
      const session = { ...sessions[0], revision: 2 };
      const citations = withSource ? [{ chunk_id: id, document_title: "Văn bản mẫu",
        validity: { applied_on: "2024-02-01", document_type: "Luật", effective_from: unknown ? null : "2023-01-01",
          effective_to: null, amends: [], replaces: ["01/TEST"], amended_by: ["03/TEST"], uncertain: unknown }, document_number: null, article_label: "Điều 1", child_label: "Khoản 1", page_start: 1, page_end: 1 }] : [];
      if (demo && citations.length) {
        Object.assign(citations[0], { document_number: demo.number });
        Object.assign(citations[0].validity, {
          applied_on: demo.start, effective_from: demo.start, document_type: demo.kind,
          replaces: [], amended_by: [], scope_note: demo.note,
        });
      }
      const common = { session_id: session.id, turn_id: id, citations, created_at: now };
      const turn = { session, status: "insufficient_evidence", answer: "Chưa đủ bằng chứng trong tài liệu.", issues: [], model: "test", prompt_tokens: 1, completion_tokens: 1, error: null,
        user_message: { ...common, id: "user-message", sequence: 1, role: "user", content: body.content, status: null },
        assistant_message: { ...common, id: "assistant-message", sequence: 2, role: "assistant", content: "Chưa đủ bằng chứng trong tài liệu.", status: "insufficient_evidence" } };
      return route.fulfill({ contentType: "text/event-stream", body: `event: progress\ndata: {"stage":"retrieving"}\n\nevent: complete\ndata: ${JSON.stringify(turn)}\n\n` });
    }
    if (path === "/admin/users") return route.fulfill({ json: [{ id, email: user.email, role, is_active: true }] });
    if (path === "/documents" || path === "/ingestion-jobs" || path === "/admin/audit-events") return route.fulfill({ json: [] });
    return route.fulfill({ status: 404, json: { detail: { code: "not_found" } } });
  });
}

async function signIn(page: Page, path: string) {
  await page.goto(path);
  await page.getByLabel("Email", { exact: true }).fill("user@example.test");
  await page.getByLabel("Mật khẩu", { exact: true }).fill("test-password-123");
  await page.getByRole("button", { name: "Đăng nhập", exact: true }).click();
}

async function login(page: Page, path = "/") {
  await signIn(page, path);
  await expect(page.getByRole("navigation", { name: "Tài khoản" })).toBeVisible();
}

test("user signs in, receives a validated completion over SSE and signs out", async ({ page }) => {
  await fixture(page);
  await login(page);
  await expect(page.getByRole("button", { name: "Quản trị", exact: true })).toHaveCount(0);
  const input = page.locator("textarea");
  await input.fill("Điều 1 quy định gì?");
  await input.press("Enter");
  await expect(page.getByText("Chưa đủ bằng chứng trong tài liệu.", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Đăng xuất", exact: true }).click();
  await expect(page.getByRole("button", { name: "Đăng nhập", exact: true })).toBeVisible();
  await expect(page.getByText("Chưa đủ bằng chứng trong tài liệu.", { exact: true })).toHaveCount(0);
});

test("admin manages accounts and ingestion on the separate page", async ({ page }) => {
  await fixture(page, "admin");
  await login(page, "/admin");
  await expect(page.getByRole("heading", { name: "Quản trị VietLaw" })).toBeVisible();
  await expect(page.getByLabel("Quyền của user@example.test")).toBeVisible();
  await expect(page.getByRole("button", { name: "Tải PDF lên", exact: true })).toBeVisible();
});

test("main page only offers questions, even to an admin", async ({ page }) => {
  await fixture(page, "admin");
  await login(page);
  await expect(page.locator("textarea")).toBeVisible();
  await expect(page.getByRole("button", { name: "Quản trị", exact: true })).toHaveCount(0);
});

test("admin page rejects a normal user without calling admin APIs", async ({ page }) => {
  await fixture(page, "user");
  const calls: string[] = [];
  page.on("request", request => { if (/\/(admin\/users|admin\/audit-events|ingestion-jobs|documents)/.test(request.url())) calls.push(request.url()); });
  await signIn(page, "/admin");
  await expect(page.getByRole("alert")).toHaveText("Tài khoản này không có quyền truy cập trang quản trị.");
  await expect(page.getByRole("heading", { name: "Quản trị VietLaw" })).toHaveCount(0);
  expect(calls).toEqual([]);
  await page.getByRole("button", { name: "Đăng xuất", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Đăng nhập quản trị" })).toBeVisible();
  await expect(page.getByRole("button", { name: "Tạo tài khoản", exact: true })).toHaveCount(0);
});

test("a slow start explains that the server is waking up", async ({ page }) => {
  await page.clock.install();
  await fixture(page);
  let release = () => {};
  const held = new Promise<void>(resolve => { release = resolve; });
  await page.route("**/api/auth/config", async route => { await held; await route.fallback(); });
  await page.goto("/");
  await expect(page.getByText("Đang tải tài khoản…")).toBeVisible();
  await expect(page.getByText("Máy chủ đang khởi động")).toHaveCount(0);
  await page.clock.runFor(5000);
  await expect(page.getByText("Máy chủ đang khởi động")).toBeVisible();
  release();
  await expect(page.getByRole("button", { name: "Đăng nhập", exact: true })).toBeVisible();
});

const row = { id: "22222222-2222-4222-8222-222222222222", title: "Hội thoại đã lưu", revision: 0, created_at: new Date().toISOString(), updated_at: new Date().toISOString() };

test("a failed health check keeps the conversations and recovers without an alert", async ({ page }) => {
  await fixture(page);
  // React StrictMode runs effects twice in development, so toggle the outage instead of counting calls.
  let down = true;
  await page.route("**/api/health", route => down ? route.fulfill({ status: 503, json: { detail: { code: "qdrant_unavailable" } } }) : route.fallback());
  await page.route("**/api/sessions", route => route.fulfill({ json: [row] }));
  await login(page);
  await expect(page.getByText("Hội thoại đã lưu").first()).toBeVisible();
  await expect(page.getByText("Đang kết nối…")).toBeVisible();
  await expect(page.locator(".notice-banner")).toHaveCount(0);
  down = false;
  await expect(page.getByText("Hệ thống sẵn sàng")).toBeVisible({ timeout: 8000 });
});

test("conversations are retried and the alert disappears after recovery", async ({ page }) => {
  await fixture(page);
  let down = true;
  await page.route("**/api/sessions", route => down ? route.fulfill({ status: 503, json: { detail: { code: "storage_unavailable" } } }) : route.fulfill({ json: [row] }));
  await login(page);
  const alert = page.getByText("Chưa tải được danh sách hội thoại. Hệ thống đang tự thử lại.");
  await expect(alert).toBeVisible({ timeout: 8000 });
  down = false;
  await expect(page.getByText("Hội thoại đã lưu").first()).toBeVisible({ timeout: 10000 });
  await expect(alert).toHaveCount(0);
});

test("a rejected session is reported once and not retried", async ({ page }) => {
  await fixture(page);
  let calls = 0;
  await page.route("**/api/sessions", route => { calls += 1; return route.fulfill({ status: 401, json: { detail: { code: "invalid_token" } } }); });
  await login(page);
  await expect(page.getByText("Phiên đăng nhập đã hết hạn. Hãy đăng nhập lại.")).toBeVisible();
  const reported = calls;
  await page.waitForTimeout(3500);
  expect(calls).toBe(reported);
});

test("user can inspect the database source behind a citation", async ({ page }) => {
  await fixture(page, "user", true);
  await login(page);
  await page.locator("textarea").fill("Điều 1?");
  await page.locator("textarea").press("Enter");
  const meta = page.locator(".citation-validity").first();
  await expect(meta).toContainText("Ngày áp dụng 01/02/2024");
  await expect(meta).toContainText("Hiệu lực từ 01/01/2023");
  await expect(meta).toContainText("Thay thế 01/TEST");
  await expect(meta).toContainText("03/TEST (chưa hợp nhất)");
  await page.getByRole("button", { name: "Xem nội dung nguồn", exact: true }).first().click();
  await expect(page.getByText("Nội dung nguồn thử nghiệm.", { exact: true })).toBeVisible();
});

test("citation indicates missing effective date", async ({ page }) => {
  await fixture(page, "user", true, true);
  await login(page);
  await page.locator("textarea").fill("Điều 1?");
  await page.locator("textarea").press("Enter");
  const meta = page.locator(".citation-validity").first();
  await expect(meta).toContainText("Chưa đủ dữ liệu xác nhận hiệu lực");
  await expect(meta).not.toContainText("Hiệu lực từ");
});

for (const demo of [
  { number: "31/2024/QH15", kind: "Luật", start: "2024-08-01", note: "Khoản 9 Điều 60", shown: "01/08/2024" },
  { number: "91/2015/QH13", kind: "Bộ luật", start: "2017-01-01", note: "Điều 688", shown: "01/01/2017" },
]) {
  test(`citation shows general date and exception for ${demo.number}`, async ({ page }) => {
    await fixture(page, "user", true, false, demo);
    await login(page);
    await page.locator("textarea").fill(`Điều 1 của ${demo.number} ngày ${demo.start}`);
    await page.locator("textarea").press("Enter");
    const card = page.locator(".citation-card").first();
    await expect(card.locator(".citation-name")).toContainText(demo.number);
    const meta = card.locator(".citation-validity");
    await expect(meta).toContainText(demo.kind);
    await expect(meta).toContainText(`Hiệu lực từ ${demo.shown}`);
    await expect(meta).toContainText(demo.note);
  });
}
