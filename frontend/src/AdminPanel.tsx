import { useCallback, useEffect, useState, type FormEvent } from "react";
import { request } from "./api";
import type { Profile } from "./AuthGate";

interface Job { id: string; title: string; status: string; stage: string; attempt_count: number; progress_current: number; progress_total: number | null; error_code: string | null }
interface Document { id: string; title: string; document_number: string | null; status: string }
interface Audit { id: string; action: string; target_id: string; created_at: string }

export default function AdminPanel() {
  const [users, setUsers] = useState<Profile[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [documents, setDocuments] = useState<Document[]>([]);
  const [audit, setAudit] = useState<Audit[]>([]);
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const refresh = useCallback(async () => {
    const [u, j, d, a] = await Promise.all([request<Profile[]>("/admin/users"), request<Job[]>("/ingestion-jobs"), request<Document[]>("/documents"), request<Audit[]>("/admin/audit-events")]);
    setUsers(u); setJobs(j); setDocuments(d); setAudit(a);
  }, []);
  useEffect(() => {
    let alive = true;
    const load = () => { if (alive) void refresh().catch(error => { if (alive) setNotice(error.message); }); };
    load(); const timer = window.setInterval(load, 10000);
    return () => { alive = false; clearInterval(timer); };
  }, [refresh]);
  async function perform(action: () => Promise<unknown>) {
    setBusy(true); setNotice("");
    try { await action(); await refresh(); }
    catch (error) { setNotice(error instanceof Error ? error.message : "Thao tác thất bại."); }
    finally { setBusy(false); }
  }
  async function createUser(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); const form = event.currentTarget; const data = new FormData(form);
    await perform(async () => { await request("/admin/users", { method: "POST", body: JSON.stringify({ email: data.get("email"), password: data.get("password") || null }) }); form.reset(); });
  }
  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault(); const form = event.currentTarget;
    await perform(async () => { await request("/documents", { method: "POST", body: new FormData(form) }); form.reset(); });
  }
  return <main className="admin-page"><h1>Quản trị VietLaw</h1>
    {notice && <p role="alert">{notice}</p>}
    <section><h2>Tài khoản</h2><form className="admin-form" onSubmit={createUser}>
      <input name="email" type="email" aria-label="Email user mới" placeholder="Email" required />
      <input name="password" type="password" aria-label="Mật khẩu user mới" placeholder="Mật khẩu (bỏ trống để mời qua email)" minLength={12} autoComplete="new-password" />
      <button disabled={busy}>Tạo / mời tài khoản</button>
    </form><div className="admin-table"><table><thead><tr><th>Email</th><th>Quyền</th><th>Trạng thái</th><th>Thao tác</th></tr></thead><tbody>
      {users.map(user => <tr key={user.id}><td>{user.email}</td><td><select aria-label={`Quyền của ${user.email}`} value={user.role} disabled={busy} onChange={event => { const role = event.target.value; if (window.confirm(`Đổi quyền của ${user.email} thành ${role}?`)) void perform(() => request(`/admin/users/${user.id}`, { method: "PATCH", body: JSON.stringify({ role }) })); }}><option value="user">User</option><option value="admin">Admin</option></select></td><td>{user.is_active ? "Hoạt động" : "Đã khóa"}</td><td><button disabled={busy} onClick={() => { if (window.confirm(`Thay đổi trạng thái tài khoản ${user.email}?`)) void perform(() => request(`/admin/users/${user.id}`, { method: "PATCH", body: JSON.stringify({ is_active: !user.is_active }) })); }}>{user.is_active ? "Khóa" : "Mở khóa"}</button></td></tr>)}
    </tbody></table></div></section>
    <section><h2>Thêm tài liệu</h2><form className="admin-form" onSubmit={upload}>
      <input name="title" aria-label="Tên tài liệu" placeholder="Tên tài liệu" required maxLength={500} />
      <input name="document_number" aria-label="Số văn bản" placeholder="Số văn bản" maxLength={100} />
      <input name="document_type" aria-label="Loại văn bản" placeholder="Loại văn bản" maxLength={100} />
      <label>Hiệu lực từ <input type="date" name="effective_from" /></label>
      <label>Ngày cuối còn hiệu lực <input type="date" name="effective_to" /></label>
      <input name="amends" aria-label="Sửa đổi" placeholder="Số hiệu được sửa đổi, cách nhau bằng dấu phẩy" maxLength={2000} />
      <input name="replaces" aria-label="Thay thế" placeholder="Số hiệu bị thay thế, cách nhau bằng dấu phẩy" maxLength={2000} />
      <input name="file" aria-label="File PDF" type="file" accept="application/pdf,.pdf" required />
      <button disabled={busy}>Tải PDF lên</button>
    </form><ul>{documents.map(doc => <li key={doc.id}>{doc.title} {doc.document_number} — {doc.status}</li>)}</ul></section>
    <section><h2>Tiến độ xử lý</h2><div className="admin-table"><table><thead><tr><th>Tài liệu</th><th>Trạng thái</th><th>Tiến độ</th><th>Lần thử</th><th>Lỗi</th><th /></tr></thead><tbody>
      {jobs.map(job => <tr key={job.id}><td>{job.title}</td><td>{job.status} / {job.stage}</td><td>{job.progress_current}/{job.progress_total ?? "?"}</td><td>{job.attempt_count}</td><td>{job.error_code}</td><td>{job.status === "failed" && <button disabled={busy} onClick={() => void perform(() => request(`/ingestion-jobs/${job.id}/retry`, { method: "POST" }))}>Thử lại</button>}</td></tr>)}
    </tbody></table></div></section>
    <section><h2>Nhật ký quản trị</h2><ul>{audit.map(item => <li key={item.id}>{new Date(item.created_at).toLocaleString("vi-VN")} — {item.action} — {item.target_id}</li>)}</ul></section>
  </main>;
}
