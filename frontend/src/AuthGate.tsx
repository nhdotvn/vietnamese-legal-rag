import { useEffect, useRef, useState, type FormEvent } from "react";
import { createClient, type Session, type SupabaseClient } from "@supabase/supabase-js";
import App from "./App";
import AdminPanel from "./AdminPanel";
import { apiUrl, request, setAccessTokenProvider } from "./api";

export interface Profile { id: string; email: string; role: "admin" | "user"; is_active: boolean }
interface Config { mode: string; url: string; publishable_key: string }

// Navigation only. The backend checks the admin role on every admin request.
const adminPortal = /^\/admin\/?$/.test(window.location.pathname);

function Loading() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = window.setTimeout(() => setSlow(true), 5000);
    return () => clearTimeout(timer);
  }, []);
  return <main className="auth-page"><div role="status"><p>Đang tải tài khoản…</p>
    {slow && <p>Máy chủ đang khởi động, có thể mất khoảng một phút.</p>}</div></main>;
}

export default function AuthGate() {
  const [config, setConfig] = useState<Config | null>(null);
  const [client, setClient] = useState<SupabaseClient | null>(null);
  const [session, setSession] = useState<Session | null>(null);
  const [profile, setProfile] = useState<Profile | null>(null);
  const [loading, setLoading] = useState(true);
  const [notice, setNotice] = useState("");
  const [signup, setSignup] = useState(false);
  const [busy, setBusy] = useState(false);
  const identity = useRef<string | null>(null);

  useEffect(() => {
    let stop: (() => void) | undefined;
    let cancelled = false;
    fetch(apiUrl("/auth/config"), { signal: AbortSignal.timeout(90000) }).then(async response => {
      if (!response.ok) throw new Error("Không tải được cấu hình đăng nhập.");
      const value: Config = await response.json();
      if (cancelled) return;
      setConfig(value);
      if (value.mode === "disabled") {
        setAccessTokenProvider(null);
        setProfile(await request<Profile>("/me"));
        setLoading(false);
        return;
      }
      if (!value.url || !value.publishable_key) throw new Error("Dịch vụ đăng nhập chưa được cấu hình.");
      const supabase = createClient(value.url, value.publishable_key);
      setClient(supabase);
      setAccessTokenProvider(async () => (await supabase.auth.getSession()).data.session?.access_token ?? null);
      const { data } = supabase.auth.onAuthStateChange((_event, next) => {
        if (!cancelled) {
          setSession(next);
          if (identity.current !== (next?.user.id ?? null)) {
            identity.current = next?.user.id ?? null;
            setProfile(null); setLoading(Boolean(next));
          }
          if (!next) setLoading(false);
        }
      });
      stop = () => data.subscription.unsubscribe();
      const initial = await supabase.auth.getSession();
      if (!cancelled) { setSession(initial.data.session); setLoading(Boolean(initial.data.session)); }
    }).catch(error => { if (!cancelled) { setNotice(error.message); setLoading(false); } });
    return () => { cancelled = true; stop?.(); };
  }, []);

  useEffect(() => {
    if (!session) return;
    let cancelled = false;
    request<Profile>("/me").then(value => { if (!cancelled) { setProfile(value); setNotice(""); } })
      .catch(error => { if (!cancelled) setNotice(error.message); })
      .finally(() => { if (!cancelled) setLoading(false); });
    return () => { cancelled = true; };
  }, [session]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!client) return;
    const data = new FormData(event.currentTarget);
    const credentials = { email: String(data.get("email")), password: String(data.get("password")) };
    setBusy(true); setNotice("");
    try {
      const result = signup ? await client.auth.signUp(credentials) : await client.auth.signInWithPassword(credentials);
      if (result.error) throw new Error(result.error.message);
      if (signup && !result.data.session) setNotice("Đã đăng ký. Hãy kiểm tra email để xác nhận tài khoản.");
    } catch (error) { setNotice(error instanceof Error ? error.message : "Đăng nhập thất bại."); }
    finally { setBusy(false); }
  }

  if (loading) return <Loading />;
  if (!profile) return <main className="auth-page"><form className="auth-card" onSubmit={submit}>
    <h1>{adminPortal ? "Đăng nhập quản trị" : "VietLaw"}</h1>
    <p>{adminPortal ? "Dành cho tài khoản quản trị VietLaw." : "Đăng nhập để tra cứu và lưu hội thoại của bạn."}</p>
    <label>Email<input name="email" type="email" required autoComplete="email" /></label>
    <label>Mật khẩu<input name="password" type="password" required minLength={signup ? 12 : 1} autoComplete={signup ? "new-password" : "current-password"} /></label>
    {notice && <p role="alert">{notice}</p>}
    <button disabled={busy || !client}>{signup ? "Đăng ký" : "Đăng nhập"}</button>
    {!client && <button type="button" onClick={() => window.location.reload()}>Thử tải lại</button>}
    {!adminPortal && <button type="button" onClick={() => { setSignup(!signup); setNotice(""); }}>{signup ? "Đã có tài khoản" : "Tạo tài khoản"}</button>}
    {session && <button type="button" onClick={() => void client?.auth.signOut()}>Đăng xuất</button>}
  </form></main>;

  const signOut = () => { localStorage.removeItem(`vietlaw.activeSessionId.${profile.id}`); void client?.auth.signOut(); };
  if (adminPortal && profile.role !== "admin") return <main className="auth-page"><section className="auth-card">
    <h1>Quản trị</h1><p role="alert">Tài khoản này không có quyền truy cập trang quản trị.</p>
    <a href="/">Về trang hỏi đáp</a>
    <button type="button" onClick={signOut}>Đăng xuất</button>
  </section></main>;

  return <><nav className="account-bar" aria-label="Tài khoản">
    <span>{profile.email}</span>
    {adminPortal && <a href="/">Trang hỏi đáp</a>}
    {config?.mode !== "disabled" && <button onClick={signOut}>Đăng xuất</button>}
  </nav>{adminPortal ? <AdminPanel /> : <App key={profile.id} userId={profile.id} />}</>;
}
