"use client";
import { FormEvent, useState } from "react";
import { backend, saveToken, BackendError } from "@/lib/client-api";
import { isLoginResult } from "@/lib/types";

export default function LoginPage() {
  const [userId, setUserId] = useState(""); const [password, setPassword] = useState(""); const [error, setError] = useState(""); const [busy, setBusy] = useState(false);
  async function submit(event: FormEvent) { event.preventDefault(); setBusy(true); setError(""); try { const result = await backend("/auth/login", isLoginResult, { method: "POST", body: JSON.stringify({ user_id: userId, password }) }); saveToken(result.access_token); location.assign(["admin", "administrator"].includes(result.user.role.toLowerCase()) ? "/admin" : "/user"); } catch (value) { setError(value instanceof BackendError ? value.message : "Login was not completed."); } finally { setBusy(false); } }
  return <main className="login"><section className="login-card"><p className="eyebrow">Protected retrieval</p><h1>Sign in to HP-RAG</h1><p>Authentication and all access decisions are enforced by the backend.</p><form onSubmit={submit}><label>User ID<input value={userId} onChange={(event) => setUserId(event.target.value)} autoComplete="username" required /></label><label>Password<input value={password} onChange={(event) => setPassword(event.target.value)} type="password" autoComplete="current-password" required /></label>{error && <p className="error" role="alert">{error}</p>}<button disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button></form></section></main>;
}
