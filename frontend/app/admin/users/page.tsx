"use client";
import { FormEvent, useEffect, useState } from "react";
import { AuthenticatedPage } from "@/components/authenticated-page";
import { backend, BackendError } from "@/lib/client-api";
import { isProfiles, isUnknown, type Profile } from "@/lib/types";

const CLEARANCES = ["L0", "L1", "L2", "L3", "L4"];

function UserDirectory({ dataset }: { dataset: string }) {
  const [users, setUsers] = useState<Profile[]>([]);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [editing, setEditing] = useState<Profile | null>(null);
  const [formKey, setFormKey] = useState(0);

  function reload() {
    return backend(`/admin/users?dataset=${encodeURIComponent(dataset)}`, isProfiles).then(setUsers);
  }
  useEffect(() => { reload().catch((value: unknown) => setError(value instanceof BackendError ? value.message : "User directory is unavailable.")); }, [dataset]); // eslint-disable-line react-hooks/exhaustive-deps

  function startEdit(user: Profile) { setEditing(user); setFormKey((key) => key + 1); setError(""); setNotice(""); window.scrollTo({ top: 0, behavior: "smooth" }); }
  function cancelEdit() { setEditing(null); setFormKey((key) => key + 1); }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError(""); setNotice("");
    const formElement = event.currentTarget;
    const form = new FormData(formElement);
    const password = String(form.get("password") ?? "");
    if (password !== String(form.get("password_confirm") ?? "")) { setError("The two passwords do not match."); return; }
    if (!editing && password.length < 12) { setError("A new user needs a password of at least 12 characters."); return; }
    if (password && password.length < 12) { setError("Passwords must contain at least 12 characters."); return; }
    const body: Record<string, unknown> = {
      dataset,
      user_id: editing ? editing.user_id : form.get("user_id"),
      role: form.get("role"), department: form.get("department"), clearance_level: form.get("clearance_level"),
      purpose: form.get("purpose"), status: form.get("status"),
      dataset_scope: editing?.dataset_scope.length ? editing.dataset_scope : [dataset],
      access_labels: String(form.get("access_labels") ?? "").split(",").map((item) => item.trim()).filter(Boolean),
    };
    if (password) body.password = password;
    try {
      await backend("/admin/users", isUnknown, { method: "POST", body: JSON.stringify(body) });
      setNotice(editing ? `User ${editing.user_id} was updated${password ? " and the password was changed" : ""}.` : "User was created. They can now sign in with the password you set.");
      setEditing(null); setFormKey((key) => key + 1); formElement.reset();
      await reload();
    } catch (value) { setError(value instanceof BackendError ? value.message : "User change was denied."); }
  }

  const current = editing;
  return <section className="workspace">
    <div className="page-heading"><div><p className="eyebrow">Authorized identity administration</p><h1>Users and attributes</h1><p>The backend, not this display, authorizes identity changes.</p></div></div>
    {error && <p className="notice error">{error}</p>}
    {notice && <p className="notice success">{notice}</p>}
    <form key={formKey} className="query-form" onSubmit={submit} autoComplete="off">
      <h2 style={{ margin: 0 }}>{current ? `Edit ${current.user_id}` : "Create user"}</h2>
      <label>User ID<input name="user_id" required defaultValue={current?.user_id ?? ""} readOnly={Boolean(current)} /></label>
      <label>Role<input name="role" required defaultValue={current?.role ?? ""} /></label>
      <label>Department<input name="department" required defaultValue={current?.department ?? ""} /></label>
      <label>Clearance<select name="clearance_level" defaultValue={current?.clearance_level ?? "L1"} required>{CLEARANCES.map((level) => <option key={level} value={level}>{level}</option>)}</select></label>
      <label>Purpose<input name="purpose" defaultValue={current?.purpose ?? "research"} required /></label>
      <label>Status<select name="status" defaultValue={current?.status ?? "active"} required><option value="active">active</option><option value="inactive">inactive</option></select></label>
      <label>Accessibility labels<input name="access_labels" placeholder="finance, pii" defaultValue={(current?.access_labels ?? []).join(", ")} /></label>
      <label>{current ? "New password (leave blank to keep the current one)" : "Password (at least 12 characters)"}<input name="password" type="password" autoComplete="new-password" minLength={12} required={!current} /></label>
      <label>Confirm password<input name="password_confirm" type="password" autoComplete="new-password" required={!current} /></label>
      <div style={{ display: "flex", gap: 10 }}>
        <button>{current ? "Save changes" : "Create user"}</button>
        {current && <button type="button" className="secondary" onClick={cancelEdit}>Cancel</button>}
      </div>
    </form>
    <section className="panel"><h2>Provisioned users</h2>{users.length ? <table><thead><tr><th>User</th><th>Role</th><th>Department</th><th>Clearance</th><th>Labels</th><th>Status</th><th></th></tr></thead><tbody>{users.map((user) => <tr key={user.user_id}><td>{user.user_id}</td><td>{user.role}</td><td>{user.department}</td><td>{user.clearance_level}</td><td>{(user.access_labels ?? []).join(", ") || "none"}</td><td>{user.status}</td><td><button type="button" className="secondary" onClick={() => startEdit(user)}>Edit</button></td></tr>)}</tbody></table> : <p className="muted">No authorized user records are available.</p>}</section>
  </section>;
}
export default function UsersPage() { return <AuthenticatedPage adminOnly>{(profile) => <UserDirectory dataset={profile.dataset_scope[0] ?? ""} />}</AuthenticatedPage>; }
