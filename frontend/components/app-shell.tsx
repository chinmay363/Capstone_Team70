"use client";
import Link from "next/link";
import { clearToken } from "@/lib/client-api";
import type { Profile } from "@/lib/types";

export function AppShell({ profile, children }: { profile: Profile; children: React.ReactNode }) {
  const admin = ["admin", "administrator"].includes(profile.role.toLowerCase());
  return <main className="shell"><header><Link href="/user" className="brand">HP-RAG</Link><nav><Link href="/user">Workspace</Link>{admin && <><Link href="/admin">Administration</Link><Link href="/admin/users">Users</Link></>}<button className="link-button" onClick={() => { clearToken(); location.assign("/login"); }}>Sign out</button></nav></header><section className="identity"><span>{profile.user_id}</span><span>{profile.role}</span><span>{profile.clearance_level}</span></section>{children}</main>;
}
