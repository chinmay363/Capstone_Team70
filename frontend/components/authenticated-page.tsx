"use client";
import { useEffect, useState } from "react";
import { backend, BackendError } from "@/lib/client-api";
import { isProfile, type Profile } from "@/lib/types";
import { AppShell } from "./app-shell";

export function AuthenticatedPage({ children, adminOnly = false }: { children: (profile: Profile) => React.ReactNode; adminOnly?: boolean }) {
  const [profile, setProfile] = useState<Profile>(); const [error, setError] = useState<string>();
  useEffect(() => { backend("/auth/me", isProfile).then(setProfile).catch((value: unknown) => setError(value instanceof BackendError ? value.message : "Unable to verify your session.")); }, []);
  if (error) return <main className="center-card"><h1>Session unavailable</h1><p>{error}</p><a href="/login">Return to login</a></main>;
  if (!profile) return <main className="center-card" aria-busy="true">Loading your authorized workspace…</main>;
  if (adminOnly && !["admin", "administrator"].includes(profile.role.toLowerCase())) return <main className="center-card"><h1>Access denied</h1><p>Your backend-authorized role does not permit administrative access.</p><a href="/user">Return to workspace</a></main>;
  return <AppShell profile={profile}>{children(profile)}</AppShell>;
}
