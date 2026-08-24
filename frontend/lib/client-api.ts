"use client";
import type { ApiError } from "./types";

export class BackendError extends Error { constructor(message: string, readonly status: number) { super(message); } }
export function token(): string | null { return window.sessionStorage.getItem("hp-rag-access-token"); }
export function saveToken(value: string): void { window.sessionStorage.setItem("hp-rag-access-token", value); }
export function clearToken(): void { window.sessionStorage.removeItem("hp-rag-access-token"); }
export async function backend<T>(path: string, init: RequestInit = {}): Promise<T> {
  const accessToken = token();
  const response = await fetch(`/api/backend${path}`, { ...init, headers: { "Content-Type": "application/json", ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}), ...init.headers }, cache: "no-store" });
  const body = await response.json().catch(() => ({ error: "The backend returned an invalid response." })) as T | ApiError;
  if (!response.ok) throw new BackendError("error" in body ? body.error : "The request was denied.", response.status);
  return body as T;
}
