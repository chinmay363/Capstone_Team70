"use client";
import type { ApiError } from "./types";

export class BackendError extends Error { constructor(message: string, readonly status: number) { super(message); } }
export type ResponseDecoder<T> = (value: unknown) => value is T;

function isApiError(value: unknown): value is ApiError {
  return typeof value === "object" && value !== null && "error" in value && typeof value.error === "string";
}

export function token(): string | null { return window.sessionStorage.getItem("hp-rag-access-token"); }
export function saveToken(value: string): void { window.sessionStorage.setItem("hp-rag-access-token", value); }
export function clearToken(): void { window.sessionStorage.removeItem("hp-rag-access-token"); }
export async function backend<T>(path: string, decode: ResponseDecoder<T>, init: RequestInit = {}): Promise<T> {
  const accessToken = token();
  const response = await fetch(`/api/backend${path}`, { ...init, headers: { "Content-Type": "application/json", ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}), ...init.headers }, cache: "no-store" });
  const body: unknown = await response.json().catch(() => ({ error: "The backend returned an invalid response." }));
  if (!response.ok) throw new BackendError(isApiError(body) ? body.error : "The request was denied.", response.status);
  if (!decode(body)) throw new BackendError("The backend returned an invalid response.", response.status);
  return body;
}
