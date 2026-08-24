import { NextRequest, NextResponse } from "next/server";

const backendUrl = process.env.HP_RAG_BACKEND_URL;
async function proxy(request: NextRequest, segments: string[]) {
  if (!backendUrl) return NextResponse.json({ error: "Backend API is not configured." }, { status: 503 });
  const target = new URL(`/api/${segments.join("/")}${request.nextUrl.search}`, backendUrl);
  const headers = new Headers({ "content-type": request.headers.get("content-type") ?? "application/json" });
  const authorization = request.headers.get("authorization");
  if (authorization) headers.set("authorization", authorization);
  const body = ["GET", "HEAD"].includes(request.method) ? undefined : await request.text();
  const response = await fetch(target, { method: request.method, headers, body, cache: "no-store" });
  return new NextResponse(response.body, { status: response.status, headers: { "content-type": response.headers.get("content-type") ?? "application/json" } });
}
export async function GET(request: NextRequest, context: { params: Promise<{ path: string[] }> }) { return proxy(request, (await context.params).path); }
export async function POST(request: NextRequest, context: { params: Promise<{ path: string[] }> }) { return proxy(request, (await context.params).path); }
export async function PATCH(request: NextRequest, context: { params: Promise<{ path: string[] }> }) { return proxy(request, (await context.params).path); }
export async function DELETE(request: NextRequest, context: { params: Promise<{ path: string[] }> }) { return proxy(request, (await context.params).path); }
