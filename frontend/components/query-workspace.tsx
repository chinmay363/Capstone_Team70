"use client";
import { FormEvent, useState } from "react";
import { backend, BackendError } from "@/lib/client-api";
import { isQueryResult, type Profile, type QueryResult } from "@/lib/types";

export function QueryWorkspace({ profile }: { profile: Profile }) {
  const [question, setQuestion] = useState(""); const [result, setResult] = useState<QueryResult>(); const [error, setError] = useState(""); const [busy, setBusy] = useState(false);
  const dataset = profile.dataset_scope[0] ?? "";
  async function submit(event: FormEvent) { event.preventDefault(); setBusy(true); setError(""); setResult(undefined); try { setResult(await backend("/query", isQueryResult, { method: "POST", body: JSON.stringify({ question, dataset, purpose: profile.purpose, top_k: 5 }) })); } catch (value) { setError(value instanceof BackendError ? value.message : "The protected query could not be completed."); } finally { setBusy(false); } }
  return <section className="workspace"><div className="page-heading"><div><p className="eyebrow">Authorized research workspace</p><h1>Ask the protected knowledge base</h1><p>Only backend-authorized context can be used to produce a response.</p></div></div><form className="query-form" onSubmit={submit}><label>Question<textarea value={question} onChange={(event) => setQuestion(event.target.value)} maxLength={4000} placeholder="Ask a question about documents you are authorized to access." required /></label><button disabled={busy}>{busy ? "Querying securely…" : "Submit query"}</button></form>{error && <section className="notice error" role="alert"><h2>Request not completed</h2><p>{error}</p></section>}{result && <section className="answer"><div className="answer-title"><h2>Authorized response</h2></div><p className="response">{result.response}</p><h3>Citations</h3>{result.citations.length ? <ul className="citations">{result.citations.map((citation) => <li key={citation.chunk_id}><strong>{citation.document_id}</strong> · chunk {citation.chunk_index + 1} · version {citation.version}</li>)}</ul> : <p className="muted">No authorized citations were released.</p>}</section>}</section>;
}
