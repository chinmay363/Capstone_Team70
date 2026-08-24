export type Profile = { user_id: string; role: string; department: string; clearance_level: string; dataset_scope: string[]; purpose: string; status: string };
export type Citation = { dataset: string; document_id: string; chunk_id: string; chunk_index: number; version: number };
export type QueryResult = { request_id: string; response: string; model: string; citations: Citation[]; privacy_release: boolean };
export type DocumentStatus = { document_id: string; dataset: string; version: number; lifecycle: string; chunk_count: number };
export type ApiError = { error: string };
