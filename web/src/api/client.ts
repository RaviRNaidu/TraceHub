export type RetrievalStrategy = "vector" | "hybrid" | "hybrid_rerank";
export type ChunkStrategy = "fixed" | "structured";
export type SourceType = "docs" | "code" | "postmortem";

export interface SearchFilters {
  source_type: SourceType | null;
  repo: string | null;
}

export interface CandidateChunk {
  id: string;
  citation_label: string | null;
  repo: string;
  rel_path: string;
  source_type: SourceType;
  title: string | null;
  heading_path: string | null;
  symbol_name: string | null;
  start_line: number | null;
  end_line: number | null;
  lexical_rank: number | null;
  vector_rank: number | null;
  cosine_sim: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  injection_flagged: boolean;
  content: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  database: { connected: boolean; pgvector_version: string | null };
  embeddings: {
    provider: string;
    model: string;
    dim: number;
    api_key_configured: boolean;
  };
  reranker: { model: string; loaded: boolean };
  llm: { model: string; api_key_configured: boolean };
}

export interface CompareRequest {
  query: string;
  chunk_strategy: ChunkStrategy;
  top_k: number;
  filters: SearchFilters;
}

export interface CompareStrategyResult {
  latency_ms: number;
  rerank_ms: number;
  candidates: CandidateChunk[];
}

export interface CompareResponse {
  query: string;
  chunk_strategy: ChunkStrategy;
  embed_ms: number;
  results: Record<RetrievalStrategy, CompareStrategyResult>;
}

export interface AskRequest {
  query: string;
  strategy: RetrievalStrategy;
  chunk_strategy: ChunkStrategy;
  top_k: number;
  filters: SearchFilters;
  bypass_cache: boolean;
}

export interface AskSourcesEvent {
  candidates: CandidateChunk[];
  retrieval_ms: number;
  rerank_ms: number;
}

export interface AskTokenEvent {
  delta: string;
}

export interface AskDoneEvent {
  trace_id: string;
  abstained: boolean;
  cache_hit: boolean;
  injection_flagged: boolean;
  citation_valid_rate: number | null;
  invalid_citations: string[];
  model_name: string | null;
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
  prompt_tokens: number | null;
  completion_tokens: number | null;
  answer_text: string;
}

export interface AskErrorEvent {
  code: string;
  message: string;
  retry_after_seconds?: number | null;
}

export interface AskStreamHandlers {
  onSources: (payload: AskSourcesEvent) => void;
  onToken: (payload: AskTokenEvent) => void;
  onDone: (payload: AskDoneEvent) => void;
  onError: (payload: AskErrorEvent) => void;
}

export interface TraceSummary {
  id: string;
  query_text: string;
  strategy: RetrievalStrategy;
  chunk_strategy: ChunkStrategy;
  retrieval_ms: number;
  rerank_ms: number;
  generation_ms: number;
  total_ms: number;
  abstained: boolean;
  cache_hit: boolean;
  injection_flagged: boolean;
  citation_valid_rate: number | null;
  model_name: string | null;
  created_at: string;
}

export interface TraceListResponse {
  items: TraceSummary[];
  total: number;
}

export interface TraceDetail extends TraceSummary {
  filters: Record<string, unknown>;
  invalid_citations: string[];
  prompt_tokens: number | null;
  completion_tokens: number | null;
  candidates: CandidateChunk[];
  answer_text: string | null;
}

export interface IngestRequest {
  path_or_url: string;
  repo_name: string;
  strategy: ChunkStrategy;
}

export interface IngestResponse {
  job_id: string;
  status: string;
}

export interface JobStatusResponse {
  id: string;
  source_label: string;
  strategy: ChunkStrategy;
  status: "queued" | "running" | "completed" | "failed";
  files_scanned: number;
  files_skipped: number;
  chunks_written: number;
  error_message: string | null;
  started_at: string;
  finished_at: string | null;
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "";

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

async function parseErrorMessage(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: unknown };
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail
        .map((item) =>
          typeof item === "object" && item !== null && "msg" in item
            ? String((item as { msg: unknown }).msg)
            : JSON.stringify(item),
        )
        .join("; ");
    }
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with HTTP ${resp.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const resp = await fetch(apiUrl("/api/health"));
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as HealthResponse;
}

export async function postCompare(body: CompareRequest): Promise<CompareResponse> {
  const resp = await fetch(apiUrl("/api/compare"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as CompareResponse;
}

export async function streamAsk(
  body: AskRequest,
  handlers: AskStreamHandlers,
  signal?: AbortSignal,
): Promise<void> {
  const resp = await fetch(apiUrl("/api/ask"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "text/event-stream",
    },
    body: JSON.stringify(body),
    signal,
  });

  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  if (!resp.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatchBlock = (rawBlock: string): void => {
    const trimmed = rawBlock.trim();
    if (!trimmed) return;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const jsonStr = dataLines.join("\n");
    const parsed = JSON.parse(jsonStr) as Record<string, unknown>;

    if (eventName === "sources") {
      handlers.onSources(parsed as unknown as AskSourcesEvent);
    } else if (eventName === "token") {
      handlers.onToken(parsed as unknown as AskTokenEvent);
    } else if (eventName === "done") {
      handlers.onDone(parsed as unknown as AskDoneEvent);
    } else if (eventName === "error") {
      handlers.onError(parsed as unknown as AskErrorEvent);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      if (buffer.trim()) {
        dispatchBlock(buffer);
      }
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      dispatchBlock(part);
    }
  }
}

export async function fetchTraces(params: {
  limit?: number;
  offset?: number;
  abstained?: boolean | null;
  injection_flagged?: boolean | null;
}): Promise<TraceListResponse> {
  const qs = new URLSearchParams();
  qs.set("limit", String(params.limit ?? 25));
  qs.set("offset", String(params.offset ?? 0));
  if (params.abstained !== null && params.abstained !== undefined) {
    qs.set("abstained", String(params.abstained));
  }
  if (params.injection_flagged !== null && params.injection_flagged !== undefined) {
    qs.set("injection_flagged", String(params.injection_flagged));
  }

  const resp = await fetch(apiUrl(`/api/traces?${qs.toString()}`));
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as TraceListResponse;
}

export async function fetchTraceDetail(traceId: string): Promise<TraceDetail> {
  const resp = await fetch(apiUrl(`/api/traces/${encodeURIComponent(traceId)}`));
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as TraceDetail;
}

export async function postIngest(body: IngestRequest): Promise<IngestResponse> {
  const resp = await fetch(apiUrl("/api/ingest"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as IngestResponse;
}

export async function fetchJobStatus(jobId: string): Promise<JobStatusResponse> {
  const resp = await fetch(apiUrl(`/api/jobs/${encodeURIComponent(jobId)}`));
  if (!resp.ok) {
    throw new Error(await parseErrorMessage(resp));
  }
  return (await resp.json()) as JobStatusResponse;
}

export async function postUpload(file: File, repo: string, strategy: ChunkStrategy, type: SourceType): Promise<IngestResponse> {
  const body = new FormData();
  body.set("file", file);
  body.set("repo_name", repo);
  body.set("strategy", strategy);
  body.set("source_type", type);
  const resp = await fetch(apiUrl("/api/ingest/upload"), { method: "POST", body });
  if (!resp.ok) throw new Error(await parseErrorMessage(resp));
  return resp.json();
}
