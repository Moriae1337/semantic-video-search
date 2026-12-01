/**
 * The HTTP contract with the FastAPI backend (src/svs/schemas.py).
 *
 * Locally the API serves web/dist at "/", and `npm run dev` proxies to uvicorn: the base URL is
 * empty. On Cloudflare Pages the UI and the API are on different hosts: VITE_API_BASE_URL is set
 * at build time, the API allows that origin (SVS_CORS_ORIGINS), and the media links the API
 * returns ("/media/...", "/clip/...") are made absolute so they point at the API, not at Pages.
 */

export interface SearchResult {
  segment_id: string;
  video_id: string;
  video_title: string | null;
  start: number;
  end: number;
  /** Cosine similarity, higher is better. */
  score: number;
  thumbnail_url: string;
  /**
   * "/media/raw/....mp4#t=start,end" or "/clip/<video_id>#t=start,end" (redirects to a signed
   * link in R2) — the browser seeks to the moment. Empty when the server has no source video.
   */
  clip_url: string;
  matched_frame_time: number | null;
}

export interface SearchResponse {
  query: string;
  model: string;
  took_ms: number;
  results: SearchResult[];
}

export type JobStatus = "queued" | "processing" | "indexing" | "done" | "failed";

/** Only "done" means the video can be found by search. */
export interface VideoStatus {
  video_id: string;
  filename: string;
  title: string | null;
  status: JobStatus;
  message: string;
  segments: number;
  duration: number | null;
  error: string | null;
  elapsed_s: number;
}

export interface Health {
  status: string;
  model: string;
  collection: string;
  points: number;
  /** False on the small deployed server: it searches but cannot process uploads. */
  uploads?: boolean;
}

/** A request that reached the API and came back with an error status. */
export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

/** Could not reach the API at all (uvicorn down, wrong port, network gone). */
export class OfflineError extends Error {
  constructor(message = "The API did not answer.") {
    super(message);
    this.name = "OfflineError";
  }
}

const BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

/** A path the API returned, as a URL that works from wherever the UI is hosted. */
export function apiUrl(path: string): string {
  if (!path || /^https?:\/\//.test(path)) return path;
  return BASE + path;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(BASE + path, init);
  } catch {
    throw new OfflineError();
  }
  if (!response.ok) throw new ApiError(response.status, await detail(response));
  return (await response.json()) as T;
}

/** FastAPI puts the reason in `detail`, either a string or a list of validation errors. */
async function detail(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    const value = (body as { detail?: unknown }).detail;
    if (typeof value === "string") return value;
    if (Array.isArray(value)) {
      const first = value[0] as { msg?: string } | undefined;
      if (first?.msg) return first.msg;
    }
  } catch {
    /* not JSON — fall through to the status text */
  }
  return response.statusText || `HTTP ${response.status}`;
}

export function search(query: string, k: number, signal?: AbortSignal): Promise<SearchResponse> {
  return request<SearchResponse>("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, k }),
    ...(signal ? { signal } : {}),
  }).then((response) => ({
    ...response,
    results: response.results.map((r) => ({
      ...r,
      thumbnail_url: apiUrl(r.thumbnail_url),
      clip_url: apiUrl(r.clip_url),
    })),
  }));
}

export function health(): Promise<Health> {
  return request<Health>("/health");
}

export function videoStatus(videoId: string): Promise<VideoStatus> {
  return request<VideoStatus>(`/videos/${encodeURIComponent(videoId)}`);
}

export function listVideos(): Promise<VideoStatus[]> {
  return request<VideoStatus[]>("/videos");
}

/**
 * Upload one file. XMLHttpRequest, not fetch: it is the only way to follow the upload itself,
 * and a 300 MB video over a slow link needs a progress bar.
 */
export function uploadVideo(
  file: File,
  onProgress: (fraction: number) => void,
): Promise<VideoStatus> {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", file);

    const xhr = new XMLHttpRequest();
    xhr.open("POST", BASE + "/videos");
    xhr.responseType = "json";

    xhr.upload.addEventListener("progress", (event) => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    });
    xhr.addEventListener("load", () => {
      const body: unknown = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress(1);
        resolve(body as VideoStatus);
        return;
      }
      const value = (body as { detail?: unknown } | null)?.detail;
      reject(new ApiError(xhr.status, typeof value === "string" ? value : xhr.statusText));
    });
    xhr.addEventListener("error", () =>
      reject(new OfflineError("The upload did not reach the API.")),
    );
    xhr.addEventListener("abort", () => reject(new OfflineError("Upload cancelled.")));
    xhr.send(form);
  });
}

/** What the user can see about a failure, in one line. */
export function errorText(error: unknown): string {
  if (error instanceof ApiError) return error.message;
  if (error instanceof OfflineError) return error.message;
  if (error instanceof Error) return error.message;
  return String(error);
}
