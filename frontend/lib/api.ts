import type {
  DetectionResponse,
  ErrorResponse,
  EvaluationResponse,
  FramePage,
  FrameResult,
  ModelList,
  ResearchCatalog,
  ResearchScenario,
  ReviewExport,
  ReviewRecord,
  ReviewUpdate,
  SceneReport,
  VideoExport,
  VideoJob,
} from "@/types/api";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(
    readonly code: string,
    message: string,
  ) {
    super(message);
  }
}

async function send(path: string, init: RequestInit): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, init);
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError("offline", `Cannot reach the RoadSightIQ API at ${API_URL}. Is it running?`);
  }
  if (response.ok) return response;
  const body = (await response.json().catch(() => null)) as ErrorResponse | null;
  throw new ApiError(
    body?.error?.code ?? "http_error",
    body?.error?.message ?? `The API answered with status ${response.status}.`,
  );
}

async function request<T>(path: string, init: RequestInit): Promise<T> {
  return (await (await send(path, init)).json()) as T;
}

export const getModels = (signal?: AbortSignal) => request<ModelList>("/api/v1/models", { signal });

export const getEvaluation = (signal?: AbortSignal) =>
  request<EvaluationResponse>("/api/v1/evaluation", { signal });

export function detect(image: File, modelId: string, signal?: AbortSignal) {
  const body = new FormData();
  body.append("image", image);
  body.append("model_id", modelId);
  return request<DetectionResponse>("/api/v1/detections", { method: "POST", body, signal });
}

const VIDEOS = "/api/v1/videos";
const PAGE = 50; // the API's largest page

export function createVideo(video: File, modelId: string, sampleFps: number, compare: boolean) {
  const body = new FormData();
  body.append("video", video);
  body.append("model_id", modelId);
  body.append("sample_fps", String(sampleFps));
  body.append("compare", String(compare));
  return request<VideoJob>(VIDEOS, { method: "POST", body });
}

export const getVideo = (id: string, signal?: AbortSignal) =>
  request<VideoJob>(`${VIDEOS}/${id}`, { signal });

export const cancelVideo = (id: string) =>
  request<VideoJob>(`${VIDEOS}/${id}/cancel`, { method: "POST" });

export const getVideoExport = (id: string) => request<VideoExport>(`${VIDEOS}/${id}/export`, {});

export const getReport = (id: string, signal?: AbortSignal) =>
  request<SceneReport>(`${VIDEOS}/${id}/analysis`, { signal });

export const getReviewExport = (id: string) =>
  request<ReviewExport>(`${VIDEOS}/${id}/review/export`, {});

export const saveReview = (id: string, candidateId: string, update: ReviewUpdate) =>
  request<ReviewRecord>(`${VIDEOS}/${id}/review/${encodeURIComponent(candidateId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(update),
  });

export const deleteVideo = (id: string) => send(`${VIDEOS}/${id}`, { method: "DELETE" });

export const getFrameImage = async (id: string, index: number) =>
  (await send(`${VIDEOS}/${id}/frames/${index}/image`, {})).blob();

export async function getAllFrames(id: string, signal?: AbortSignal): Promise<FrameResult[]> {
  const frames: FrameResult[] = [];
  for (;;) {
    const path = `${VIDEOS}/${id}/frames?offset=${frames.length}&limit=${PAGE}`;
    const page = await request<FramePage>(path, { signal });
    frames.push(...page.frames);
    if (frames.length >= page.total || page.frames.length === 0) return frames;
  }
}

const RESEARCH = "/api/v1/research/scenarios";

export const getResearchCatalog = (signal?: AbortSignal) => request<ResearchCatalog>(RESEARCH, { signal });

export const getScenario = (id: string, signal?: AbortSignal) =>
  request<ResearchScenario>(`${RESEARCH}/${id}`, { signal });

export const getScenarioImage = async (id: string, index: number) =>
  (await send(`${RESEARCH}/${id}/frames/${index}/image`, {})).blob();

/** Free the server's storage. Failure is harmless, because results expire by themselves. */
export function discardVideo(job: VideoJob) {
  const active = ["queued", "running", "canceling"].includes(job.state);
  const path = `${VIDEOS}/${job.job_id}${active ? "/cancel" : ""}`;
  send(path, { method: active ? "POST" : "DELETE", keepalive: true }).catch(() => {});
}

export const messageOf = (error: unknown) =>
  error instanceof ApiError ? error.message : "Something unexpected went wrong.";
