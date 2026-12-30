/**
 * Remembers which clips have saved reviews, so that they can be reopened after leaving the page.
 * Only the job ID is stored. The clip and its reviews stay on the server until they expire.
 */
const KEY = "roadsightiq-reviewed-jobs";

export function reviewedJobs(): string[] {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "[]");
    return Array.isArray(saved) ? saved.filter((id) => typeof id === "string") : [];
  } catch {
    return []; // storage can be blocked or damaged
  }
}

function save(ids: string[]) {
  try {
    localStorage.setItem(KEY, JSON.stringify(ids));
  } catch {
    // The clip then stays on the server, but cannot be reopened from this page.
  }
}

export const isReviewed = (id: string) => reviewedJobs().includes(id);
export const rememberJob = (id: string) => save([...new Set([...reviewedJobs(), id])]);
export const forgetJob = (id: string) => save(reviewedJobs().filter((other) => other !== id));
