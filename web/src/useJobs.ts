import { useCallback, useEffect, useRef, useState } from "react";

import { listVideos, type VideoStatus } from "./api";

const POLL_MS = 1500;

export function isActive(job: VideoStatus): boolean {
  return job.status !== "done" && job.status !== "failed";
}

/**
 * The uploads this process knows about.
 *
 * Lives above the tabs, not inside the upload panel, so the "Add video" tab can keep showing
 * that something is still being processed after the user has switched back to search.
 */
export function useJobs(onIndexed: () => void) {
  const [jobs, setJobs] = useState<VideoStatus[]>([]);
  const counted = useRef(new Set<string>());

  const refresh = useCallback(async () => {
    try {
      setJobs(await listVideos());
    } catch {
      /* the health badge already says the API is unreachable */
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Poll only while something is unfinished.
  const busy = jobs.some(isActive);
  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => void refresh(), POLL_MS);
    return () => clearInterval(timer);
  }, [busy, refresh]);

  // Report each video that became searchable, once.
  useEffect(() => {
    const fresh = jobs.filter((job) => job.status === "done" && !counted.current.has(job.video_id));
    if (fresh.length === 0) return;
    for (const job of fresh) counted.current.add(job.video_id);
    onIndexed();
  }, [jobs, onIndexed]);

  const add = useCallback((job: VideoStatus) => {
    setJobs((current) => [job, ...current.filter((item) => item.video_id !== job.video_id)]);
  }, []);

  return { jobs, busy, add, refresh };
}
