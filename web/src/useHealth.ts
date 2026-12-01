import { useCallback, useEffect, useState } from "react";

import { errorText, health as fetchHealth, type Health, OfflineError } from "./api";

export interface HealthState {
  /** Null until the first answer, and whenever the last check failed. */
  health: Health | null;
  /** The API could not be reached at all — not the same as an index that is down. */
  offline: boolean;
  /** Why the last check failed, if it did. */
  problem: string | null;
  checked: boolean;
}

/** Polls GET /health so the page can say "API unavailable" before the user searches. */
export function useHealth(intervalMs = 15_000) {
  const [state, setState] = useState<HealthState>({
    health: null,
    offline: false,
    problem: null,
    checked: false,
  });

  const check = useCallback(async () => {
    try {
      setState({ health: await fetchHealth(), offline: false, problem: null, checked: true });
    } catch (problem) {
      setState({
        health: null,
        offline: problem instanceof OfflineError,
        problem: errorText(problem),
        checked: true,
      });
    }
  }, []);

  useEffect(() => {
    void check();
    const timer = setInterval(() => void check(), intervalMs);
    return () => clearInterval(timer);
  }, [check, intervalMs]);

  return { ...state, check };
}
