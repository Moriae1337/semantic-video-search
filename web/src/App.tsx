import { useCallback, useRef, useState } from "react";

import { errorText, OfflineError, search } from "./api";
import { Results } from "./components/Results";
import { SearchBar } from "./components/SearchBar";
import { UploadPanel } from "./components/UploadPanel";
import type { SearchState } from "./state";
import { useHealth } from "./useHealth";
import { useJobs } from "./useJobs";

type Mode = "search" | "upload";

export function App() {
  const [mode, setMode] = useState<Mode>("search");
  const [query, setQuery] = useState("");
  const [k, setK] = useState(12);
  const [state, setState] = useState<SearchState>({ kind: "idle" });

  const { health, offline, problem, checked, check } = useHealth();
  const onIndexed = useCallback(() => void check(), [check]); // a new video changes the count
  const { jobs, busy: processing, add, refresh: refreshJobs } = useJobs(onIndexed);
  // The deployed server only searches; locally (or when unknown yet) uploads are offered.
  const canUpload = health?.uploads !== false;
  const view: Mode = canUpload ? mode : "search";

  function show(next: Mode) {
    setMode(next);
    if (next === "upload") void refreshJobs(); // the list may be stale: nothing polls when idle
  }

  const pending = useRef<AbortController | null>(null);
  const lastQuery = useRef("");

  const runSearch = useCallback(
    async (text: string, count: number) => {
      const trimmed = text.trim();
      if (!trimmed) {
        setState({ kind: "idle" });
        return;
      }
      lastQuery.current = trimmed;
      pending.current?.abort(); // a new query wins over the one still in flight
      const controller = new AbortController();
      pending.current = controller;
      setState({ kind: "loading", query: trimmed });

      try {
        const response = await search(trimmed, count, controller.signal);
        setState({ kind: "ready", response });
      } catch (failure) {
        if (controller.signal.aborted) return;
        setState({
          kind: "error",
          query: trimmed,
          message: errorText(failure),
          offline: failure instanceof OfflineError,
        });
        void check(); // refresh the badge: the backend may have gone away
      }
    },
    [check],
  );

  const submit = useCallback(
    (override?: string) => {
      if (override !== undefined) setQuery(override);
      void runSearch(override ?? query, k);
    },
    [query, k, runSearch],
  );

  const clear = useCallback(() => {
    pending.current?.abort(); // a search still in flight must not land after the reset
    lastQuery.current = "";
    setQuery("");
    setState({ kind: "idle" });
  }, []);

  const changeK = useCallback(
    (value: number) => {
      setK(value);
      if (lastQuery.current) void runSearch(lastQuery.current, value);
    },
    [runSearch],
  );

  return (
    <div className="page">
      <header className="header">
        <a className="wordmark" href="/">
          <span className="wordmark__dot" aria-hidden="true" />
          Semantic<span className="wordmark__thin">VideoSearch</span>
        </a>
      </header>

      {/* Nothing is said while the backend is fine; this is the only place that reports trouble. */}
      {checked && health === null ? (
        <div className="banner" role="status">
          <span>
            {offline
              ? "The API is unavailable. Search and uploads will not work until it is back."
              : `The index is unavailable. ${problem ?? ""}`}
          </span>
          <button type="button" className="banner__retry" onClick={() => void check()}>
            Try again
          </button>
        </div>
      ) : null}

      <main>
        <h1 className="lede">Find the moment, not the file</h1>
        <p className="sub">
          Videos are cut into five-second segments and embedded with CLIP. Describe what should be
          on screen and get the segments that match, with timestamps.
        </p>

        {canUpload ? (
          <nav className="tabs" aria-label="What to do">
            <button
              type="button"
              className="tab"
              aria-current={mode === "search"}
              onClick={() => show("search")}
            >
              Search
            </button>
            <button
              type="button"
              className="tab"
              aria-current={mode === "upload"}
              onClick={() => show("upload")}
            >
              Add a video
              {processing ? <span className="tab__dot" title="A video is being processed" /> : null}
            </button>
          </nav>
        ) : null}

        {view === "search" ? (
          <>
            <SearchBar
              query={query}
              onQueryChange={setQuery}
              k={k}
              onKChange={changeK}
              onSubmit={submit}
              onClear={clear}
              busy={state.kind === "loading"}
            />
            <Results
              state={state}
              points={health?.points ?? null}
              onRetry={() => void runSearch(lastQuery.current, k)}
            />
          </>
        ) : (
          <UploadPanel jobs={jobs} onUploaded={add} />
        )}
      </main>
    </div>
  );
}
