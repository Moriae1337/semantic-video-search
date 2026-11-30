import type { SearchResponse } from "./api";

/** Everything the results area can be showing. One shape per state, so none can overlap. */
export type SearchState =
  | { kind: "idle" }
  | { kind: "loading"; query: string }
  | { kind: "ready"; response: SearchResponse }
  | { kind: "error"; query: string; message: string; offline: boolean };
