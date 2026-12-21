"use client";

import { useEffect, useState } from "react";
import { evalsSummary } from "./api";
import type { EvalsSummary } from "./types";

// One request per page load, shared by every screen that shows measured numbers.
let cached: Promise<EvalsSummary> | null = null;

export function loadEvals(): Promise<EvalsSummary> {
  if (!cached) {
    cached = evalsSummary().catch((e) => {
      cached = null; // let the next caller try again
      throw e;
    });
  }
  return cached;
}

export function useEvals(): { data: EvalsSummary | null; failed: boolean; loading: boolean } {
  const [state, setState] = useState<{ data: EvalsSummary | null; failed: boolean; loading: boolean }>({ data: null, failed: false, loading: true });
  useEffect(() => {
    let live = true;
    loadEvals()
      .then((data) => live && setState({ data, failed: false, loading: false }))
      .catch(() => live && setState({ data: null, failed: true, loading: false }));
    return () => {
      live = false;
    };
  }, []);
  return state;
}
