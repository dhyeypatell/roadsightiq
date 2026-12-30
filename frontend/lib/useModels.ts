"use client";

import { useEffect, useState } from "react";
import { getModels, messageOf } from "@/lib/api";
import type { ModelList } from "@/types/api";

/** Loads the model list and selects the fine-tuned model if this machine has it. */
export function useModels() {
  const [catalog, setCatalog] = useState<ModelList | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [model, setModel] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getModels(controller.signal).then(
      (list) => {
        const ready = list.models.filter((m) => m.ready).map((m) => m.model_id);
        setCatalog(list);
        setError(null);
        setModel(ready.includes("finetuned") ? "finetuned" : (ready[0] ?? null));
      },
      (reason: unknown) => {
        if (!controller.signal.aborted) setError(messageOf(reason));
      },
    );
    return () => controller.abort();
  }, [attempt]);

  return { catalog, error, model, setModel, retry: () => setAttempt((n) => n + 1) };
}
