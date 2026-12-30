"use client";

import { useEffect, useRef, useState } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { FilterControls } from "@/components/FilterControls";
import { ImageOverlay } from "@/components/ImageOverlay";
import { ModelSelector } from "@/components/ModelSelector";
import { ResultPanel } from "@/components/ResultPanel";
import { UploadPanel } from "@/components/UploadPanel";
import { detect, messageOf } from "@/lib/api";
import { buildExport, DEFAULT_CONFIDENCE, downloadJson, type Filters } from "@/lib/detections";
import { useModels } from "@/lib/useModels";
import type { DetectionResponse } from "@/types/api";

interface Chosen {
  file: File;
  url: string;
}

export function ImageAnalysis() {
  const { catalog, error: catalogError, model, setModel, retry } = useModels();
  const [image, setImage] = useState<Chosen | null>(null);
  const [results, setResults] = useState<DetectionResponse[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [filters, setFilters] = useState<Filters>({
    confidence: DEFAULT_CONFIDENCE,
    hidden: new Set(),
  });
  const running = useRef<AbortController | null>(null);

  useEffect(() => () => running.current?.abort(), []);
  useEffect(() => {
    if (image) return () => URL.revokeObjectURL(image.url);
  }, [image]);

  function reset() {
    running.current?.abort(); // an answer for the previous photo must never appear
    setBusy(false);
    setError(null);
    setResults([]);
  }

  function select(file: File) {
    reset();
    setImage({ file, url: URL.createObjectURL(file) });
  }

  async function analyze(ids: string[]) {
    if (!image) return;
    reset();
    const controller = new AbortController();
    running.current = controller;
    setBusy(true);
    try {
      const found: DetectionResponse[] = [];
      for (const id of ids) found.push(await detect(image.file, id, controller.signal));
      if (!controller.signal.aborted) setResults(found);
    } catch (reason) {
      if (!controller.signal.aborted) setError(messageOf(reason));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  const ready = catalog?.models.filter((m) => m.ready).map((m) => m.model_id) ?? [];
  const blocked = !image || busy;

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[18rem_minmax(0,1fr)]">
      <div className="panel space-y-5">
        <UploadPanel name={image?.file.name ?? null} onSelect={select} onError={setError} />
        {catalogError && (
          <ErrorMessage message={catalogError} onRetry={retry} />
        )}
        {!catalog && !catalogError && <p className="text-sm text-muted">Loading models…</p>}
        {catalog && (
          <>
            <ModelSelector
              models={catalog.models}
              selected={model}
              onSelect={setModel}
            />
            <div className="grid gap-2">
              <button
                type="button"
                className="button button-primary"
                disabled={blocked || !model}
                onClick={() => model && analyze([model])}
              >
                Analyze
              </button>
              <button
                type="button"
                className="button"
                disabled={blocked || ready.length < 2}
                onClick={() => analyze(ready)}
              >
                Compare both models
              </button>
            </div>
            <FilterControls classes={catalog.classes} filters={filters} onChange={setFilters} />
          </>
        )}
        {results.length > 0 && (
          <div className="grid gap-2">
            <span className="text-sm font-medium">Export JSON</span>
            <button
              type="button"
              className="button"
              onClick={() => downloadJson(buildExport(results, filters), "detections-filtered.json")}
            >
              Shown detections
            </button>
            <button
              type="button"
              className="button"
              onClick={() => downloadJson(buildExport(results, null), "detections-all.json")}
            >
              All candidates
            </button>
          </div>
        )}
      </div>

      <div className="min-w-0 space-y-4">
        <h1 className="text-xl font-semibold">Image analysis</h1>
        {error && <ErrorMessage message={error} />}
        <p role="status" className={busy ? "text-sm" : "sr-only"}>
          {busy ? "Analyzing the image…" : ""}
        </p>
        {!image && (
          <div className="panel py-16 text-center text-muted">
            Choose a road photo to detect cars, trucks, buses, people, bicycles, motorcycles and traffic
            lights.
          </div>
        )}
        {image && results.length === 0 && (
          <div className="panel">
            <ImageOverlay key={image.url} src={image.url} size={null} predictions={[]} active={null} />
          </div>
        )}
        {image && results.length > 0 && (
          <div className={results.length > 1 ? "grid gap-4 xl:grid-cols-2" : ""}>
            {results.map((result) => (
              <ResultPanel key={result.request_id} src={image.url} result={result} filters={filters} />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
