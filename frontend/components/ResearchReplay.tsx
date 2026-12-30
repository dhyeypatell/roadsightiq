"use client";

import { useEffect, useState } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { ResearchResults } from "@/components/ResearchResults";
import { ScenarioPlayer } from "@/components/ScenarioPlayer";
import { getResearchCatalog, getScenario, messageOf } from "@/lib/api";
import type { ResearchCatalog, ResearchScenario, ScenarioSummary } from "@/types/api";

const events = (count: number, what: string) => `${count} ${what}${count === 1 ? "" : "s"}`;
const describe = (s: ScenarioSummary) =>
  `${s.name}: ${events(s.references, "reference event")}, ${events(s.candidates, "candidate")}, ${s.matched} matched`;

/** Replays approved recordings only. There is no upload, camera, sound or notification here. */
export function ResearchReplay() {
  const [catalog, setCatalog] = useState<ResearchCatalog | null>(null);
  const [chosen, setChosen] = useState<string | null>(null);
  const [scenario, setScenario] = useState<ResearchScenario | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const abort = new AbortController();
    getResearchCatalog(abort.signal)
      .then((found) => {
        setCatalog(found);
        setChosen((now) => now ?? found.scenarios[0]?.scenario_id ?? null);
      })
      .catch((reason) => !abort.signal.aborted && setError(messageOf(reason)));
    return () => abort.abort();
  }, [attempt]);

  useEffect(() => {
    if (!chosen) return;
    const abort = new AbortController();
    getScenario(chosen, abort.signal)
      .then(setScenario)
      .catch((reason) => !abort.signal.aborted && setError(messageOf(reason)));
    return () => abort.abort();
  }, [chosen, attempt]);

  function retry() {
    setError(null);
    setAttempt((n) => n + 1);
  }

  return (
    <div className="space-y-4">
      <p
        role="note"
        className="sticky top-0 z-30 rounded-md border-2 border-ink bg-ink px-4 py-2 text-center font-semibold tracking-wide text-white"
      >
        {catalog?.banner ?? "OFFLINE SIMULATION / NOT FOR DRIVING"}
      </p>
      <div>
        <h1 className="text-xl font-semibold">Research replay</h1>
        <p className="max-w-3xl text-sm text-muted">
          Recorded drives show how well one camera can estimate distances and notice objects that the car is
          closing in on. Labels made with laser measurements show where it was right or wrong.
        </p>
      </div>
      {error && <ErrorMessage message={error} onRetry={retry} />}
      {!catalog && !error && <p role="status">Loading the recordings…</p>}
      {catalog && (
        <>
          <p className="max-w-3xl text-sm">
            <strong>What counts as an event:</strong> {catalog.event_definition}
          </p>
          {catalog.scenarios.length === 0 ? (
            <p className="panel">No recording has been prepared on this computer.</p>
          ) : (
            <label className="flex flex-wrap items-center gap-2 text-sm">
              Recording
              <select
                className="max-w-full rounded-md border border-axis bg-surface px-2 py-1.5"
                value={chosen ?? ""}
                onChange={(event) => {
                  setError(null);
                  setChosen(event.target.value);
                }}
              >
                {catalog.scenarios.map((s) => (
                  <option key={s.scenario_id} value={s.scenario_id}>
                    {describe(s)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {scenario && scenario.scenario_id === chosen ? (
            <ScenarioPlayer key={scenario.scenario_id} scenario={scenario} />
          ) : (
            chosen && !error && <p role="status">Loading the recording…</p>
          )}
          {catalog.evaluation ? (
            <ResearchResults report={catalog.evaluation} />
          ) : (
            <p className="panel">The method has not been tested yet.</p>
          )}
          <section className="panel space-y-2 text-sm" aria-label="Limits">
            <h2 className="text-base font-semibold">Limits</h2>
            <ul className="list-disc space-y-1 pl-5">
              {catalog.limitations.map((text) => (
                <li key={text}>{text}</li>
              ))}
            </ul>
            <p className="text-muted">{catalog.attribution}</p>
          </section>
        </>
      )}
    </div>
  );
}
