"use client";

import { useEffect, useState, type ReactNode } from "react";
import { ErrorMessage } from "@/components/ErrorMessage";
import { EvaluationChart } from "@/components/EvaluationChart";
import { getEvaluation, messageOf } from "@/lib/api";
import { nameOf, percent } from "@/lib/detections";
import type { EvaluationResponse, GroupRecall, TrackingReport } from "@/types/api";

const CONDITIONS: Record<string, string> = {
  time_of_day: "Time of day",
  weather: "Weather",
  scene: "Scene",
};
const score = (value: number | null | undefined) => (value == null ? "–" : value.toFixed(3));
const share = (value: number | null | undefined) => (value == null ? "–" : percent(value));

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <section className="panel space-y-3">
      <div>
        <h2 className="font-semibold">{title}</h2>
        {note && <p className="max-w-3xl text-sm text-muted">{note}</p>}
      </div>
      {children}
    </section>
  );
}

function Tile({ label, before, after }: { label: string; before: string; after: string }) {
  return (
    <div className="panel">
      <p className="text-sm text-muted">{label}</p>
      <p className="mt-1 text-2xl font-semibold">{after}</p>
      <p className="text-sm text-muted">baseline {before}</p>
    </div>
  );
}

const GROUP_NAMES: Record<string, string> = {
  vehicle: "Vehicles",
  person: "People",
  two_wheeler: "Two-wheelers",
};

function Tracking({ report }: { report: TrackingReport | null }) {
  if (!report) return <p className="text-sm">Tracking has not been measured.</p>;
  const { chosen, defaults, interval_95: interval } = report;
  const rows = [
    { name: "All", now: chosen.all, before: defaults.all },
    ...Object.entries(chosen.groups).map(([group, now]) => ({
      name: GROUP_NAMES[group] ?? group,
      now,
      before: defaults.groups[group],
    })),
  ];
  return (
    <>
      <div className="overflow-x-auto">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Objects</th>
              <th scope="col">Labeled objects</th>
              <th scope="col">IDF1, default settings</th>
              <th scope="col">IDF1, chosen settings</th>
              <th scope="col">ID switches, default</th>
              <th scope="col">ID switches, chosen</th>
              <th scope="col">Labeled boxes found</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ name, now, before }) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{now.true_objects}</td>
                <td>{score(before?.idf1)}</td>
                <td>{score(now.idf1)}</td>
                <td>{before?.id_switches ?? "–"}</td>
                <td>{now.id_switches}</td>
                <td>{share(now.detection_recall)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="text-sm text-muted">
        {report.frames.toLocaleString("en")} frames from {report.drives} Argoverse 2 drives that were not used
        to choose the settings. 95% interval for the overall IDF1: {score(interval.idf1[0])} to{" "}
        {score(interval.idf1[1])}; for the gain over the default settings: {score(interval.idf1_gain[0])} to{" "}
        {score(interval.idf1_gain[1])}.
      </p>
    </>
  );
}

function RecallList({ title, groups }: { title: string; groups: Record<string, GroupRecall> }) {
  return (
    <div>
      <h3 className="mb-2 text-sm font-medium">{title}</h3>
      <ul className="space-y-2 text-sm">
        {Object.entries(groups).map(([name, { objects, recall }]) => (
          <li key={name}>
            <span className="flex justify-between">
              <span>
                {name} <span className="text-muted">({objects.toLocaleString("en")})</span>
              </span>
              <span className="tabular-nums">{percent(recall)}</span>
            </span>
            <span aria-hidden className="mt-0.5 block h-2 rounded bg-[#cce3fd]">
              <span className="block h-2 rounded bg-finetuned" style={{ width: `${recall * 100}%` }} />
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Report({ data }: { data: EvaluationResponse }) {
  const [metric, setMetric] = useState<"ap_50_95" | "ap_50">("ap_50_95");
  const { baseline, finetuned, difference, finetuned_errors: errors, speed } = data;
  const [before, after] = [baseline.average_precision, finetuned.average_precision];
  const [pointBefore, pointAfter] = [baseline.operating_point.all, finetuned.operating_point.all];
  const threshold = finetuned.settings.operating_confidence;
  const classes = Object.keys(after.per_class);
  const names: Record<string, string> = {
    [baseline.checkpoint_sha256]: "Baseline",
    [finetuned.checkpoint_sha256]: "Fine-tuned",
  };

  return (
    <>
      <p className="max-w-3xl text-sm">
        Both models were tested once on the same {after.images} held-out images, at{" "}
        {finetuned.settings.image_size}-pixel input.{" "}
        {difference && (
          <>
            Fine-tuning changed mAP@50:95 by{" "}
            <strong>
              {difference.difference > 0 ? "+" : ""}
              {score(difference.difference)}
            </strong>{" "}
            (95% interval {score(difference.interval_95[0])} to {score(difference.interval_95[1])}).
          </>
        )}
      </p>
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Tile label="mAP@50:95" before={score(before.map_50_95)} after={score(after.map_50_95)} />
        <Tile label="mAP@50" before={score(before.map_50)} after={score(after.map_50)} />
        <Tile label="Objects found (recall)" before={share(pointBefore?.recall)} after={share(pointAfter?.recall)} />
        <Tile label="Reports correct (precision)" before={share(pointBefore?.precision)} after={share(pointAfter?.precision)} />
      </div>

      <Section
        title="Accuracy by class"
        note="Average precision (AP) runs from 0 to 1 and rewards finding objects, placing boxes well and avoiding false alarms. Classes with few labeled objects are uncertain."
      >
        <div className="flex gap-2" role="group" aria-label="Accuracy measure">
          {(["ap_50_95", "ap_50"] as const).map((key) => (
            <button
              key={key}
              type="button"
              aria-pressed={metric === key}
              onClick={() => setMetric(key)}
              className="button aria-pressed:border-accent aria-pressed:text-accent"
            >
              {key === "ap_50" ? "AP@50 (looser)" : "AP@50:95 (strict)"}
            </button>
          ))}
        </div>
        <EvaluationChart
          title={`${metric === "ap_50" ? "AP@50" : "AP@50:95"} on held-out images`}
          rows={classes.map((label) => ({
            label,
            detail: `${(after.per_class[label]?.boxes ?? 0).toLocaleString("en")} objects`,
            baseline: before.per_class[label]?.[metric] ?? null,
            finetuned: after.per_class[label]?.[metric] ?? null,
          }))}
        />
        <details>
          <summary className="cursor-pointer text-sm font-medium">
            Precision and recall by class (confidence {threshold}, IoU {finetuned.settings.operating_iou})
          </summary>
          <div className="mt-2 overflow-x-auto">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Class</th>
                  <th scope="col">Recall, baseline</th>
                  <th scope="col">Recall, fine-tuned</th>
                  <th scope="col">Precision, baseline</th>
                  <th scope="col">Precision, fine-tuned</th>
                  <th scope="col">Missed</th>
                  <th scope="col">False positives</th>
                </tr>
              </thead>
              <tbody>
                {classes.map((label) => {
                  const [a, b] = [baseline.operating_point[label], finetuned.operating_point[label]];
                  return (
                    <tr key={label}>
                      <th scope="row">{nameOf(label)}</th>
                      <td>{share(a?.recall)}</td>
                      <td>{share(b?.recall)}</td>
                      <td>{share(a?.precision)}</td>
                      <td>{share(b?.precision)}</td>
                      <td>{b?.fn.toLocaleString("en")}</td>
                      <td>{b?.fp.toLocaleString("en")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="mt-1 text-xs text-muted">Missed and false positives are for the fine-tuned model.</p>
        </details>
      </Section>

      {errors && (
        <Section
          title="What the fine-tuned model misses"
          note={`Share of labeled objects found at confidence ${errors.confidence}. Size is the area in the picture, not the distance.`}
        >
          <div className="grid gap-6 md:grid-cols-3">
            <RecallList title="Size in the image" groups={errors.recall_by_size} />
            <RecallList title="Partly hidden or not" groups={errors.recall_by_occlusion} />
            <RecallList title="People" groups={errors.recall_by_person_source} />
          </div>
          <div className="grid gap-6 md:grid-cols-2">
            {(
              [
                ["Causes of false positives", errors.false_positive_causes],
                ["Most common class mix-ups", errors.class_confusions],
              ] as const
            ).map(([title, counts]) => (
              <table key={title} className="table self-start">
                <caption className="pb-1 text-left font-medium">{title}</caption>
                <tbody>
                  {Object.entries(counts).map(([cause, count]) => (
                    <tr key={cause}>
                      <th scope="row">{nameOf(cause)}</th>
                      <td className="text-right">{count.toLocaleString("en")}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}
          </div>
          <p className="text-sm text-muted">
            Example photos are not shown because the dataset&apos;s terms are unclear about republishing them.
          </p>
        </Section>
      )}

      <Section
        title="Accuracy by condition"
        note="mAP@50:95. Small groups can change a lot by chance, so read them with their image counts."
      >
        <div className="grid gap-6 lg:grid-cols-3">
          {Object.entries(finetuned.conditions).map(([group, values]) => (
            <table key={group} className="table self-start">
              <caption className="pb-1 text-left font-medium">{CONDITIONS[group] ?? nameOf(group)}</caption>
              <thead>
                <tr>
                  <th scope="col">Group</th>
                  <th scope="col">Images</th>
                  <th scope="col">Baseline</th>
                  <th scope="col">Fine-tuned</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(values).map(([value, result]) => (
                  <tr key={value}>
                    <th scope="row">{value === "None" ? "not labeled" : value}</th>
                    <td>{result.images}</td>
                    {result.map_50_95 === null ? (
                      <td colSpan={2} className="text-muted">
                        {result.note ?? "not measured"}
                      </td>
                    ) : (
                      <>
                        <td>{score(baseline.conditions[group]?.[value]?.map_50_95)}</td>
                        <td>{score(result.map_50_95)}</td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          ))}
        </div>
      </Section>

      <Section
        title="Speed"
        note="Milliseconds per image, one at a time. Half of the images were faster than the median, and 95% were faster than p95. Total adds reading and decoding the file."
      >
        {speed.length === 0 ? (
          <p className="text-sm">Speed has not been measured.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="table">
              <thead>
                <tr>
                  <th scope="col">Hardware</th>
                  <th scope="col">Model</th>
                  <th scope="col">Input</th>
                  <th scope="col">Model median</th>
                  <th scope="col">Model p95</th>
                  <th scope="col">Total median</th>
                  <th scope="col">Total p95</th>
                  <th scope="col">File size</th>
                </tr>
              </thead>
              <tbody>
                {speed.flatMap((run) =>
                  Object.entries(run.models).map(([version, m]) => (
                    <tr key={run.device + version}>
                      <th scope="row">{run.device === "cpu" ? "CPU" : "GPU"}: {run.hardware}</th>
                      <td>{names[m.checkpoint_sha256] ?? version}</td>
                      <td>{m.image_size} px</td>
                      <td>{m.model.p50_ms.toFixed(1)}</td>
                      <td>{m.model.p95_ms.toFixed(1)}</td>
                      <td>{m.total.p50_ms.toFixed(1)}</td>
                      <td>{m.total.p95_ms.toFixed(1)}</td>
                      <td>{m.checkpoint_mb} MB</td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        )}
      </Section>

      <Section
        title="Tracking"
        note="IDF1 measures how consistently each object keeps one ID, from 0 to 1. A switch means a tracked object got a different ID. Labeled boxes found is measured on tracked boxes only."
      >
        <Tracking report={data.tracking} />
      </Section>

      <Section title="Limitations and method">
        <ul className="list-disc space-y-1 pl-5 text-sm">
          {data.limitations.map((text) => (
            <li key={text}>{text}</li>
          ))}
        </ul>
        <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[max-content_1fr]">
          {[
            ["Evaluated", `${finetuned.date.slice(0, 10)} (UTC) on ${finetuned.hardware}`],
            ["Baseline", `${baseline.model_version}, SHA-256 ${baseline.checkpoint_sha256.slice(0, 12)}…`],
            ["Fine-tuned", `${finetuned.model_version}, SHA-256 ${finetuned.checkpoint_sha256.slice(0, 12)}…`],
            ["Data split", `${finetuned.split}, SHA-256 ${finetuned.split_sha256.slice(0, 12)}…`],
          ].map(([term, detail]) => (
            <div key={term} className="contents">
              <dt className="text-muted">{term}</dt>
              <dd className="break-words">{detail}</dd>
            </div>
          ))}
        </dl>
      </Section>
    </>
  );
}

export function EvaluationReport() {
  const [data, setData] = useState<EvaluationResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    getEvaluation(controller.signal).then(
      (report) => {
        setData(report);
        setError(null);
      },
      (reason: unknown) => {
        if (!controller.signal.aborted) setError(messageOf(reason));
      },
    );
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="space-y-6">
      <h1 className="text-xl font-semibold">Evaluation</h1>
      {error && <ErrorMessage message={error} onRetry={() => setAttempt(attempt + 1)} />}
      {!data && !error && <p role="status">Loading the report…</p>}
      {data && <Report data={data} />}
    </div>
  );
}
