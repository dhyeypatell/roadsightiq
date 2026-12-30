import { percent } from "@/lib/detections";
import type { ResearchReport } from "@/types/api";

const share = (value: number | null | undefined) => (value == null ? "–" : percent(value));
const METHODS: [string, string][] = [
  ["reported", "Both methods agree (used here)"],
  ["flat_road", "Flat road alone"],
  ["combined", "Depth model scaled by the road"],
];

/** The saved one-time test. All numbers come from the report file. */
export function ResearchResults({ report }: { report: ResearchReport }) {
  const events = report.events.reported!;
  const distance = report.distance.reported!;
  const { precision, recall } = report.interval_95;
  const range = ([low, high]: [number, number]) => `95% interval ${percent(low)} to ${percent(high)}`;
  const ranges = Object.keys(distance).filter((name) => name.endsWith(" m"));
  return (
    <section className="panel space-y-4" aria-label="Test result">
      <div>
        <h2 className="font-semibold">How well did it work?</h2>
        <p className="max-w-3xl text-sm text-muted">
          One test on {report.drives} drives ({report.frames.toLocaleString("en-US")} frames) that were not
          used to choose any setting.
        </p>
      </div>
      <p className="max-w-3xl">
        The camera found <strong>{events.matched}</strong> of {events.reference} reference events and missed{" "}
        <strong>{events.missed}</strong>. Another <strong>{events.false}</strong> of its {events.candidates}{" "}
        candidates matched no reference event.
      </p>
      <ul className="list-disc space-y-1 pl-5 text-sm">
        <li>
          Found events (recall): {share(events.recall)}, {range(recall)}
        </li>
        <li>
          Correct candidates (precision): {share(events.precision)}, {range(precision)}
        </li>
        <li>
          Candidates appeared in {events.drives_without_reference_but_with_candidates} of the{" "}
          {events.drives_without_reference} drives without a reference event.
        </li>
        {Object.entries(report.missed_because).map(([reason, count]) => (
          <li key={reason}>
            Missed, {reason}: {count}
          </li>
        ))}
      </ul>
      <div className="grid gap-6 lg:grid-cols-2">
        <div className="overflow-x-auto">
          <table className="table">
            <caption className="pb-1 text-left text-sm font-medium">Distance errors by true distance</caption>
            <thead>
              <tr>
                <th scope="col">True distance</th>
                <th scope="col">Objects</th>
                <th scope="col">Got a distance</th>
                <th scope="col">Typical error</th>
              </tr>
            </thead>
            <tbody>
              {ranges.map((name) => (
                <tr key={name}>
                  <th scope="row">{name === "60-500 m" ? "over 60 m" : name.replace("-", "–")}</th>
                  <td>{distance[name]!.objects}</td>
                  <td>{share(distance[name]!.coverage)}</td>
                  <td>{share(distance[name]!.median_abs_rel)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="overflow-x-auto">
          <table className="table">
            <caption className="pb-1 text-left text-sm font-medium">Events by distance method</caption>
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col">Found</th>
                <th scope="col">Missed</th>
                <th scope="col">False</th>
              </tr>
            </thead>
            <tbody>
              {METHODS.map(([key, name]) => (
                <tr key={key}>
                  <th scope="row">{name}</th>
                  <td>{report.events[key]!.matched}</td>
                  <td>{report.events[key]!.missed}</td>
                  <td>{report.events[key]!.false}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <p className="text-sm text-muted">
        The depth model alone picked the nearer of two objects correctly in{" "}
        {share(report.order.relative?.accuracy)} of pairs, but it gives no meters. Processing took about{" "}
        {Math.round((report.median_ms.detection ?? 0) + (report.median_ms.depth ?? 0))} ms per frame on the
        test computer. The replay is recorded and does not show that speed.
      </p>
    </section>
  );
}
