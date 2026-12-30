import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ImageAnalysis } from "@/components/ImageAnalysis";
import { catalog, result } from "./fixtures";

type Handler = (path: string, init: RequestInit) => Promise<Response>;

function serve(detect: Handler, models: () => Response = () => Response.json(catalog())) {
  const mock = vi.fn((url: string, init: RequestInit) =>
    url.endsWith("/models") ? Promise.resolve(models()) : detect(url, init),
  );
  vi.stubGlobal("fetch", mock);
  return mock;
}

const modelOf = (init: RequestInit) => String((init.body as FormData).get("model_id"));
const answer: Handler = (_, init) => Promise.resolve(Response.json(result(modelOf(init))));
const photo = (name = "road.jpg", type = "image/jpeg") => new File(["x"], name, { type });

async function choose(file = photo()) {
  await screen.findByText("Fine-tuned on road scenes");
  await userEvent.upload(screen.getByLabelText(/Choose a road photo/), file, { applyAccept: false });
}
const click = (name: string) => userEvent.click(screen.getByRole("button", { name }));

beforeEach(() => {
  URL.createObjectURL = vi.fn(() => "blob:test");
  URL.revokeObjectURL = vi.fn();
});
afterEach(cleanup);

it("keeps boxes, counts and table in step with the filters", async () => {
  serve(answer);
  render(<ImageAnalysis />);
  expect(await screen.findByRole("button", { name: "Analyze" })).toHaveProperty("disabled", true);
  await choose();
  await click("Analyze");
  await screen.findByText("3 predicted objects shown");
  expect(screen.getAllByTestId("box")).toHaveLength(3);
  expect(screen.getAllByRole("row")).toHaveLength(4); // with the header

  fireEvent.change(screen.getByRole("slider"), { target: { value: "0.05" } });
  screen.getByText("4 predicted objects shown");
  expect(screen.getAllByTestId("box")).toHaveLength(4);

  await userEvent.click(screen.getByRole("checkbox", { name: "car" }));
  screen.getByText("2 predicted objects shown");
  expect(screen.getAllByTestId("box")).toHaveLength(2);
  expect(screen.getAllByRole("row")).toHaveLength(3);

  fireEvent.change(screen.getByRole("slider"), { target: { value: "0.95" } });
  screen.getByText(/All 4 candidates are hidden/);
});

it("places boxes by their fractions of the picture", async () => {
  serve(answer);
  render(<ImageAnalysis />);
  await choose();
  await click("Analyze");
  const [box] = await screen.findAllByTestId("box");
  expect(box?.style.left).toBe("10%");
  expect(box?.style.top).toBe("20%");
  expect(parseFloat(box?.style.width ?? "")).toBeCloseTo(40);
  expect(parseFloat(box?.style.height ?? "")).toBeCloseTo(60);
});

it("hides boxes when the browser shows a different orientation", async () => {
  serve(answer);
  render(<ImageAnalysis />);
  await choose();
  await click("Analyze");
  await screen.findAllByTestId("box");
  const image = screen.getByRole("img");
  Object.defineProperties(image, { naturalWidth: { value: 500 }, naturalHeight: { value: 1000 } });
  fireEvent.load(image);
  expect(screen.queryAllByTestId("box")).toHaveLength(0);
  screen.getByText(/different orientation/);
});

it("compares both models on the same photo", async () => {
  const mock = serve(answer);
  render(<ImageAnalysis />);
  await choose();
  await click("Compare both models");
  await screen.findByRole("region", { name: "Baseline (pretrained)" });
  screen.getByRole("region", { name: "Fine-tuned on road scenes" });
  const sent = mock.mock.calls.filter(([url]) => url.endsWith("/detections"));
  expect(sent.map(([, init]) => modelOf(init))).toEqual(["baseline", "finetuned"]);
});

it("does not call an empty result a clear road", async () => {
  serve(() => Promise.resolve(Response.json(result("finetuned", []))));
  render(<ImageAnalysis />);
  await choose();
  await click("Analyze");
  await screen.findByText(/does not mean the road is clear/);
});

it("shows the API's own error message", async () => {
  const body = { request_id: "1", error: { code: "busy", message: "The server is busy." } };
  serve(() => Promise.resolve(Response.json(body, { status: 503 })));
  render(<ImageAnalysis />);
  await choose();
  await click("Analyze");
  expect((await screen.findByRole("alert")).textContent).toContain("The server is busy.");
});

it("refuses other file types without asking the API", async () => {
  const mock = serve(answer);
  render(<ImageAnalysis />);
  await choose(photo("clip.gif", "image/gif"));
  screen.getByText(/Choose a JPEG or PNG image/);
  expect(mock).toHaveBeenCalledTimes(1); // only the list of models
});

it("never shows an old answer on a new photo", async () => {
  let finish: (response: Response) => void = () => {};
  serve(() => new Promise((resolve) => (finish = resolve)));
  render(<ImageAnalysis />);
  await choose();
  await click("Analyze");
  await screen.findByText("Analyzing the image…");
  await choose(photo("second.jpg"));
  finish(Response.json(result()));
  await waitFor(() => screen.getByText("second.jpg"));
  await new Promise((resolve) => setTimeout(resolve, 20));
  expect(screen.queryAllByTestId("box")).toHaveLength(0);
});

it("explains an unavailable model and falls back to the baseline", async () => {
  serve(answer, () => Response.json(catalog(false)));
  render(<ImageAnalysis />);
  await screen.findByText("Unavailable: Not installed.");
  const [baseline, finetuned] = within(screen.getByRole("group", { name: "Model" })).getAllByRole("radio");
  expect(baseline).toHaveProperty("checked", true);
  expect(finetuned).toHaveProperty("disabled", true);
  await choose();
  expect(screen.getByRole("button", { name: "Compare both models" })).toHaveProperty("disabled", true);
});

it("can retry when the API was not running", async () => {
  let running = false;
  serve(answer, () => {
    if (!running) throw new TypeError("failed to fetch");
    return Response.json(catalog());
  });
  vi.stubGlobal("fetch", vi.fn(async () => {
    if (!running) throw new TypeError("failed to fetch");
    return Response.json(catalog());
  }));
  render(<ImageAnalysis />);
  await screen.findByText(/Cannot reach the RoadSightIQ API/);
  running = true;
  await click("Try again");
  await screen.findByText("Fine-tuned on road scenes");
  expect(screen.queryByRole("alert")).toBeNull();
});
