"use client";

import { useState, type DragEvent } from "react";
import { messageOf } from "@/lib/api";

// The API's default limits. The API makes the final decision.
const KINDS = {
  image: {
    title: "Choose a road photo",
    types: ["image/jpeg", "image/png"],
    hint: "JPEG or PNG, up to 10 MB",
    wrongType: "Choose a JPEG or PNG image.",
    maxBytes: 10_000_000,
    tooLarge: "The image must be at most 10 MB.",
    none: "No image chosen",
  },
  video: {
    title: "Choose a driving clip",
    types: ["video/mp4"],
    hint: "MP4, up to 30 seconds and 50 MB",
    wrongType: "Choose an MP4 video.",
    maxBytes: 50_000_000,
    tooLarge: "The video must be at most 50 MB.",
    none: "No video chosen",
  },
};

export function UploadPanel({
  kind = "image",
  name,
  onSelect,
  onError,
}: {
  kind?: keyof typeof KINDS;
  name: string | null;
  onSelect: (file: File) => void;
  onError: (message: string) => void;
}) {
  const limits = KINDS[kind];
  const [dragging, setDragging] = useState(false);

  function choose(file: File | undefined) {
    if (!file) return;
    if (!limits.types.includes(file.type)) onError(limits.wrongType);
    else if (file.size > limits.maxBytes) onError(limits.tooLarge);
    else onSelect(file);
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    choose(event.dataTransfer.files[0]);
  }

  async function loadDemo() {
    try {
      const response = await fetch("/synthetic_scene.png");
      if (!response.ok) throw new Error("missing demo image");
      choose(new File([await response.blob()], "synthetic_scene.png", { type: "image/png" }));
    } catch (error) {
      onError(messageOf(error));
    }
  }

  return (
    <div>
      <label
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={drop}
        className={`block cursor-pointer rounded-md border-2 border-dashed p-4 text-center text-sm focus-within:border-accent ${dragging ? "border-accent bg-page" : "border-axis"}`}
      >
        <span className="font-medium">{limits.title}</span>
        <span className="block text-muted">or drop it here. {limits.hint}</span>
        <input
          type="file"
          accept={limits.types.join(",")}
          className="sr-only"
          onChange={(event) => {
            choose(event.target.files?.[0]);
            event.target.value = ""; // so that choosing the same file again still counts
          }}
        />
      </label>
      <p className="mt-2 text-sm break-all text-muted">{name ?? limits.none}</p>
      {kind === "image" && (
        <button type="button" className="mt-1 cursor-pointer text-sm text-accent underline" onClick={loadDemo}>
          Use the synthetic test drawing
        </button>
      )}
    </div>
  );
}
