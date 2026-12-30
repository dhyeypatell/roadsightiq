import type { ModelInfo } from "@/types/api";

export const MODEL_NAMES: Record<string, string> = {
  baseline: "Baseline (pretrained)",
  finetuned: "Fine-tuned on road scenes",
};

export function ModelSelector({
  models,
  selected,
  onSelect,
}: {
  models: ModelInfo[];
  selected: string | null;
  onSelect: (id: string) => void;
}) {
  return (
    <fieldset>
      <legend className="mb-1 text-sm font-medium">Model</legend>
      {models.map((model) => (
        <label key={model.model_id} className="flex items-start gap-2 py-1 text-sm">
          <input
            type="radio"
            name="model"
            className="mt-1 accent-accent"
            checked={selected === model.model_id}
            disabled={!model.ready}
            onChange={() => onSelect(model.model_id)}
          />
          <span>
            {MODEL_NAMES[model.model_id] ?? model.model_id}
            <span className="block text-muted">
              {model.ready ? model.model_version : `Unavailable: ${model.unavailable_reason}`}
            </span>
          </span>
        </label>
      ))}
    </fieldset>
  );
}
