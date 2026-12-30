import { ErrorMessage } from "@/components/ErrorMessage";
import type { FramePlayer } from "@/lib/useFramePlayer";

export function PlayerControls({ player, position }: { player: FramePlayer; position: string }) {
  const { shown } = player;
  if (!shown) return null;
  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className="button" onClick={() => player.step(shown.index - 1)} disabled={shown.index === 0}>
          Previous
        </button>
        <button type="button" className="button button-primary min-w-20" onClick={player.toggle} disabled={player.last === 0}>
          {player.running ? "Pause" : "Play"}
        </button>
        <button type="button" className="button" onClick={() => player.step(shown.index + 1)} disabled={shown.index === player.last}>
          Next
        </button>
        <label className="flex items-center gap-2 text-sm">
          Speed
          <select
            className="rounded-md border border-axis bg-surface px-2 py-1.5"
            value={player.speed}
            onChange={(event) => player.setSpeed(Number(event.target.value))}
          >
            {[0.25, 0.5, 1, 2].map((value) => (
              <option key={value} value={value}>
                {value}×
              </option>
            ))}
          </select>
        </label>
        <p className="ml-auto text-sm tabular-nums" data-testid="position">
          {position} · frame {shown.index + 1} of {player.last + 1}
        </p>
      </div>
      <input
        type="range"
        aria-label="Position in the clip"
        aria-valuetext={position}
        min={0}
        max={player.last}
        value={shown.index}
        onChange={(event) => player.step(Number(event.target.value))}
        className="w-full accent-accent"
      />
      {player.error && <ErrorMessage message={player.error} />}
    </>
  );
}
