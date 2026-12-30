import { useCallback, useEffect, useRef, useState } from "react";
import { messageOf } from "@/lib/api";

const AHEAD = 5; // pictures loaded in advance, so playback does not stall

/**
 * Steps through analyzed frames. `shown` changes only once the picture has loaded, so boxes are never
 * drawn on another frame. `times` and `getImage` must keep their identity between renders.
 */
export function useFramePlayer(
  times: number[], // milliseconds
  getImage: (index: number) => Promise<Blob>,
  start = 0,
) {
  const [shown, setShown] = useState<{ index: number; url: string } | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const pictures = useRef(new Map<number, Promise<string>>());
  const wanted = useRef(0);
  const shownAt = useRef(0);
  const last = times.length - 1;

  const load = useCallback(
    (index: number) => {
      let picture = pictures.current.get(index);
      if (!picture) {
        picture = getImage(index).then((blob) => URL.createObjectURL(blob));
        picture.catch(() => pictures.current.delete(index)); // allow another attempt
        pictures.current.set(index, picture);
      }
      return picture;
    },
    [getImage],
  );

  const show = useCallback(
    async (index: number) => {
      wanted.current = index;
      try {
        const url = await load(index);
        if (wanted.current !== index) return; // the user has moved on
        shownAt.current = performance.now();
        setError(null);
        setShown({ index, url });
        for (let next = index + 1; next <= Math.min(index + AHEAD, last); next++) {
          load(next).catch(() => {}); // reported when that frame is needed
        }
      } catch (reason) {
        setPlaying(false);
        setError(messageOf(reason));
      }
    },
    [load, last],
  );

  useEffect(() => {
    const cache = pictures.current;
    void Promise.resolve(start).then(show);
    return () => {
      wanted.current = -1;
      for (const picture of cache.values()) picture.then(URL.revokeObjectURL, () => {});
      cache.clear();
    };
  }, [show, start]);

  useEffect(() => {
    if (!playing || !shown) return;
    const [now, next] = [times[shown.index], times[shown.index + 1]];
    if (now === undefined || next === undefined) return;
    const wait = (next - now) / speed - (performance.now() - shownAt.current);
    const timer = setTimeout(() => void show(shown.index + 1), Math.max(0, wait));
    return () => clearTimeout(timer);
  }, [playing, shown, speed, times, show]);

  const running = playing && shown !== null && shown.index < last;

  function step(to: number) {
    setPlaying(false);
    void show(Math.min(Math.max(to, 0), last));
  }

  function toggle() {
    if (running) return setPlaying(false);
    setPlaying(true);
    if (shown?.index === last) void show(0);
  }

  return { shown, last, running, speed, setSpeed, error, step, toggle, retry: () => void show(start) };
}

export type FramePlayer = ReturnType<typeof useFramePlayer>;
