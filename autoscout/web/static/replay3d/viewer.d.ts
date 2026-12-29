// Types of viewer.js for apps in TypeScript. The whole format: docs/REPLAY_FORMAT.md in frc-auto-scout.
export type Slot = "R1" | "R2" | "R3" | "B1" | "B2" | "B3";
export type ReplayCamera = "overview" | "broadcast" | "top" | "red" | "blue" | "follow" | `ds_${Slot}`;

export interface Replay {
  v: 1;
  game: 2025 | 2026;
  match_key: string;
  label: string;
  clock: { auto_s: number; teleop_s: number; end_s: number };
  /** Where AUTO starts in the video with this id; null when it was not a TBA video. */
  video: { id: string | null; start_s: number };
  /** The broadcast clock's ticks: [match seconds, seconds shown]. */
  ticks?: [number, number][];
  /** The event's real wide camera, for the "broadcast" view. */
  camera?: { at: number[]; right: number[]; down: number[]; forward: number[]; tan: number[] } | null;
  robots: { slot: Slot; team: string; alliance: "red" | "blue"; sure: boolean }[];
}

export interface ReplayOptions {
  replay: Replay;
  /** Match seconds to open at (0 = AUTO starts). */
  time?: number;
  autoplay?: boolean;
  camera?: ReplayCamera;
  /** "host": the page is the clock. Call seek() often; the replay's controls only call onRequest...(). */
  clock?: "own" | "host";
  /** false: give null without WebGL, instead of the flat map. */
  fallback?: boolean;
  flat?: boolean;
  /** false: the built shapes only, no CAD models are fetched. */
  models?: boolean;
  onRequestPlay?: () => void;
  onRequestPause?: () => void;
  onRequestSeek?: (matchSeconds: number) => void;
  onRequestRate?: (rate: number) => void;
}

export interface ReplayHandle {
  seek(matchSeconds: number): void;
  play(): void;
  pause(): void;
  setRate(rate: number): void;
  select(slot: Slot | null): void;
  setCamera(camera: ReplayCamera): void;
  destroy(): void;
  readonly flat?: boolean;
  readonly status: { ok: boolean; level: string; reason: string | null };
}

/** `match` is the result envelope's `match`. Null: nothing to replay. */
export function toReplay(match: unknown): Replay | null;
export function hasWebGL(): boolean;
export function mountReplay(root: HTMLElement, opts: ReplayOptions & { fallback: false }): Promise<ReplayHandle | null>;
export function mountReplay(root: HTMLElement, opts: ReplayOptions): Promise<ReplayHandle>;
