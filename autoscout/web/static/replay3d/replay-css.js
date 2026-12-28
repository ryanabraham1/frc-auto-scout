// From FRC Vision Scout, Copyright (c) 2026 Jonathan Norris, MIT (LICENSE-frc-vision-scout.txt).
// The replay's stylesheet. mount() puts it inside the replay's own shadow root, so no rule here can reach the host
// page and no host rule (element selectors, *, box-sizing, fonts, line-height, button / select styles) can reach in;
// inherited properties are reset on .r3d. Sizes follow the container (the narrow / short classes are set from its
// size by a ResizeObserver, not from the window); safe-area insets apply only with .sa (stand-alone page or full
// screen). Dark only.
export const CSS = `
:host { display: block; }
.r3d {
  all: initial;
  --bg: #0b0e13;
  --panel: rgba(14, 18, 25, 0.82);
  --line: rgba(255, 255, 255, 0.12);
  --text: #e9edf3;
  --muted: #9aa5b4;
  --red: #e0303e;
  --blue: #3a74ff;
  --fuel: #f5c518;
  --sat: 0px; --sar: 0px; --sab: 0px; --sal: 0px;
  position: absolute; inset: 0; display: block; overflow: hidden; background: var(--bg); color: var(--text);
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; font-size: 14px; line-height: normal;
  color-scheme: dark; -webkit-text-size-adjust: 100%; text-size-adjust: 100%; user-select: none; -webkit-user-select: none;
}
.r3d.sa { --sat: env(safe-area-inset-top, 0px); --sar: env(safe-area-inset-right, 0px); --sab: env(safe-area-inset-bottom, 0px); --sal: env(safe-area-inset-left, 0px); }
.r3d *, .r3d *::before, .r3d *::after { box-sizing: border-box; }
.r3d [hidden] { display: none !important; }
.r3d .view { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; outline: none; }
/* embedded and not full screen (touch: "auto"), or touch: "scroll-y": the browser scrolls the page on vertical swipes */
.r3d.tscroll .view { touch-action: pan-y; }
/* the picture alone (ui "none") */
.r3d.r3d.bare { pointer-events: none; }
.r3d.r3d.bare > :not(.view) { display: none !important; }
.r3d.r3d.bare .view { touch-action: auto; }
.r3d button, .r3d select {
  font: inherit; font-size: 14px; line-height: 1.2; letter-spacing: normal; text-transform: none; margin: 0; color: var(--text);
  background: rgba(255, 255, 255, 0.08); border: 1px solid var(--line); box-shadow: none;
  border-radius: 8px; padding: 6px 10px; min-height: 36px; height: auto; width: auto; cursor: pointer; -webkit-tap-highlight-color: transparent;
}
.r3d button:hover, .r3d select:hover { background-color: rgba(255, 255, 255, 0.14); }
.r3d button:focus-visible, .r3d select:focus-visible { outline: 2px solid var(--fuel); outline-offset: 1px; }
.r3d select { appearance: none; -webkit-appearance: none; padding-right: 26px; background-image: linear-gradient(45deg, transparent 50%, var(--muted) 50%), linear-gradient(135deg, var(--muted) 50%, transparent 50%); background-position: calc(100% - 14px) 50%, calc(100% - 9px) 50%; background-size: 5px 5px; background-repeat: no-repeat; }
.r3d select option, .r3d select optgroup { background: #161b23; color: var(--text); }

/* ---------------------------------------------------------------- top HUD */
.r3d .hud {
  position: absolute; left: 0; right: 0; top: 0; display: grid; grid-template-columns: 1fr auto 1fr; align-items: start;
  gap: 8px; padding: max(8px, var(--sat)) max(10px, var(--sar)) 18px max(10px, var(--sal));
  background: linear-gradient(to bottom, rgba(8, 10, 14, 0.85), rgba(8, 10, 14, 0)); pointer-events: none;
}
.r3d .hud > * { pointer-events: auto; }
.r3d .title { line-height: 1.15; min-width: 0; }
.r3d .mname { font-weight: 700; font-size: 15px; }
.r3d .mevent { color: var(--muted); font-size: 12px; }
.r3d .score { display: flex; align-items: stretch; border-radius: 10px; overflow: hidden; border: 1px solid var(--line); background: var(--panel); }
/* the video has red on the right: its score bar has blue first, so ours too */
.r3d.redright .score { flex-direction: row-reverse; }
.r3d .score .al { min-width: 74px; padding: 4px 10px 5px; text-align: center; }
.r3d .score .al.red { background: linear-gradient(180deg, rgba(224, 48, 62, 0.55), rgba(224, 48, 62, 0.25)); }
.r3d .score .al.blue { background: linear-gradient(180deg, rgba(58, 116, 255, 0.55), rgba(58, 116, 255, 0.25)); }
.r3d .pts { font-size: 26px; font-weight: 800; line-height: 1.05; font-variant-numeric: tabular-nums; }
.r3d .sub { font-size: 11px; color: #f1f3f7; opacity: 0.9; font-variant-numeric: tabular-nums; }
.r3d .sub span { color: var(--fuel); font-weight: 700; }
.r3d .hub { margin-top: 3px; font-size: 9px; font-weight: 700; letter-spacing: 0.04em; padding: 1px 5px; border-radius: 4px; background: rgba(0, 0, 0, 0.35); color: rgba(255, 255, 255, 0.45); }
.r3d .hub.on { background: #fff; color: #111; box-shadow: 0 0 8px rgba(255, 255, 255, 0.6); }
.r3d .clock { min-width: 104px; text-align: center; padding: 4px 8px; display: flex; flex-direction: column; justify-content: center; }
.r3d .phase { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: var(--fuel); white-space: nowrap; }
.r3d .time { font-size: 24px; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.05; }
.r3d .shift { font-size: 10px; color: var(--muted); min-height: 12px; white-space: nowrap; }
.r3d .topbtns { grid-column: 3; justify-self: end; display: flex; gap: 6px; }
/* About ("?") and full screen: square icon buttons of the same size in every layout */
.r3d .topbtns .fsBtn, .r3d .topbtns .aboutBtn { width: 36px; height: 36px; padding: 0; }
/* these lie on the picture, which can be bright behind them (Follow is close up) */
.r3d .topbtns button, .r3d .card.line button { background: rgba(20, 24, 31, 0.85); }
.r3d .aboutBtn { position: relative; font-weight: 800; }
.r3d.noscore .score, .r3d.noscore .title { visibility: hidden; }
.r3d.noscore .hud { background: none; }

/* ---------------------------------------------------------------- messages */
.r3d .msg {
  position: absolute; left: 50%; top: calc(86px + var(--sat)); transform: translateX(-50%); max-width: min(520px, calc(100% - 20px));
  background: rgba(10, 13, 18, 0.86); border: 1px solid rgba(245, 197, 24, 0.55); border-radius: 10px; padding: 8px 12px;
  font-size: 13px; line-height: 1.4; text-align: center; color: #e9edf3;
}

/* ---------------------------------------------------------------- robot card */
.r3d .card {
  position: absolute; left: max(10px, var(--sal)); bottom: calc(142px + var(--sab)); width: 236px;
  background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--muted); border-radius: 10px; padding: 8px 10px 9px;
  backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
  display: grid; grid-template-columns: 1fr auto; align-items: center; column-gap: 6px;
}
.r3d.notime .card { bottom: calc(96px + var(--sab)); }
.r3d .card.red { border-left-color: var(--red); }
.r3d .card.blue { border-left-color: var(--blue); }
/* .cinfo wraps the team, the figures and the SCORING / PASSING badge (one box in the one-line card); here it is transparent */
.r3d .cinfo { display: contents; }
.r3d .cId { grid-column: 1; grid-row: 1; min-width: 0; }
.r3d .cbtns { grid-column: 2; grid-row: 1; }
.r3d .card dl { grid-column: 1 / -1; grid-row: 2; }
.r3d .cShoot { grid-column: 1 / -1; grid-row: 3; justify-self: start; }
.r3d .cFuelA, .r3d .cFuelU { display: none; }
.r3d .cTeam { font-size: 22px; font-weight: 800; }
/* the name is unknown at this moment (name states, see replay.js): the slot label in grey, as the floating label */
.r3d .cTeam.unk { color: #a9adb5; }
.r3d .cSlot { color: var(--muted); text-transform: uppercase; font-size: 11px; letter-spacing: 0.04em; }
.r3d .cbtns { display: flex; gap: 4px; }
.r3d .cbtns button { min-height: 28px; padding: 2px 8px; font-size: 12px; }
.r3d .card dl { margin: 6px 0 0; padding: 0; display: grid; grid-template-columns: 1fr 1fr; gap: 4px 10px; }
.r3d .card dl > div { margin: 0; padding: 0; }
.r3d .card dt { font-size: 10px; color: var(--muted); margin: 0; }
/* a generic model (sim.js GENERIC): said only on the roomy card, whose size does not come from its text */
.r3d .cGen { display: none; }
.r3d:not(.narrow):not(.short):not(.tiny) .card:not(.line) .cGen:not([hidden]) { display: inline; }
/* autoscout: one game's rows; a robot's match totals under its figures */
.r3d.is25 .g26, .r3d.is26 .g25, .r3d.is25 .cdType, .r3d [hidden] { display: none !important; }
.r3d .sub i { font-style: normal; }
.r3d .cMore { grid-column: 1 / -1; margin: 5px 0 0; font-size: 11px; line-height: 1.35; color: #c9ced8; }
.r3d.narrow .cMore, .r3d.short .cMore { margin-top: 2px; font-size: 10.5px; }
.r3d.tiny .cMore { margin-top: 1px; font-size: 9.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.r3d .card.line .cMore { display: none; }
.r3d .about a { color: inherit; }
.r3d .card dd { margin: 0; font-size: 14px; font-weight: 650; font-variant-numeric: tabular-nums; }
.r3d .cTrack.est { color: #c9b27a; }
/* not seen (see replay.js): greyer than estimated */
.r3d .cTrack.ns { color: var(--muted); }
.r3d .cShoot { margin-top: 6px; font-size: 10px; font-weight: 800; letter-spacing: 0.08em; color: #111; background: var(--fuel); border-radius: 4px; padding: 2px 6px; display: inline-block; }

/* ---------------------------------------------------------------- bottom bar */
.r3d .bar {
  position: absolute; left: 0; right: 0; bottom: 0; padding: 18px max(10px, var(--sar)) max(10px, var(--sab)) max(10px, var(--sal));
  background: linear-gradient(to top, rgba(8, 10, 14, 0.92), rgba(8, 10, 14, 0)); display: flex; flex-direction: column; gap: 8px;
}
.r3d .row { display: flex; align-items: center; gap: 8px; min-width: 0; }
.r3d.notime .row1, .r3d.notime .speed { display: none; }
.r3d .play { width: 44px; height: 40px; padding: 0; font-size: 16px; flex: none; background: rgba(245, 197, 24, 0.18); border-color: rgba(245, 197, 24, 0.5); }
.r3d .scrub { position: relative; flex: 1; height: 30px; border-radius: 6px; overflow: hidden; border: 1px solid var(--line); cursor: pointer; touch-action: none; min-width: 60px; }
.r3d .scrubc { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.r3d .headpos { position: absolute; top: -2px; bottom: -2px; width: 3px; margin-left: -1px; background: #fff; box-shadow: 0 0 6px rgba(255, 255, 255, 0.9); pointer-events: none; }
.r3d .vt { font-variant-numeric: tabular-nums; font-size: 13px; color: var(--muted); min-width: 34px; text-align: right; }
.r3d .speed { width: 52px; padding: 0; flex: none; }
.r3d .cam { flex: none; max-width: 46%; }
.r3d .chips { display: flex; gap: 5px; overflow-x: auto; flex: 1; min-width: 0; scrollbar-width: none; }
.r3d .chips::-webkit-scrollbar { display: none; }
.r3d .chip { flex: none; font-weight: 800; font-variant-numeric: tabular-nums; padding: 4px 9px; border-width: 2px; }
.r3d .chip.red { border-color: rgba(224, 48, 62, 0.75); background: rgba(224, 48, 62, 0.18); }
.r3d .chip.blue { border-color: rgba(58, 116, 255, 0.8); background: rgba(58, 116, 255, 0.18); }
.r3d .chip.on { background: #fff; color: #111; }
.r3d .chip:disabled { opacity: 0.4; cursor: default; }
/* a team that did not play (class dnp, set in replay.js; the 2D site uses the same names): dashed, the number struck
   through, a small DNP tag after it. Kept on one line so the chip row scrolls sideways instead of wrapping */
.r3d .chip.dnp, .r3d .chip.dnp:disabled { opacity: 0.6; border-style: dashed; white-space: nowrap; }
.r3d .chip .pk-t { text-decoration: line-through; text-decoration-thickness: 1.5px; }
.r3d .chip .pk-dnp { margin-left: 3px; font-size: 9px; font-weight: 800; letter-spacing: 0.04em; vertical-align: 1px; }
.r3d .labels { flex: none; width: 38px; padding: 0; font-weight: 800; }
.r3d .labels.on { background: rgba(255, 255, 255, 0.22); }

/* ---------------------------------------------------------------- about */
/* a <dialog>: the browser's own size, border and colours are undone here */
.r3d .about { position: absolute; inset: 0; width: 100%; height: 100%; max-width: none; max-height: none; margin: 0; border: 0; color: inherit; background: rgba(0, 0, 0, 0.55); display: flex; align-items: center; justify-content: center; padding: 12px; z-index: 10; }
.r3d .panel {
  position: relative; max-width: 620px; max-height: 100%; display: flex; flex-direction: column; overflow: hidden; background: #121821;
  border: 1px solid var(--line); border-radius: 12px; font-size: 14px; line-height: 1.45; user-select: text; -webkit-user-select: text;
}
/* the title and close button stay put; only the text below scrolls (inside the box, never the host page) */
.r3d .phead { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 10px 4px 18px; flex: none; }
.r3d .pbody { overflow: auto; overscroll-behavior: contain; padding: 0 18px 12px; min-height: 0; flex: 1 1 auto; }
.r3d .panel h2 { margin: 0; font-size: 18px; font-weight: 700; }
.r3d .panel h3 { margin: 12px 0 4px; font-size: 13px; font-weight: 700; color: var(--fuel); text-transform: uppercase; letter-spacing: 0.05em; }
.r3d .panel ul { margin: 0; padding-left: 18px; list-style: disc; }
.r3d .panel li { margin: 3px 0; display: list-item; }
.r3d .panel p { margin: 8px 0; }
.r3d .panel b { font-weight: 700; }
.r3d .aboutStats, .r3d .aboutTeams, .r3d .panel .fine { color: #c3ccd8; font-size: 13px; }
.r3d .aboutClose { width: 36px; padding: 0; flex: none; }
.r3d .aboutSum { color: #e9edf3; }
.r3d .panel:focus { outline: none; }
/* how to move the view: for fingers or for a mouse, whichever this device has */
@media (pointer: coarse) { .r3d .mouseHelp { display: none; } }
@media not all and (pointer: coarse) { .r3d .touchHelp { display: none; } }

.r3d .loading { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; color: var(--muted); font-size: 15px; background: var(--bg); padding: 20px; text-align: center; }
/* the close control of the fill-the-window full screen (browsers without element full screen, e.g. iPhone Safari) */
.r3d .fsClose { position: absolute; z-index: 20; right: max(10px, var(--sar)); top: calc(max(8px, var(--sat)) + 44px); font-weight: 700; background: rgba(20, 24, 31, 0.92); }

/* ---------------------------------------------------------------- narrow containers (phones) */
.r3d.narrow .hud { grid-template-columns: 1fr auto; padding-bottom: 12px; }
.r3d.narrow .title { display: none; }
.r3d.narrow .score { grid-column: 1; justify-self: start; }
.r3d.narrow .score .al { min-width: 62px; padding: 3px 6px 4px; }
.r3d.narrow .pts { font-size: 21px; }
.r3d.narrow .clock { min-width: 92px; padding: 3px 4px; }
.r3d.narrow .time { font-size: 20px; }
.r3d.narrow .topbtns { grid-column: 2; flex-direction: column; }
.r3d.narrow .topbtns button { min-height: 32px; font-size: 12px; padding: 4px 8px; }
.r3d.narrow .topbtns .fsBtn, .r3d.narrow .topbtns .aboutBtn { width: 32px; height: 32px; padding: 0; }
.r3d.narrow .msg { top: calc(150px + var(--sat)); }
.r3d.narrow .fsClose { top: calc(max(8px, var(--sat)) + 80px); }
.r3d.narrow.fb .msg { top: calc(190px + var(--sat)); }
.r3d.narrow .card { bottom: calc(150px + var(--sab)); left: 10px; right: 10px; width: auto; padding: 5px 10px 6px; }
.r3d.narrow.notime .card { bottom: calc(104px + var(--sab)); }
.r3d.narrow .card dl { grid-template-columns: repeat(4, auto); gap: 1px 10px; margin-top: 3px; }
.r3d.narrow .card dt { font-size: 9px; }
.r3d.narrow .card dd { font-size: 13px; }
.r3d.narrow .cTeam { font-size: 18px; }
.r3d.narrow .cShoot { position: absolute; grid-area: auto; right: 118px; top: 9px; margin: 0; }
.r3d.narrow .bar { gap: 6px; padding-top: 12px; }
.r3d.narrow .row2 { flex-wrap: wrap; }
.r3d.narrow .chips { order: 3; flex-basis: 100%; }
.r3d.narrow .chip { padding: 4px 8px; font-size: 13px; min-height: 34px; }
.r3d.narrow .chip .pk-dnp { font-size: 8.5px; }
.r3d.narrow .cam { flex: 1 1 0; min-width: 0; max-width: none; }
/* short containers (phones in landscape) */
.r3d.short .hud { padding-top: max(4px, var(--sat)); padding-bottom: 8px; grid-template-columns: 1fr auto 1fr; }
.r3d.short .title { display: none; }
.r3d.short .score { grid-column: 2; }
.r3d.short .topbtns { grid-column: 3; flex-direction: row; }
.r3d.short .pts { font-size: 18px; }
.r3d.short .time { font-size: 18px; }
.r3d.short .hub { font-size: 8px; margin-top: 1px; padding: 0 4px; }
.r3d.short .bar { padding-top: 4px; gap: 4px; }
.r3d.short .bar button, .r3d.short .bar select { min-height: 32px; }
.r3d.short .play { height: 32px; }
.r3d.short .scrub { height: 26px; }
.r3d.short .row2 { flex-wrap: nowrap; }
.r3d.short .chips { order: 0; flex-basis: auto; }
.r3d.short .chip { padding: 2px 7px; font-size: 12.5px; }
.r3d.short .msg { top: auto; bottom: calc(84px + var(--sab)); }
.r3d.short .card { bottom: calc(84px + var(--sab)); padding: 5px 8px 6px; width: max-content; max-width: calc(100% - 20px); right: auto; }
.r3d.short .card dd, .r3d.short .card dt { white-space: nowrap; }
.r3d.short .cShoot { position: static; display: inline-block; margin-top: 3px; }
.r3d.short .card dl { grid-template-columns: repeat(4, auto); }
.r3d.short .cTeam { font-size: 18px; }
.r3d.short .fsClose { top: max(6px, var(--sat)); right: calc(max(10px, var(--sar)) + 96px); }

/* tiny containers (class set from the container size in replay.js: height < 360, or width < 420 with height < 480),
   e.g. a 375 x 280 box under a pinned video: compact controls, a dot on the About button, the robot card at the left
   just above the controls (at the top left when the score bar is hidden), out of the middle of the field */
/* the dot in the corner of the "?" button until the About panel is first opened */
.r3d.tiny:not(.aboutSeen) .aboutBtn::after { content: ""; position: absolute; top: 3px; right: 3px; width: 7px; height: 7px; border-radius: 50%; background: var(--fuel); box-shadow: 0 0 0 1.5px rgba(14, 18, 25, 0.9); pointer-events: none; }
.r3d.tiny .hud { grid-template-columns: 1fr auto; padding: max(6px, var(--sat)) max(8px, var(--sar)) 8px max(8px, var(--sal)); gap: 6px; }
.r3d.tiny .title { display: none; }
.r3d.tiny .score { grid-column: 1; justify-self: start; border-radius: 8px; }
.r3d.tiny .score .al { min-width: 48px; padding: 2px 5px 3px; }
.r3d.tiny .pts { font-size: 16px; }
.r3d.tiny .sub { font-size: 9.5px; }
.r3d.tiny .hub { font-size: 7.5px; margin-top: 1px; padding: 0 3px; }
.r3d.tiny .clock { min-width: 66px; padding: 2px 4px; }
.r3d.tiny .phase, .r3d.tiny .shift { font-size: 8.5px; min-height: 0; }
.r3d.tiny .time { font-size: 15px; }
.r3d.tiny .topbtns { grid-column: 2; flex-direction: row; gap: 5px; }
.r3d.tiny .topbtns button { min-height: 30px; font-size: 12px; padding: 3px 9px; }
.r3d.tiny .topbtns .fsBtn, .r3d.tiny .topbtns .aboutBtn { width: 30px; height: 30px; padding: 0; }
.r3d.tiny .bar { gap: 4px; padding: 6px max(8px, var(--sar)) max(6px, var(--sab)) max(8px, var(--sal)); }
.r3d.tiny .row { gap: 5px; }
.r3d.tiny .row2 { flex-wrap: nowrap; }
.r3d.tiny .bar button, .r3d.tiny .bar select { min-height: 30px; font-size: 12px; }
.r3d.tiny .play { width: 36px; height: 30px; }
.r3d.tiny .scrub { height: 24px; }
.r3d.tiny .vt { font-size: 12px; min-width: 30px; }
.r3d.tiny .speed { width: 40px; }
.r3d.tiny .cam { flex: 0 1 auto; min-width: 0; max-width: 32%; padding: 3px 22px 3px 8px; }
.r3d.tiny .chips { order: 0; flex: 1 1 auto; flex-basis: auto; gap: 4px; }
.r3d.tiny .chip { padding: 2px 5px; font-size: 11.5px; min-height: 30px; border-width: 2px; }
/* the six chips are tight here: the DNP tag as small as stays readable, closer to the number */
.r3d.tiny .chip .pk-dnp { font-size: 8px; margin-left: 2px; letter-spacing: 0.02em; }
/* more chips than fit: they scroll sideways; the fade at the right edge says so (class set in replay.js) */
.r3d .chips.more { -webkit-mask-image: linear-gradient(to right, #000 calc(100% - 22px), transparent); mask-image: linear-gradient(to right, #000 calc(100% - 22px), transparent); }
.r3d .chips.more.end { -webkit-mask-image: none; mask-image: none; }
.r3d.tiny .labels { width: 30px; }
.r3d.tiny .msg { top: auto; bottom: calc(46px + var(--sab)); font-size: 11px; padding: 3px 8px; max-width: calc(100% - 16px); width: max-content; border-radius: 8px; }
.r3d.tiny .msgMore { display: none; }
.r3d.tiny:not(.notime) .msg { bottom: calc(80px + var(--sab)); }
/* .r3d.r3d: outranks the narrow / short / notime card rules above */
.r3d.r3d.tiny .card { left: max(8px, var(--sal)); right: auto; bottom: calc(46px + var(--sab)); width: max-content; max-width: calc(100% - 16px); padding: 3px 8px 4px; border-left-width: 3px; }
.r3d.r3d.tiny:not(.notime) .card { bottom: calc(80px + var(--sab)); }
.r3d.tiny .cTeam { font-size: 15px; }
.r3d.tiny .cSlot { font-size: 9.5px; }
.r3d.tiny .cbtns button { min-height: 28px; padding: 1px 8px; font-size: 11.5px; }
.r3d.tiny .card dl { grid-template-columns: repeat(2, auto); gap: 0 8px; margin-top: 2px; }
.r3d.tiny .card dl > div:first-child, .r3d.tiny .card dl > div:last-child { display: none; }
.r3d.tiny .card dt { font-size: 8.5px; white-space: nowrap; }
.r3d.tiny .card dd { font-size: 12px; white-space: nowrap; }
.r3d.tiny .cShoot { position: static; margin-top: 2px; font-size: 8.5px; padding: 1px 4px; }
.r3d.tiny .about { padding: 6px; }
.r3d.tiny .panel { font-size: 13px; line-height: 1.4; border-radius: 10px; }
.r3d.tiny .phead { padding: 6px 6px 2px 12px; }
.r3d.tiny .pbody { padding: 0 12px 8px; }
.r3d.tiny .panel h2 { font-size: 15px; }
.r3d.tiny .panel h3 { font-size: 11.5px; margin-top: 9px; }
.r3d.tiny .aboutClose { width: 32px; min-height: 32px; }

/* the About panel on a phone: the whole page, whatever the size of the replay's box (.page: set in replay.js while the
   dialog is modal). .r3d.r3d: outranks the tiny rules above */
.r3d.r3d .about.page { position: fixed; padding: 0; background: #121821; }
.r3d.r3d .about.page .panel { width: 100%; height: 100%; max-width: none; border: 0; border-radius: 0; font-size: 16px; line-height: 1.5; }
.r3d.r3d .about.page .phead { touch-action: none; border-bottom: 1px solid var(--line);
  padding: calc(8px + env(safe-area-inset-top, 0px)) calc(10px + env(safe-area-inset-right, 0px)) 8px calc(18px + env(safe-area-inset-left, 0px)); }
.r3d.r3d .about.page .pbody { padding: 4px calc(18px + env(safe-area-inset-right, 0px)) calc(24px + env(safe-area-inset-bottom, 0px)) calc(18px + env(safe-area-inset-left, 0px)); }
.r3d.r3d .about.page h2 { font-size: 20px; }
.r3d.r3d .about.page h3 { font-size: 14px; margin-top: 18px; }
.r3d.r3d .about.page .aboutStats, .r3d.r3d .about.page .aboutTeams, .r3d.r3d .about.page .fine { font-size: 15px; }
.r3d.r3d .about.page .aboutClose { width: 44px; min-height: 44px; font-size: 16px; }

/* ui.camera / ui.labels hidden: no camera menu / no labels button */
.r3d.nocam .cam, .r3d.nolabels .labels { display: none; }
.r3d.nochips .chips { display: none; }
/* .ovl (set in replay.js): no timeline and no chips, so the camera menu and / or the labels button, whichever is
   shown, sit as small overlay controls at the bottom left of the view (no bottom row); the robot card and the messages
   move up to clear them. .r3d.r3d: outranks the narrow / short / tiny rules above */
.r3d.r3d.ovl .bar { left: 0; right: auto; padding: 0 0 max(8px, var(--sab)) max(8px, var(--sal)); background: none; gap: 0; pointer-events: none; }
.r3d.r3d.ovl .row2 { pointer-events: auto; flex-wrap: nowrap; gap: 6px; }
.r3d.r3d.ovl .cam { flex: none; max-width: 150px; min-width: 0; min-height: 34px; font-size: 12.5px; padding: 4px 24px 4px 10px; background-color: rgba(14, 18, 25, 0.82); }
.r3d.r3d.ovl .labels { width: 34px; min-height: 34px; font-size: 13px; background-color: rgba(14, 18, 25, 0.82); }
.r3d.r3d.ovl .labels.on { background-color: rgba(70, 76, 88, 0.92); }
.r3d.r3d.ovl .card { bottom: calc(52px + var(--sab)); }
.r3d.r3d.tiny.ovl .msg { bottom: calc(50px + var(--sab)); }
/* .nobot: timeline, chips, camera menu and labels button all hidden: nothing at the bottom of the view */
.r3d.nobot .bar { display: none; }
.r3d.r3d.nobot .card { bottom: calc(10px + var(--sab)); }
.r3d.r3d.tiny.nobot .msg { bottom: calc(10px + var(--sab)); }

/* score bar hidden: the About and full-screen buttons always side by side */
.r3d.noscore .topbtns { flex-direction: row; }
/* the robot card as one line in the top bar (score bar hidden), left of the About and full-screen buttons and as tall
   as they are. replay.js sets --cT / --cL / --cH / --cFs from the About button, --cAv (the width left of the buttons)
   and the compression classes k1-k5 (see layoutCard). The team and figures are one box with the alliance stripe;
   Follow and close look like the top bar's buttons */
.r3d.r3d.r3d.r3d .card.line {
  top: var(--cT, 8px); left: var(--cL, 10px); right: auto; bottom: auto; height: var(--cH, 36px);
  width: max-content; max-width: var(--cAv, 200px); padding: 0; border: 0; border-radius: 0; background: none;
  backdrop-filter: none; -webkit-backdrop-filter: none; display: flex; align-items: stretch; gap: 4px;
  overflow: hidden; white-space: nowrap; font-size: var(--cFs, 14px);
}
.r3d .card.line .cinfo {
  display: flex; align-items: center; gap: 7px; flex: none; min-width: 0; padding: 0 8px 0 7px; overflow: hidden;
  background: var(--panel); border: 1px solid var(--line); border-left: 4px solid var(--muted); border-radius: 8px;
  backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px);
}
.r3d .card.line.red .cinfo { border-left-color: var(--red); }
.r3d .card.line.blue .cinfo { border-left-color: var(--blue); }
.r3d .card.line .cId { display: flex; align-items: baseline; gap: 5px; flex: none; }
.r3d.r3d .card.line .cTeam { font-size: 1.15em; font-weight: 800; }
.r3d.r3d .card.line .cSlot { font-size: 0.72em; }
.r3d.r3d .card.line dl { display: contents; margin: 0; }
.r3d.r3d .card.line dl > div { display: flex; align-items: baseline; gap: 4px; flex: none; }
.r3d.r3d .card.line .cdType, .r3d.r3d .card.line .cdTrack, .r3d.r3d .card.line .cShoot { display: none; }
.r3d.r3d .card.line dt { font-size: 0.72em; white-space: nowrap; }
.r3d.r3d .card.line dd { font-size: 0.95em; white-space: nowrap; }
.r3d.r3d .card.line .cbtns { display: flex; gap: 4px; flex: none; }
.r3d.r3d .card.line .cbtns button { min-height: 0; height: 100%; padding: 0 9px; font-size: 1em; }
.r3d.r3d .card.line .cardClose { width: var(--cH, 36px); padding: 0; }
/* compression, in order: the fuel range; the labels (then "≈ n fuel"); the alliance text; tighter spacing; the fuel
   figure */
.r3d .card.line.k1 .cFuelR { display: none; }
.r3d.r3d .card.line.k2 dt { display: none; }
.r3d .card.line.k2 .cFuelA, .r3d .card.line.k2 .cFuelU { display: inline; }
.r3d.r3d .card.line.k3 .cSlot { display: none; }
.r3d .card.line.k4 .cinfo { gap: 5px; padding: 0 6px 0 5px; }
.r3d.r3d .card.line.k4 .cardFollow { padding: 0 7px; }
.r3d.r3d.r3d.r3d .card.line.k4 { gap: 3px; }
.r3d.r3d .card.line.k5 .cdFuel { display: none; }
`;
