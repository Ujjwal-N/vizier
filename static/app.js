import Alpine from "https://cdn.jsdelivr.net/npm/alpinejs@3.15.12/dist/module.esm.js";
import {Chessboard, COLOR, BORDER_TYPE, INPUT_EVENT_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/Chessboard.js";
import {Markers, MARKER_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/extensions/markers/Markers.js";
import {PromotionDialog, PROMOTION_DIALOG_RESULT_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/extensions/promotion-dialog/PromotionDialog.js";
// The analysis board's rules engine. Legality, SAN and the resulting FEN are needed the
// moment a piece is dropped, and a round trip per move would make the board feel like a
// form; the server still owns PGN *import*, where python-chess keeps the variations.
import {Chess} from "https://cdn.jsdelivr.net/npm/chess.js@1.4.0/dist/esm/chess.js";

// A round generating this much is worth a reader's eye: the median across the committed
// runs is 222 generated tokens and a healthy maximum is under a thousand.
const HEAVY_ROUND = 2000;

const CDN = "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12";
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const EMPTY_FEN = "8/8/8/8/8/8/8/8";

// Browse-scope config keyed by the clicked metric: the row.outcomes field to filter on,
// the [positive, inverted] description wording, and the [positive, complement] nouns for
// the toggle button. One table drives viewRows, scopeLabel, and complementLabel.
const SCOPES = {
  solve: {field: "solved", label: ["solved puzzles", "unsolved puzzles"], toggle: ["solved", "unsolved"]},
  legal: {field: "legal", label: ["legal first move", "illegal first move"], toggle: ["legal", "illegal"]},
  mistake: {field: "mistake", label: ["first-move mistakes", "first move OK (not a mistake)"], toggle: ["first-move mistakes", "non-mistakes"]},
  any_mistake: {field: "any_mistake", label: ["≥1 candidate is a mistake", "no candidate is a mistake"], toggle: ["≥1-mistake positions", "clean positions"]},
};

// The cm-chessboard instances are imperative; keep them out of Alpine's reactive proxy.
// One per page: an instance is bound to a specific container element, so the browse layout
// and the FEN page cannot share one.
let board = null;
let fenBoard = null;

// Quiet-line playouts, keyed by the exact request. Module scope rather than component
// state for the same reason the boards are: Alpine proxies its data, and Map methods
// called through a Proxy throw on the receiver check. A playout is seconds of engine work
// and a pure function of its key, so revisiting a position must not pay for it twice.
const playoutCache = new Map();
const PLAYOUT_CACHE_MAX = 200;

// The analysis board's own instance, and its engine answers keyed by the exact question.
// Module scope for the same reasons as above: cm-chessboard is imperative, and a Map called
// through Alpine's proxy throws on the receiver check. Walking a game revisits positions
// constantly — stepping back through a line must not re-search every one of them.
let anBoard = null;
// Flips, one at a time. cm-chessboard's `setOrientation` *drops* a call made while a turn is
// already animating (it warns and returns), so pressing F twice quickly leaves the board
// drawn one way round and the component believing the other — a desync that never heals,
// because every later sync agrees with the state rather than the board. Chaining on the
// promise the previous turn returns means the next call is only made once `boardTurning` is
// back to false, so none of them are ever dropped.
let anTurning = Promise.resolve();
function turnBoard(color) {
  anTurning = anTurning.then(() => anBoard?.setOrientation(color, false));
  return anTurning;
}

const anEvalCache = new Map();
const AN_EVAL_CACHE_MAX = 400;

// How long a position has to stay on the board before it is worth searching. Holding an
// arrow key walks a whole line in under a second, and without this every position it passed
// through would be a depth-18 search that nothing will ever read.
const AN_EVAL_DEBOUNCE_MS = 180;

// Numeric annotation glyphs, for a PGN that carries them.
const NAG_GLYPH = {1: "!", 2: "?", 3: "‼", 4: "⁇", 5: "⁉", 6: "⁈", 7: "□"};

// One move of the tree as the move list renders it. `force` is whether the number has to be
// printed for a black move — true at the head of a line and again where a variation has just
// interrupted the one it belongs to, which is the same rule PGN itself uses for "12...".
function moveItem(node, path, force) {
  return {
    key: path.join("-") || "0",
    path,
    san: node.san + (node.nags || []).map((n) => NAG_GLYPH[n] || "").join(""),
    comment: node.comment || "",
    num: node.white ? `${node.number}.` : force ? `${node.number}...` : "",
  };
}

// The move tree flattened for display: a list of {depth, items}, mainline first, each
// variation on its own indented line directly under the move it answers. One walk shared by
// the renderer and nothing else — the tree itself stays a tree, which is what the board,
// the PGN writer and every path in `anPath` are addressed against.
//
// The mainline is a loop and only variations recurse, so nesting depth here is how deeply
// *annotated* a game is (rarely past 3), never how long it is.
function displayLines(root) {
  const lines = [];
  const walk = (node, path, depth, line, force) => {
    for (;;) {
      const kids = node.children || [];
      if (!kids.length) return;
      const mainPath = [...path, 0];
      line.items.push(moveItem(kids[0], mainPath, force));
      for (let i = 1; i < kids.length; i++) {
        const sub = {depth: depth + 1, items: [moveItem(kids[i], [...path, i], true)]};
        lines.push(sub);
        walk(kids[i], [...path, i], depth + 1, sub, false);
      }
      // A variation has come between this move and the next, so the line it belongs to
      // resumes below it — and restates its number, since the reader's eye has left it.
      if (kids.length > 1) {
        line = {depth, items: []};
        lines.push(line);
      }
      force = kids.length > 1;
      node = kids[0];
      path = mainPath;
    }
  };
  const first = {depth: 0, items: []};
  lines.push(first);
  walk(root, [], 0, first, true);
  return lines.filter((l) => l.items.length);
}

// The tree as PGN movetext, variations in parentheses. Written here rather than asked of the
// server because the tree only exists here — what the server parsed is one paste ago, and
// every move added since is the reason to copy it out.
function pgnMovetext(root) {
  const token = (node, force) =>
    (node.white ? `${node.number}. ` : force ? `${node.number}... ` : "") + node.san;
  // Each variation writes into its own buffer so it can be wrapped in parentheses whole.
  const write = (node, force, out) => {
    for (;;) {
      const kids = node.children || [];
      if (!kids.length) return out;
      out.push(token(kids[0], force));
      if (kids[0].comment) out.push(`{${kids[0].comment}}`);
      for (let i = 1; i < kids.length; i++) {
        const sub = [token(kids[i], true)];
        if (kids[i].comment) sub.push(`{${kids[i].comment}}`);
        write(kids[i], false, sub);
        out.push(`(${sub.join(" ")})`);
      }
      force = kids.length > 1;
      node = kids[0];
    }
  };
  return write(root, true, []).join(" ");
}

// Top-level <tag>body</tag> pairs from a model answer, in the order they were written. A
// regex rather than DOMParser because the answer is not a document — it has many roots, and
// a model that writes a bare "&" or "<" would make a parsed one fail whole.
// A ply's alternative replies.
function altsOf(ply) {
  return Array.isArray(ply?.alts) ? ply.alts : [];
}

const XML_SECTION = /<([a-z_][a-z0-9_]*)>([\s\S]*?)<\/\1>/gi;
function sectionsOf(text) {
  return [...(text || "").matchAll(XML_SECTION)].map((m) => ({tag: m[1], body: m[2].trim()}));
}

// Why a line stopped, in words. `quiet` is the one that means it worked.
// Why a divergence between the human reply and Stockfish's was recorded but not played out.
const UNBRANCHED = {
  cheap: "too close to be worth its own line",
  budget: "fork budget spent",
  no_room: "no plies left to play it out",
  unevaluated: "could not be evaluated",
};

const STOPPED = {
  quiet: "settled — the static eval agrees with the search",
  checkmate: "checkmate",
  draw: "drawn",
  max_plies: "still sharp at the ply limit",
  repetition: "repetition",
  no_move: "no legal move",
};

Alpine.data("viewer", () => ({
  page: "browse", // "browse" | "fen" | "analysis"  — the browser, a pasted position, the board
  view: "puzzles", // "puzzles" | "positions"  (top-level dataset-type toggle)
  mode: "table", // "table" | "browse"  (browse is opened by clicking a metric number)
  metrics: null,
  rows: [],
  i: 0,
  browserModel: "",
  panelTab: "model",
  promptTemplate: "",
  toolNames: [], // from /api/sources; informational only — the trace renders requiredTools
  requiredTools: [], // the subset whose absence is a finding rather than a non-event
  counts: {puzzles: 0, positions: 0},
  copyLabel: "copy prompt",
  copyFenLabel: "copy FEN",
  linePgnLabel: "copy pgn",
  // The active browse filter, set by clicking a metric: {name, kind, metric, invert}.
  // metric is "solve" (puzzles), "legal", "mistake" or "any_mistake" (positions); invert flips to the
  // complement subset. null in table mode.
  scope: null,
  // Optional puzzle-rating range narrowing the browse (puzzles only); null = unbounded.
  ratingMin: null,
  ratingMax: null,
  // Model selected in the solved-vs-unsolved-by-rating scatter (puzzle metrics view).
  scatterModel: "",

  // --- playout (the "Playout" tab, and the FEN page) ---
  playout: null, // the /api/playout payload for the current row, or null before it runs
  playoutLoading: false,
  playoutError: "",
  playoutThreshold: 5, // win% gap at or below which a position counts as settled
  playoutMaxPlies: 15,
  playoutUnits: "win", // "win" | "eval" — percentages, or the raw evals behind them
  // Which ply of which line is on the board, or null for the row's own position. The
  // browse board has no path/cursor machinery, so this one field plus the playoutFen
  // indirection in syncBoard is the whole of it.
  playoutAt: null,
  // Which line the table shows and the arrows walk: "main", or "a<forkPly>" for a branch.
  playoutLine: "main",
  // A FEN pasted into the tab, played out in place of the browsed row. Null = use the row.
  importFen: "",
  importedFen: null,
  importError: "",

  // --- analysis board ---
  // A pasted FEN or PGN, walked as a tree. The tree lives here, not on the server: the paste
  // is parsed there (python-chess keeps a PGN's variations), and from then on every move
  // played, every variation opened and every position visited is this side's, because a
  // round trip per move would make a board feel like a form.
  //
  // *Two* trees, not one. The Explanation tab is its own analysis board, rooted at the
  // position that was explained and seeded with the line the model was given — so you can
  // walk that line, branch off it and wander, and the game you pasted is exactly where you
  // left it when you come back. One board element, two sessions behind it; `anSess` picks
  // which one the tab is looking at and everything below reads the tree through that.
  anSessions: {
    board: {root: null, path: [], headers: {}},
    explain: {root: null, path: [], headers: {}},
  },
  anTab: "board", // "board" | "explain" — which session the board and the panel are showing
  anInput: "",
  anError: "",
  anOrientation: "white", // the board's, not a session's: one board, one way round
  // Stockfish for the position on the board: the eval bar and the lines beside it. Refetched
  // per position (nothing precomputed can cover a pasted game) and cached by fen+settings.
  anEval: null,
  anEvalLoading: false,
  anEvalError: "",
  anDepth: 18,
  anMultipv: 3,
  // The Explain answers, keyed by the fen they were asked about — walk away from a position
  // and back and its explanation is still there, which is the point of having paid for it.
  anExplains: {},
  anExplaining: false,
  // The tool loop as it happens, and afterwards: each round's reasoning with the calls that
  // round made, in order. Kept on the answer rather than in transient state, so it survives
  // the answer landing and is still there when you come back to the position.
  anModels: [],
  anModel: "",
  // What the button runs, reported by the server so the page can say it. Not settings: the
  // arm and the thinking budget are the workers' and there is no route that accepts either.
  anMode: "",
  anThinkingBudget: 0,
  anFenLabel: "copy FEN",
  anPgnLabel: "copy PGN",

  get isPuzzles() {
    return this.view === "puzzles";
  },

  // --- metric table / charts ---
  get metricRows() {
    return this.metrics?.models || [];
  },
  // Table rows sorted ascending (worst-first). Puzzles: by solve rate. Positions: by
  // legal rate, then (since engines all tie at 100% legal) avg cp loss descending so
  // the ordering stays a clean worst-to-best top-to-bottom.
  get tableRows() {
    const rows = [...this.metricRows];
    if (this.isPuzzles) {
      return rows.sort((a, b) => (a.solve_rate ?? 0) - (b.solve_rate ?? 0));
    }
    return rows.sort(
      (a, b) =>
        (a.legal_rate ?? 0) - (b.legal_rate ?? 0) ||
        (b.avg_cp_loss ?? -Infinity) - (a.avg_cp_loss ?? -Infinity),
    );
  },
  get maxRating() {
    return Math.max(1, ...this.metricRows.map((m) => m.rating || 0));
  },
  get maxLoss() {
    return Math.max(1, ...this.metricRows.map((m) => m.avg_cp_loss || 0));
  },
  barPct(value, max) {
    return max ? Math.max(0, (value / max) * 100) : 0;
  },
  sortAsc(key) {
    return [...this.metricRows].sort((a, b) => (a[key] ?? 0) - (b[key] ?? 0));
  },
  // Models selectable in the scatter (real solvers only — skip the human estimate).
  get scatterModels() {
    return this.metricRows.filter((m) => !m.est).map((m) => m.name);
  },
  // SVG geometry for the solved/unsolved-by-rating scatter of the selected model. Each
  // attempted puzzle is a dot placed at its rating (x), in the solved or failed lane (y,
  // jittered so overlaps are visible). Returns null when the model has no rated attempts.
  get scatter() {
    const name = this.scatterModel;
    const rows = [];
    for (const r of this.rows) {
      const o = r.outcomes?.[name];
      const rt = r.puzzle?.rating;
      if (o && rt != null && "solved" in o) rows.push({rating: rt, solved: !!o.solved});
    }
    if (!rows.length) return null;
    const W = 1000, H = 240, padL = 60, padR = 16, padT = 16, padB = 44;
    const rmin = Math.min(...rows.map((r) => r.rating));
    const rmax = Math.max(...rows.map((r) => r.rating));
    const span = Math.max(1, rmax - rmin);
    const xOf = (rt) => padL + ((rt - rmin) / span) * (W - padL - padR);
    // Solved and failed share ONE band, jittered so the density mix at each rating shows.
    const centerY = (padT + (H - padB)) / 2;
    const bandH = H - padB - padT - 12;
    const pts = rows.map((r, i) => ({
      x: xOf(r.rating),
      y: centerY + (((i * 47) % bandH) - bandH / 2),
      solved: r.solved,
    }));
    const step = span > 1500 ? 400 : span > 600 ? 200 : 100;
    const ticks = [];
    for (let t = Math.ceil(rmin / step) * step; t <= rmax; t += step) ticks.push({x: xOf(t), t});
    const nSolved = rows.filter((r) => r.solved).length;
    return {W, H, padL, padT, padB, pts, ticks, n: rows.length, nSolved};
  },
  // The scatter as an SVG string (injected via x-html): Alpine's <template x-for> can't
  // create SVG-namespaced children, so we build the markup ourselves. Data is our own.
  get scatterSvg() {
    const s = this.scatter;
    if (!s) return "";
    // Draw failed first, solved on top, so both colors read in the overlapped band.
    const dot = (p) => `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="3.5" class="${p.solved ? "dot-solved" : "dot-fail"}"/>`;
    const dots =
      s.pts.filter((p) => !p.solved).map(dot).join("") + s.pts.filter((p) => p.solved).map(dot).join("");
    const grid = s.ticks
      .map(
        (t) =>
          `<line class="grid" x1="${t.x.toFixed(1)}" y1="${s.padT}" x2="${t.x.toFixed(1)}" y2="${s.H - s.padB}"/>` +
          `<text class="tick" x="${t.x.toFixed(1)}" y="${s.H - s.padB + 18}" text-anchor="middle">${t.t}</text>`,
      )
      .join("");
    return (
      `<svg class="scatter" viewBox="0 0 ${s.W} ${s.H}" preserveAspectRatio="xMidYMid meet">` +
      grid +
      `<text class="axis-title" x="${(s.padL + s.W) / 2}" y="${s.H - 4}" text-anchor="middle">puzzle rating</text>` +
      dots +
      `</svg>`
    );
  },

  // --- browse: rows are the scope's subset ---
  get viewRows() {
    if (!this.scope) return [];
    const {name, metric, invert} = this.scope;
    const field = SCOPES[metric].field;
    return this.rows.filter((r) => {
      const o = r.outcomes?.[name];
      if (!o || !!o[field] === invert) return false; // o falsy => model didn't attempt
      if (this.isPuzzles) {
        const rt = r.puzzle?.rating;
        if (this.ratingMin != null && !(rt >= this.ratingMin)) return false;
        if (this.ratingMax != null && !(rt <= this.ratingMax)) return false;
      }
      return true;
    });
  },
  get row() {
    return this.viewRows[this.i] || null;
  },
  get total() {
    return this.viewRows.length;
  },
  get currentId() {
    return this.row?.position_id ?? null;
  },
  // Human-readable description of the active subset.
  get scopeLabel() {
    if (!this.scope) return "";
    return SCOPES[this.scope.metric].label[this.scope.invert ? 1 : 0];
  },
  get complementLabel() {
    if (!this.scope) return "";
    return "show " + SCOPES[this.scope.metric].toggle[this.scope.invert ? 0 : 1];
  },

  // --- engine annotation blocks (inline on the row) ---
  get maia() {
    return this.row?.maia || {moves: []};
  },
  get lc0() {
    return this.row?.lc0 || {moves: []};
  },
  get sf10() {
    return this.row?.sf10 || {moves: []};
  },
  get sf5() {
    return this.row?.sf5 || {moves: []};
  },
  get sf3() {
    return this.row?.sf3 || {moves: []};
  },
  get sf() {
    return this.row?.sf || {};
  },
  get sfPos() {
    return this.sf.eval || null;
  },
  get sfTop() {
    return this.sf.top || [];
  },
  get puzzle() {
    return this.row?.puzzle || null;
  },

  // --- model generations on the current position ---
  get browserModels() {
    return this.row ? Object.keys(this.row.generations || {}) : [];
  },
  get gen() {
    return this.row?.generations?.[this.browserModel] || null;
  },
  // The prompt is only carried for runs whose prompt was composed per position, so an empty
  // string is also the signal that there is no Prompt tab worth showing.
  get genPrompt() {
    return this.gen?.prompt || "";
  },
  get genIsTool() {
    return this.gen?.playout_mode === "tool";
  },
  // What the model actually called. Worth surfacing next to the prompt because the prompt
  // tells it to call both every time, and an answer that never asked reads exactly like one
  // that asked and agreed.
  get genToolCalls() {
    return (this.gen?.meta?.tool_calls || []).map((t) => t.name);
  },
  // The calls in the order they were made, plus a row for each required tool that was never
  // called. Two shapes in one list because the two kinds of tool fail differently: the engine
  // pair is meant to be called exactly once each, so its absence is the finding and has to
  // occupy a row; the checking pair is called as often as a position needs, so there the
  // calls *are* the record — collapsing them to one row per name (which is what this did
  // before) would show six verifications as one and hide the arguments, which are the
  // interesting part.
  //
  // `response` is undefined for runs made before the trace was recorded, which is why "not
  // called" and "no response recorded" are shown as different things.
  get genToolTrace() {
    if (!this.genIsTool) return [];
    const made = this.gen?.meta?.tool_calls || [];
    const rows = made.map((call, i) => ({
      key: `${i}:${call.name}`,
      name: call.name,
      called: true,
      args: this.toolArgs(call.args),
      verdict: this.toolVerdict(call),
      drifted: this.toolDrifted(call),
      response: "response" in call ? String(call.response ?? "") : null,
    }));
    const missing = this.requiredTools
      .filter((name) => !made.some((t) => t.name === name))
      .map((name) => ({key: `x:${name}`, name, called: false, args: "", verdict: "", response: null}));
    return [...rows, ...missing];
  },
  // The position as a sequence of rounds rather than a flat list of calls. `meta.rounds`
  // records what the model wrote and what it spent on each one, which is what makes "did the
  // extra rounds cost anything?" answerable by eye: a round generating thousands of tokens
  // beside neighbours generating hundreds is the shape of a position going wrong, and it is
  // invisible in a position total. `CPugnPNA_63` ran eleven rounds at 117-456 generated tokens
  // and then one at 7,938 — one row in this view, nothing at all in the summary.
  //
  // Runs made before `meta.rounds` existed have none and fall back to the flat trace.
  get genRounds() {
    if (!this.genIsTool) return [];
    return (this.gen?.meta?.rounds || []).map((r) => ({
      key: `r${r.round}`,
      round: r.round,
      secs: r.secs,
      input: r.input,
      generated: r.generated,
      // Flagged rather than hidden. The threshold is a reading aid, not a rule the harness
      // enforces — `config.MAX_TOKENS_PER_POSITION` bounds the position, not one round.
      heavy: (r.generated || 0) >= HEAVY_ROUND,
      thoughts: String(r.thoughts ?? ""),
      text: String(r.text ?? ""),
      calls: (r.calls || []).map((call, i) => ({
        key: `r${r.round}:${i}`,
        name: call.name,
        args: this.toolArgs(call.args),
        verdict: this.toolVerdict(call),
        drifted: this.toolDrifted(call),
        response: "response" in call ? String(call.response ?? "") : null,
      })),
    }));
  },
  // Required tools the model never called, as their own rows. Kept separate from the rounds
  // because an absence belongs to the position, not to any one round.
  get genMissingTools() {
    if (!this.genIsTool) return [];
    const made = this.gen?.meta?.tool_calls || [];
    return this.requiredTools
      .filter((name) => !made.some((t) => t.name === name))
      .map((name) => ({key: `x:${name}`, name}));
  },
  // The arguments as one line. The move sequence is the whole point of a checking call —
  // whether the model asked about the board in front of it or one four plies out is the
  // question this pane exists to answer — so it is not hidden behind an expander.
  toolArgs(args) {
    if (!args) return "";
    return Object.entries(args)
      .filter(([, v]) => v !== "" && v !== null && v !== undefined)
      .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
      .join(" ");
  },
  // The verdict token verify.py opens its replies with, read the way evaluate._verdict reads
  // it: line by line, and FEN-MISMATCH skipped rather than returned. A drifted reply carries
  // the mismatch on the line *above* its real verdict, so taking the first token found made
  // every drifted call read as having no verdict at all — a refutation the metrics counted and
  // the trace did not show. `toolDrifted` is the separate axis it belongs on.
  toolVerdict(call) {
    if (call.failed) return "failed";
    for (const line of String(call.response ?? "").split("\n")) {
      for (const token of ["CONFIRMED", "REFUTED", "ERROR"]) {
        if (line.startsWith(token)) return token.toLowerCase();
      }
    }
    return "";
  },
  toolDrifted(call) {
    return String(call.response ?? "").startsWith("FEN-MISMATCH");
  },
  get candidates() {
    return this.gen?.candidates || [];
  },
  get candUcis() {
    return new Set(this.candidates.map((c) => c.move_uci).filter(Boolean));
  },
  // maia/lc0 moves the selected model did NOT propose, merged by uci so each shows which
  // engine(s) suggested it — makes per-position engine disagreement obvious.
  get engineExtras() {
    const set = this.candUcis;
    const by = new Map();
    for (const [eng, block] of [["maia", this.maia], ["lc0", this.lc0], ["sf10", this.sf10], ["sf5", this.sf5], ["sf3", this.sf3]]) {
      for (const m of block.moves || []) {
        if (set.has(m.uci)) continue;
        const e = by.get(m.uci) || {uci: m.uci, san: m.san};
        e[eng] = m;
        by.set(m.uci, e);
      }
    }
    return [...by.values()];
  },
  get thoughtSummary() {
    return this.gen?.meta?.thought_summary || "";
  },
  get thinkingTokens() {
    return this.gen?.meta?.thinking_tokens ?? null;
  },
  // Puzzles carry a prebuilt analysis URL with the whole solution line loaded (steppable on
  // the board); game positions just open the FEN.
  lichessFor(row) {
    if (!row) return "#";
    return row.lichess_line_url || "https://lichess.org/analysis/" + row.fen.replaceAll(" ", "_");
  },
  get lichessUrl() {
    return this.lichessFor(this.row);
  },
  get metaEntries() {
    if (!this.row) return [];
    return Object.entries(this.row).filter(([, v]) => v === null || typeof v !== "object");
  },

  // Whether a model solved the current puzzle — the same flag the metrics/filter use.
  solvedBy(alias) {
    return this.row?.outcomes?.[alias]?.solved ?? null;
  },
  engMoveFor(uci, eng) {
    return (this[eng].moves || []).find((m) => m.uci === uci) || null;
  },

  async init() {
    const s = await (await fetch("/api/sources")).json();
    this.promptTemplate = s.prompt_template;
    this.toolNames = s.tool_names || [];
    this.requiredTools = s.required_tools || [];
    this.counts = {puzzles: s.n_puzzles, positions: s.n_positions};
    window.addEventListener("keydown", (e) => {
      // Typing a FEN into a box is not navigating a board. Optional call because the target
      // of a keydown is not always an element — on `document` there is no `matches`.
      if (e.target?.matches?.("input, textarea, select")) return;
      if (this.page === "analysis") {
        const walk = {
          ArrowLeft: () => this.anBack(),
          ArrowRight: () => this.anForward(),
          ArrowUp: () => this.anSibling(-1),
          ArrowDown: () => this.anSibling(1),
          Home: () => this.anGoStart(),
          End: () => this.anGoEnd(),
          f: () => this.anFlipBoard(),
          F: () => this.anFlipBoard(),
        }[e.key];
        if (walk && this.anRoot) {
          e.preventDefault(); // else Up/Down scroll the page out from under the board
          walk();
        }
        return;
      }
      if (this.mode !== "browse") return;
      if (e.key === "ArrowLeft") this.go(-1);
      if (e.key === "ArrowRight") this.go(1);
    });
    await this.setView("puzzles");
  },

  async setView(v) {
    this.view = v;
    this.mode = "table";
    this.scope = null;
    this.i = 0;
    this.ratingMin = this.ratingMax = null;
    this.metrics = null; // hide the (stale) table until the new payload arrives
    this.rows = [];
    this.resetPlayout();
    const [metrics, positions] = await Promise.all([
      (await fetch(`/api/metrics?type=${v}`)).json(),
      (await fetch(`/api/positions?type=${v}`)).json(),
    ]);
    this.metrics = metrics;
    this.rows = positions.rows;
    if (v === "puzzles") {
      const names = this.scatterModels;
      if (!names.includes(this.scatterModel)) this.scatterModel = names[0] || "";
    }
  },

  // Clicking a metric number opens browse scoped to that subset.
  openScope(m, metric) {
    if (!m || m.est) return; // estimated/reference rows have no positions to browse
    this.scope = {name: m.name, kind: m.kind, metric, invert: false};
    this.mode = "browse";
    this.i = 0;
    // Set the model after the row's <option>s render, else the <select> desyncs to its
    // first option even though x-model holds the right value.
    const target = m.kind === "llm" ? m.name : "";
    this.resetPlayout();
    this.$nextTick(() => {
      if (target) this.browserModel = target;
      this.ensureModel();
      this.syncBoard();
    });
  },
  toggleScope() {
    if (!this.scope) return;
    this.scope.invert = !this.scope.invert;
    this.i = 0;
    this.resetPlayout();
    this.ensureModel();
    this.syncBoard();
  },
  backToMetrics() {
    this.mode = "table";
    this.scope = null;
  },
  // Re-clamp to the rating-filtered view and resync the board.
  onRating() {
    this.i = 0;
    this.resetPlayout();
    this.ensureModel();
    this.syncBoard();
  },

  // Keep the selected browser model valid for the current row.
  ensureModel() {
    const models = this.browserModels;
    if (!models.includes(this.browserModel)) this.browserModel = models[0] || "";
    // The Prompt tab only exists for models that stored one, so selecting a model without
    // it — or stepping to a position that model never ran — would otherwise leave the panel
    // on a tab whose button has just disappeared, showing nothing.
    if (this.panelTab === "prompt" && !this.genPrompt) this.panelTab = "model";
  },

  // Construct the board lazily on first use. It lives in an x-show="browse" container, so
  // building it during init() (mode "table" → container display:none) measures a 0×0
  // element and cm-chessboard can render at the wrong size until a resize. By first-browse
  // the container is visible, so the initial layout is correct.
  // The board for the page currently on screen, built on first use. Both live in containers
  // that start hidden, and cm-chessboard measures a 0x0 element if built while hidden — so
  // construction waits until the page that owns it is visible.
  mountBoard() {
    const opts = {
      position: START_FEN,
      assetsUrl: CDN + "/assets/",
      style: {pieces: {file: "pieces/staunty.svg"}, borderType: BORDER_TYPE.frame},
    };
    if (this.page === "fen") {
      if (!fenBoard && this.$refs.fenBoard) fenBoard = new Chessboard(this.$refs.fenBoard, opts);
      return fenBoard;
    }
    if (!board && this.$refs.board) board = new Chessboard(this.$refs.board, opts);
    return board;
  },

  syncBoard() {
    const base = this.playoutBase;
    if (!base) return;
    const b = this.mountBoard();
    if (!b) return;
    if (this.page !== "fen") this.ensureModel();
    // A pasted position carries its own side to move; otherwise the row's.
    const black = this.page === "fen"
      ? base.split(" ")[1] === "b"
      : this.row?.side_to_move === "black";
    b.setOrientation(black ? COLOR.black : COLOR.white, false);
    // A ply of a played-out line wins over the base position when one is selected; the
    // orientation stays the base's, so stepping a line never flips the board.
    b.setPosition(this.playoutFen || base, false);
  },

  // --- quiet-line playout ---
  // The position the tab is about: a pasted FEN when there is one, otherwise the browsed row.
  get playoutBase() {
    // The FEN page is only ever about what was pasted into it; the browse tab is only ever
    // about the row. Keeping them separate means switching pages cannot show one position's
    // line against the other's board.
    return this.page === "fen" ? this.importedFen || "" : this.row?.fen || "";
  },
  // Stamp the shared #playout-panel into a host. Alpine has no template include and does
  // not initialise x-html content, so the markup is defined once and cloned; Alpine's
  // MutationObserver initialises the directives in the clone. Guarded against running
  // twice, since x-init fires again if a host is re-created.
  mountPlayout(host) {
    const tpl = document.getElementById("playout-panel");
    if (!tpl || host.childElementCount) return;
    host.appendChild(tpl.content.cloneNode(true));
  },
  // The line as a pasteable PGN. Kept beside the lichess link rather than replacing it:
  // the link is one click, the clipboard is what you want for a board that is already open.
  async copyLinePgn() {
    if (!this.playout?.lichess_pgn) return;
    await this._copy(this.playout.lichess_pgn, "linePgnLabel", "copy pgn");
  },

  // --- analysis board ---------------------------------------------------------
  // The session the board is currently showing. The Explanation tab falls back to the pasted
  // game until an answer has built it one, so the board is never blank behind a tab that has
  // nothing in it yet.
  get anSess() {
    const on = this.anTab === "explain" && this.anSessions.explain.root ? "explain" : "board";
    return this.anSessions[on];
  },
  // The tree and the cursor, read and written through the active session. Getter/setter pairs
  // rather than two sets of names because every function below — navigation, move input,
  // promote, delete, the PGN writer — is the same code whichever board you are on, and the
  // alternative is that code twice with a flag threaded through it.
  get anRoot() {
    return this.anSess.root;
  },
  set anRoot(v) {
    this.anSess.root = v;
  },
  get anPath() {
    return this.anSess.path;
  },
  set anPath(v) {
    this.anSess.path = v;
  },
  get anHeaders() {
    return this.anSess.headers;
  },
  set anHeaders(v) {
    this.anSess.headers = v;
  },
  // The node the board is showing, addressed by `anPath` — a list of child indices from the
  // root. A path rather than a node reference because Alpine proxies its data: a reference
  // held outside the tree is a *different* object from the one the renderer walks, and
  // mutating it would update nothing.
  anNodeAt(path) {
    let node = this.anRoot;
    for (const i of path) {
      node = node?.children?.[i];
      if (!node) return null;
    }
    return node;
  },
  get anNode() {
    return this.anNodeAt(this.anPath);
  },
  get anFen() {
    return this.anNode?.fen || this.anRoot?.fen || "";
  },
  get anKey() {
    return this.anPath.join("-") || "0";
  },
  get anLines() {
    return this.anRoot ? displayLines(this.anRoot) : [];
  },
  get anHeaderLine() {
    const h = this.anHeaders;
    const players = [h.White, h.Black].filter(Boolean).join(" – ");
    return [players, h.Result, h.Event, h.Date].filter(Boolean).join(" · ");
  },
  get anLichessUrl() {
    return this.anFen ? "https://lichess.org/analysis/" + this.anFen.replaceAll(" ", "_") : "";
  },

  // --- the eval bar and the engine's lines ---
  // White's share of the bar. The win chance rather than the eval so the bar behaves like
  // every other one: a curve that saturates, not a number that runs off the end of the board.
  get anWhitePct() {
    const w = this.anEval?.win;
    return w === null || w === undefined ? 50 : Math.max(2, Math.min(98, w));
  },
  // What the bar reads. Mate counts down in moves; everything else is pawns, and always
  // from White's side, which is the one convention every analysis board shares.
  get anEvalText() {
    const e = this.anEval?.eval;
    if (!e || this.anEvalLoading && !this.anEval) return "…";
    if (e.mate !== null && e.mate !== undefined) return (e.mate > 0 ? "#" : "#-") + Math.abs(e.mate);
    return this.fmtEval(e);
  },
  get anGameOver() {
    return Boolean(this.anEval && !this.anEval.lines.length);
  },
  // A line's moves, numbered the way the move list numbers them: the first carries its
  // number whichever side it is, the rest only when White is to play.
  anPvLabel(line, i) {
    const fen = this.anFen.split(" ");
    const white = fen[1] !== "b";
    const start = Number(fen[5] || 1);
    const ply = (white ? 0 : 1) + i;
    const num = start + Math.floor(ply / 2);
    const isWhite = ply % 2 === 0;
    return (isWhite ? `${num}. ` : i === 0 ? `${num}... ` : "") + line.pv[i].san;
  },
  // Ask Stockfish about the position on the board. Debounced because holding an arrow key
  // walks a line faster than a depth-18 search finishes, and every position it passes
  // through would otherwise be a search nothing will read; cached because stepping back up a
  // line revisits every position it just came down.
  anRunEval() {
    const fen = this.anFen;
    if (!fen) return;
    const key = `${fen}|${this.anDepth}|${this.anMultipv}`;
    if (anEvalCache.has(key)) {
      this.anEval = anEvalCache.get(key);
      this.anEvalLoading = false;
      this.anEvalError = "";
      return;
    }
    this.anEvalLoading = true;
    clearTimeout(this._anEvalTimer);
    this._anEvalTimer = setTimeout(async () => {
      const q = new URLSearchParams({fen, depth: this.anDepth, multipv: this.anMultipv});
      try {
        const res = await fetch(`/api/analysis/eval?${q}`);
        const data = res.ok ? await res.json() : {error: await res.text()};
        if (fen !== this.anFen) return; // a later position owns the pane now
        if (data.error) {
          this.anEvalError = data.error;
          this.anEval = null;
        } else {
          if (anEvalCache.size >= AN_EVAL_CACHE_MAX) anEvalCache.clear();
          anEvalCache.set(key, data);
          this.anEval = data;
          this.anEvalError = "";
        }
      } catch (e) {
        if (fen === this.anFen) this.anEvalError = String(e);
      } finally {
        if (fen === this.anFen) this.anEvalLoading = false;
      }
    }, AN_EVAL_DEBOUNCE_MS);
  },

  // --- loading a paste ---
  async anLoad(text) {
    const body = (text ?? this.anInput).trim();
    if (!body) return;
    this.anError = "";
    try {
      const res = await fetch("/api/analysis/import", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({text: body}),
      });
      if (!res.ok) throw new Error(await res.text());
      this.anSetGame(await res.json());
    } catch (e) {
      this.anError = String(e.message || e);
    }
  },
  anSetGame(got) {
    // Always the pasted-game session, whatever tab you were on — the paste box belongs to it.
    this.anTab = "board";
    this.anRoot = {fen: got.fen, children: got.moves || []};
    this.anHeaders = got.headers || {};
    this.anPath = [];
    this.anOrientation = got.fen.split(" ")[1] === "b" ? "black" : "white";
    // Not a failure — the tree below is what was readable — but the line it stopped on is
    // the difference between a game that ended and a game that was cut, so it is said.
    this.anError = got.errors?.length
      ? `${got.errors.length} move(s) could not be read; the game stops there — ${got.errors[0]}`
      : "";
    this.anEval = null;
    this.anEvalError = "";
    // A pasted game is nearly always opened to be read from where it *ended*, not from the
    // first move; a pasted position has no end and stays where it is.
    this.$nextTick(() => {
      this.anMount();
      if (got.moves?.length) this.anGoEnd();
      else this.anAfterMove();
    });
  },
  anStart() {
    this.anSetGame({fen: START_FEN, headers: {}, moves: []});
  },
  // Clears both boards and the answers with them: the Explanation session is rooted in a
  // position from the game being cleared, so leaving it behind would be a board about a game
  // that is no longer open.
  anClear() {
    this.anTab = "board";
    this.anSessions.board = {root: null, path: [], headers: {}};
    this.anSessions.explain = {root: null, path: [], headers: {}};
    this.anExplains = {}; // the traces go with them — they are kept on the answers
    this.anEval = null;
    this.anInput = "";
    this.anError = "";
    this.anEvalError = "";
  },

  // --- the board itself ---
  // Built on first sight of the page, not at init: it lives in an x-show container, and
  // cm-chessboard measures a 0x0 element if it is constructed while that is hidden.
  anMount() {
    if (anBoard || !this.$refs.anBoard) return anBoard;
    anBoard = new Chessboard(this.$refs.anBoard, {
      position: this.anFen || START_FEN,
      assetsUrl: CDN + "/assets/",
      style: {pieces: {file: "pieces/staunty.svg"}, borderType: BORDER_TYPE.frame},
      extensions: [
        {class: Markers, props: {autoMarkers: MARKER_TYPE.frame}},
        {class: PromotionDialog},
      ],
    });
    anBoard.enableMoveInput((event) => this.anMoveInput(event));
    this.anSync();
    return anBoard;
  },
  anSync() {
    if (!anBoard) return;
    // Compared against the board's own orientation, not a copy of the intent kept here: this
    // is what makes the check self-healing rather than one more thing that can drift.
    const want = this.anOrientation === "black" ? COLOR.black : COLOR.white;
    if (anBoard.getOrientation() !== want) turnBoard(want);
    anBoard.setPosition(this.anFen, true);
    // The move that got here, framed on both squares. Removed first because the marker is
    // per-square and the previous move's would otherwise accumulate down the line.
    anBoard.removeMarkers(MARKER_TYPE.framePrimary);
    const uci = this.anNode?.uci;
    if (uci) {
      anBoard.addMarker(MARKER_TYPE.framePrimary, uci.slice(0, 2));
      anBoard.addMarker(MARKER_TYPE.framePrimary, uci.slice(2, 4));
    }
  },
  anFlipBoard() {
    this.anOrientation = this.anOrientation === "black" ? "white" : "black";
    turnBoard(this.anOrientation === "black" ? COLOR.black : COLOR.white);
  },
  // Switch which session the board is showing. The other one is not saved or restored — it
  // was never touched — which is the whole point of there being two: the pasted game is
  // exactly where you left it, mid-variation and all.
  anSetTab(tab) {
    if (this.anTab === tab) return;
    this.anTab = tab;
    this.anAfterMove();
  },
  // Everything that has to happen once the position on the board has changed, whatever
  // changed it — a click in the move list, an arrow key, a piece dropped, an engine line.
  anAfterMove() {
    this.anSync();
    this.anRunEval();
  },

  // Dragging a piece. `moveInputStarted` decides whether the square may be picked up at all
  // and dots its legal destinations; `validateMoveInput` is where the move becomes a node.
  anMoveInput(event) {
    if (event.type === INPUT_EVENT_TYPE.moveInputStarted) {
      const moves = new Chess(this.anFen).moves({square: event.square, verbose: true});
      anBoard.addLegalMovesMarkers(moves);
      return moves.length > 0;
    }
    if (event.type === INPUT_EVENT_TYPE.moveInputFinished) {
      anBoard.removeLegalMovesMarkers();
      return true;
    }
    if (event.type !== INPUT_EVENT_TYPE.validateMoveInput) return true;
    const legal = new Chess(this.anFen)
      .moves({square: event.squareFrom, verbose: true})
      .filter((m) => m.to === event.squareTo);
    if (!legal.length) return false;
    if (legal.some((m) => m.promotion)) {
      // The board completes the move (a pawn on the last rank) and then asks what it became.
      // Cancelling leaves that pawn showing, so the cancel path resyncs rather than trusting it.
      anBoard.showPromotionDialog(event.squareTo, this.anFen.split(" ")[1] === "b" ? COLOR.black : COLOR.white,
        (result) => {
          if (result?.type === PROMOTION_DIALOG_RESULT_TYPE.pieceSelected) {
            this.anPlay(event.squareFrom + event.squareTo + result.piece.slice(-1));
          }
          this.anAfterMove();
        });
      return true;
    }
    this.anPlay(event.squareFrom + event.squareTo);
    this.anAfterMove();
    return true;
  },

  // Add one move under the current node and move onto it. A move that is already a child is
  // *followed*, not duplicated — playing down a line you have already been down is how you
  // get back to it, and it must not fork the tree every time. Anything else becomes a new
  // variation, which is the whole reason the tree is a tree.
  anPlay(uci) {
    const game = new Chess(this.anFen);
    const number = game.moveNumber();
    const white = game.turn() === "w";
    let move;
    try {
      move = game.move({from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci.slice(4) || undefined});
    } catch {
      return false; // an illegal move is a mis-drop, not an error worth showing
    }
    if (!move) return false;
    const full = move.from + move.to + (move.promotion || "");
    const node = this.anNode || this.anRoot;
    if (!node.children) node.children = [];
    let at = node.children.findIndex((k) => k.uci === full);
    if (at < 0) {
      node.children.push({
        san: move.san, uci: full, fen: game.fen(), number, white,
        comment: "", nags: [], children: [],
      });
      at = node.children.length - 1;
    }
    this.anPath = [...this.anPath, at];
    return true;
  },
  // Play an engine line onto the board, up to and including the move clicked. Clicking the
  // third move of a PV means "show me that", which is only a position once the two before it
  // have been played.
  anPlayPv(line, upto) {
    for (let i = 0; i <= upto; i++) {
      if (!this.anPlay(line.pv[i].uci)) break;
    }
    this.anAfterMove();
  },

  // --- walking the tree ---
  // A path that does not resolve is refused rather than stored. Everything downstream reads
  // the tree *through* `anPath` — the board, the engine, promote and delete — so a path
  // pointing at nothing is not a stale cursor, it is `parent.children[at]` coming back
  // undefined and being written back into the tree.
  anGoto(path) {
    if (path.length && !this.anNodeAt(path)) return;
    this.anPath = [...path];
    this.anAfterMove();
  },
  anBack() {
    if (!this.anPath.length) return;
    this.anPath = this.anPath.slice(0, -1);
    this.anAfterMove();
  },
  anForward() {
    const kids = (this.anNode || this.anRoot)?.children || [];
    if (!kids.length) return;
    this.anPath = [...this.anPath, 0];
    this.anAfterMove();
  },
  anGoStart() {
    this.anPath = [];
    this.anAfterMove();
  },
  // Down the mainline from wherever you are — following child 0 each time, which inside a
  // variation means the end of *that* variation rather than of the game.
  anGoEnd() {
    const path = [...this.anPath];
    let node = this.anNodeAt(path) || this.anRoot;
    while (node?.children?.length) {
      path.push(0);
      node = node.children[0];
    }
    this.anGoto(path);
  },
  // Between the variations that answer the same move. The alternative to a move is a sibling
  // of it, so this is the one navigation the arrows left and right cannot express.
  anSibling(delta) {
    if (!this.anPath.length) return;
    const parent = this.anNodeAt(this.anPath.slice(0, -1)) || this.anRoot;
    const kids = parent?.children || [];
    const at = this.anPath[this.anPath.length - 1] + delta;
    if (at < 0 || at >= kids.length) return;
    this.anGoto([...this.anPath.slice(0, -1), at]);
  },
  // Cut the current move and everything under it. The only way back out of a variation you
  // opened by mis-dropping a piece, so it is a button rather than a menu item.
  //
  // Both of these replace the child list in one assignment rather than splicing it in place.
  // Alpine renders on mutation, and a splice-then-unshift is observable halfway through: the
  // move list would be walked against a list with a hole in it, which is a crash, not a
  // flicker.
  anDelete() {
    if (!this.anPath.length || !this.anNode) return;
    const at = this.anPath[this.anPath.length - 1];
    const parent = this.anNodeAt(this.anPath.slice(0, -1)) || this.anRoot;
    parent.children = parent.children.filter((_, i) => i !== at);
    this.anPath = this.anPath.slice(0, -1);
    this.anAfterMove();
  },
  // Make the current variation the mainline at its branching point: the move moves to the
  // front of its siblings, which is what "promote" means everywhere else.
  anPromote() {
    if (!this.anPath.length || !this.anNode) return;
    const at = this.anPath[this.anPath.length - 1];
    if (at === 0) return;
    const parent = this.anNodeAt(this.anPath.slice(0, -1)) || this.anRoot;
    const kids = parent.children;
    parent.children = [kids[at], ...kids.filter((_, i) => i !== at)];
    this.anPath = [...this.anPath.slice(0, -1), 0];
    this.anAfterMove();
  },

  async anCopyFen() {
    await this._copy(this.anFen, "anFenLabel", "copy FEN");
  },
  // The tree as it stands, headers and all — a game built up by hand leaves the way a pasted
  // one arrived. The FEN tag goes on whenever the root is not the standard start, without
  // which the movetext would be read against the wrong position.
  get anPgn() {
    if (!this.anRoot) return "";
    const tags = Object.entries(this.anHeaders).map(([k, v]) => `[${k} "${v}"]`);
    if (this.anRoot.fen !== START_FEN) {
      tags.push('[SetUp "1"]', `[FEN "${this.anRoot.fen}"]`);
    }
    return (tags.length ? tags.join("\n") + "\n\n" : "") + pgnMovetext(this.anRoot);
  },
  async anCopyPgn() {
    await this._copy(this.anPgn, "anPgnLabel", "copy PGN");
  },

  // --- the Explain button ---
  async loadAnalysis() {
    if (this.anModels.length) return; // the catalog is static
    const s = await (await fetch("/api/analysis")).json();
    this.anModels = s.models;
    this.anMode = s.mode;
    this.anThinkingBudget = s.thinking_budget;
    this.anDepth = s.depth;
    this.anMultipv = s.multipv;
    this.anModel = s.models.includes(s.default_model) ? s.default_model : s.models[0] || "";
  },
  // What the button will run, said plainly. These are not settings — there is no route that
  // accepts either back — but a button that spends money should not be silent about the terms
  // it spends it on.
  get anRunLabel() {
    if (!this.anMode) return "";
    return `${this.anMode} arm · ${this.anThinkingBudget.toLocaleString()} thinking tokens`;
  },
  // The answer for the position on the board, if it has one. Keyed by fen rather than held
  // in one slot so that walking away from a position and back does not lose what was paid for.
  get anAnswer() {
    return this.anExplains[this.anFen] || null;
  },
  // Run the current prompt and the current tools on the position on the board. This is the
  // one button in the viewer that spends money, so it never fires on navigation.
  //
  // The answer arrives as a stream of NDJSON events rather than one response, because the
  // position is a dozen sequential round-trips over ~40 s: `start` carries the line and the
  // prompt before the model has been called at all, each `round` carries the calls made so
  // far, and `done` carries the answer. Read line by line off the body reader — the events
  // are small and the boundary is a newline, so there is nothing here worth a library.
  async explain() {
    const fen = this.anFen;
    if (!fen || this.anExplaining) return;
    this.anExplaining = true;
    this.anTab = "explain";
    // A re-run replaces the trace rather than appending to it — the old rounds were about a
    // different call, even though they were about the same position.
    this.anExplains[fen] = {};
    // Rooted at the position being explained, and empty until the line arrives: switching to
    // the tab mid-answer should show that board, not the game behind it.
    this.anSessions.explain = {root: {fen, children: []}, path: [], headers: {}};
    try {
      const res = await fetch("/api/analysis/explain", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({fen, model: this.anModel}),
      });
      if (!res.ok) throw new Error(await res.text());
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const {value, done} = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), {stream: !done});
        const lines = buffer.split("\n");
        buffer = lines.pop(); // the tail is a partial line until the next chunk
        for (const line of lines) {
          if (line.trim()) this.anEvent(fen, JSON.parse(line));
        }
        if (done) break;
      }
    } catch (e) {
      this.anExplains[fen] = {...(this.anExplains[fen] || {}), error: String(e.message || e)};
    } finally {
      this.anExplaining = false;
    }
  },
  // One event off the stream, folded into the answer for `fen`. Keyed by fen throughout, so
  // an answer that lands after you have walked on still goes where it belongs.
  anEvent(fen, ev) {
    const at = (this.anExplains[fen] = this.anExplains[fen] || {});
    if (ev.event === "start") {
      Object.assign(at, {fen, prompt_sent: ev.prompt_sent, playout: ev.playout,
                         character: ev.character});
      // The line becomes the Explanation tab's board as soon as it exists — before the model
      // has said anything about it, which is the part worth reading while you wait.
      this.anSeedExplain(fen, ev.playout);
    } else if (ev.event === "round") {
      // `calls` is cumulative (see inference.OnRound), so this round's own are the tail past
      // everything already attributed. Cumulative is the right thing on the wire — a consumer
      // that misses an event is not left with a hole — and the delta is the right thing to
      // show, because a call belongs to the round that made it.
      const rounds = at.rounds || [];
      const seen = rounds.reduce((n, r) => n + r.calls.length, 0);
      at.rounds = [...rounds, {
        n: ev.n,
        secs: ev.secs,
        thoughts: ev.thoughts || "",
        text: ev.text || "",
        calls: (ev.calls || []).slice(seen),
      }];
      // Follow the newest round. After the render, or it scrolls to where the pane was.
      this.$nextTick(() => {
        const pane = this.$refs.anTrace;
        if (pane) pane.scrollTop = pane.scrollHeight;
      });
    } else if (ev.event === "error") {
      at.error = ev.error;
    } else if (ev.event === "done") {
      Object.assign(at, {text: ev.text, meta: ev.meta, secs: ev.secs,
                         sections: sectionsOf(ev.text)});
    }
  },
  // Build the Explanation tab's board: the explained position, with the line the model was
  // given already played onto it. Through the same importer the paste box uses, so a fork
  // arrives as a variation rather than being flattened by a second walker written here.
  //
  // From here it is an ordinary analysis board — move a piece and you are in your own
  // variation of the model's line, and the game you pasted has not moved.
  // Both lines, when there are two. `get_best_moves` names a second move whenever one is
  // playable and `get_critical_line` hands over its line as well, so the board the answer is
  // read against has to carry both — the alternative merges in as a sibling of the first
  // move, which is exactly what it is.
  async anSeedExplain(fen, line) {
    const pgns = [line?.lichess_pgn, line?.second_lichess_pgn].filter(Boolean);
    if (!pgns.length) return;
    const root = {fen, children: []};
    for (const pgn of pgns) {
      try {
        const res = await fetch("/api/analysis/import", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({text: pgn}),
        });
        if (!res.ok) continue;
        const got = await res.json();
        if (got.fen !== fen) continue; // a line for some other position is not this board's
        this.anMerge(root, got.moves || []);
      } catch {
        // A line that could not be seeded leaves the other one, and at worst an empty board
        // at the right position — still the position the explanation is about. Not a banner.
      }
    }
    if (!root.children.length) return;
    this.anSessions.explain = {root, path: [], headers: {}};
    if (this.anTab === "explain") this.anAfterMove();
  },
  // Graft a subtree onto a node, following moves that are already there instead of
  // duplicating them — the same rule `anPlay` follows for a single move. The two lines share
  // their forks and rejoin constantly, so merging rather than appending is what keeps one
  // position one node.
  anMerge(node, moves) {
    for (const m of moves) {
      if (!node.children) node.children = [];
      let at = node.children.findIndex((k) => k.uci === m.uci);
      if (at < 0) {
        node.children.push({...m, children: []});
        at = node.children.length - 1;
      }
      this.anMerge(node.children[at], m.children || []);
    }
  },
  // Which ply of the explained line is on the board, so the line can be read against it.
  // Matched by fen rather than by index: the rows include the fork lines, and their moves are
  // variations in this tree rather than positions along one list.
  anAtLine(row) {
    return Boolean(row?.fen) && row.fen === this.anFen;
  },
  // Walk the Explanation board to a ply of the line. The line is already the tree, so this is
  // a lookup rather than a replay — and a row whose position is not in the tree (there is no
  // such row today) simply does not move the board.
  anGotoLine(row) {
    if (this.anTab !== "explain" || !row?.fen) return;
    const at = this.anFindFen(row.fen);
    if (at) this.anGoto(at);
  },
  // Cost/latency for one answer, as far as the provider reported it.
  anCost(r) {
    const t = r?.meta?.thinking_tokens;
    return r?.secs ? `${r.secs}s` + (t ? ` · ${t} thinking tokens` : "") : "";
  },
  // How the position reads, which is what decided the note in its prompt. `clear` and
  // `unknown` are the bands the note itself stays silent on, so they show as a dash.
  anCharLabel(r) {
    const c = r?.character;
    if (!c) return "";
    const choice = {forced: "one move", open: "several moves"}[c.choice] || "—";
    return `${c.calculation} · ${choice}`;
  },
  // The trace of the answer on the board: every round, in order, with the calls it made.
  // Present while the answer is being written and kept afterwards — it is the record of how
  // the answer was reached, and it is not reconstructible from the answer.
  get anTrace() {
    return this.anAnswer?.rounds || [];
  },
  anTraceFoot() {
    const rounds = this.anTrace;
    if (!rounds.length) return "";
    const calls = rounds.reduce((n, r) => n + r.calls.length, 0);
    return `${rounds.length} round(s) · ${calls} call(s) · ${rounds[rounds.length - 1].secs}s`;
  },
  // One call as `name(args)`. The arguments are the whole point of a checking call — whether
  // the model asked about the board in front of it or one four plies out — so they are not
  // hidden behind an expander.
  anCallLabel(call) {
    return `${call.name}(${this.toolArgs(call.args)})`;
  },
  anLineFoot(r) {
    const p = r?.playout;
    return p ? `${p.n_plies} plies · ${STOPPED[p.stopped] || p.stopped}` : "";
  },
  anSecondFoot(r) {
    const p = r?.playout;
    return p?.second_n_plies
      ? `${p.second_n_plies} plies · ${STOPPED[p.second_stopped] || p.second_stopped}`
      : "";
  },
  // The move a line opens with, for the heading over it. Read off the line rather than kept
  // beside it: the first ply *is* the move, and a second copy could disagree with it.
  anLineFirst(rows) {
    return (rows || []).find((p) => p.kind === "ply")?.san || "the best move";
  },
  // Nodes are matched by fen across the two libraries that write them — python-chess for an
  // imported line, chess.js for a move played here. They agree, including on the awkward
  // part: both write the en-passant square only when the capture is actually available. A
  // library that wrote it unconditionally would make half these lookups miss.
  anFindFen(fen) {
    let found = null;
    const walk = (node, path) => {
      if (node.fen === fen) {
        found = path;
        return true;
      }
      return (node.children || []).some((k, i) => walk(k, [...path, i]));
    };
    if (this.anRoot) walk(this.anRoot, []);
    return found;
  },

  async setPage(page, view) {
    this.page = page;
    this.resetPlayout();
    if (page === "analysis") {
      await this.loadAnalysis();
      // The board is built here, on the first visit, rather than at init: its container is
      // hidden until now and cm-chessboard would measure a 0x0 element.
      this.$nextTick(() => {
        if (this.anRoot) this.anMount();
      });
      return;
    }
    if (page === "fen") {
      this.panelTab = "playout";
      this.$nextTick(() => {
        // With nothing pasted there is no position to sync, and an absent board reads as a
        // broken page rather than an empty one — so show an empty board while it waits.
        const b = this.mountBoard();
        if (b && !this.playoutBase) b.setPosition(EMPTY_FEN, false);
        this.syncBoard();
      });
      return;
    }
    if (view) await this.setView(view);
    this.$nextTick(() => this.syncBoard());
  },
  // Fetch the quiet line. Every call is seconds of engine work server-side, so results are
  // held in `playoutCache` for the session; `fresh` drops this position's entry and pays
  // for the playout again.
  async runPlayout({fresh = false} = {}) {
    const base = this.playoutBase;
    if (!base) return;
    const key = `${base}|${this.playoutThreshold}|${this.playoutMaxPlies}`;
    this.playoutError = "";
    this.playoutAt = null;
    this.playoutLoading = true;
    try {
      if (fresh) playoutCache.delete(key);
      if (!playoutCache.has(key)) {
        if (playoutCache.size >= PLAYOUT_CACHE_MAX) playoutCache.clear();
        const q = new URLSearchParams({
          fen: base,
          threshold: this.playoutThreshold,
          max_plies: this.playoutMaxPlies,
        });
        playoutCache.set(key, fetch(`/api/playout?${q}`).then((r) => (r.ok ? r.json() : r.text().then((t) => ({error: t})))));
      }
      const data = await playoutCache.get(key);
      if (base !== this.playoutBase) return; // a later position owns the tab now
      if (data?.error) {
        this.playoutError = data.error;
        this.playout = null;
      } else {
        this.playout = data;
      }
    } catch (e) {
      playoutCache.delete(key); // a network failure must not be cached as a result
      this.playoutError = String(e);
    } finally {
      this.playoutLoading = false;
    }
  },
  // Drop the line when the position changes — it belongs to a fen, and leaving it up would
  // show the previous row's calculation next to this row's board.
  resetPlayout({keepImport = false} = {}) {
    this.playout = null;
    this.playoutAt = null;
    this.playoutLine = "main";
    this.playoutError = "";
    this.playoutLoading = false;
    if (!keepImport) {
      // A pasted position outlives neither a row change nor a view change: the board would
      // otherwise show an imported line next to a row it has nothing to do with.
      this.importedFen = null;
      this.importError = "";
    }
  },
  // --- paste a position ---
  // Anything with a legal FEN can be walked here, not just the browsed datasets. The server
  // validates it (400 on a bad one), so there is no second FEN parser in the frontend.
  async loadImport() {
    const fen = this.importFen.trim();
    if (!fen) return;
    this.importError = "";
    this.importedFen = fen;
    this.resetPlayout({keepImport: true});
    this.syncBoard();
    await this.runPlayout();
    if (this.playoutError) {          // not a FEN, or the engines are missing
      this.importError = this.playoutError;
      this.playoutError = "";
      this.importedFen = null;
      this.syncBoard();
    }
  },
  clearImport() {
    this.importFen = "";
    this.resetPlayout();
    this.syncBoard();
    // On the FEN page there is nothing left to play out once the paste is cleared.
    if (this.page === "fen") {
      const b = this.mountBoard();
      if (b) b.setPosition(EMPTY_FEN, false);
      return;
    }
    if (this.panelTab === "playout") this.runPlayout();
  },
  // The tree flattened to rows for rendering and for stepping. One list, because the tree is
  // shallow by construction — a main line, and under a fork the Stockfish reply it was worth
  // playing out — and a flat list is what both the table and the ← → buttons want.
  //   depth 0 = the line you and a human would actually play
  //   depth 1 = "Stockfish preferred X", the fork header (or a bare note when it was too
  //             close to be worth playing out)
  //   depth 2 = that Stockfish reply played out on its own
  // The fork currently being followed, or null for the main line. A branch is played from
  // the position after Stockfish's preferred move, so it *replaces* the main line from its
  // fork ply onward rather than sitting beside it.
  get activeFork() {
    if (this.playoutLine === "main" || !this.playout) return null;
    const [ply, idx] = this.playoutLine.slice(1).split(".").map(Number);
    const host = (this.playout.plies || []).find((p) => p.ply === ply);
    const alt = altsOf(host)[idx];
    return alt?.branched ? {ply, idx, alt} : null;
  },
  // One line's worth of rows, never the whole tree. Interleaving a branch into the main
  // line made both unreadable: the branch restarted its numbering at 1, and stepping walked
  // into and back out of it so the board jumped between two different games. So the table
  // shows exactly one line at a time — the main line with its forks marked, or, once a fork
  // is opened, the same prefix followed by that branch played out to its end.
  get playoutRows() {
    const tree = this.playout;
    if (!tree) return [];
    const fork = this.activeFork;
    const out = [];
    for (const p of tree.plies || []) {
      if (fork && p.ply === fork.ply) {
        // The alternative stands where the played move was, and carries its ply number.
        out.push({id: `a${fork.ply}.${fork.idx}`, kind: "alt", n: fork.ply, alt: fork.alt,
                  fen: fork.alt.fen_after, branch: true});
        for (const q of fork.alt.plies || []) {
          // Absolute numbering: the branch's own plies count from 1 off its own root, which
          // is the position after the alternative move at fork.ply.
          out.push({id: `a${fork.ply}.${fork.idx}-${q.ply}`, kind: "ply",
                    n: fork.ply + q.ply, p: q,
                    fen: q.fen_after, branch: true,
                    settled: fork.alt.stopped === "quiet" && q.ply === fork.alt.n_plies});
        }
        break;  // the branch is the continuation; the rest of the main line did not happen
      }
      out.push({id: `m${p.ply}`, kind: "ply", n: p.ply, p, fen: p.fen_after,
                settled: !fork && tree.stopped === "quiet" && p.ply === tree.n_plies});
      altsOf(p).forEach((alt, idx) => {
        out.push({id: `f${p.ply}.${idx}`, kind: "fork", n: p.ply, alt, forkPly: p.ply,
                  forkIdx: idx, open: fork?.ply === p.ply && fork?.idx === idx});
      });
    }
    return out;
  },
  // Rows the arrows visit: positions on the active line. A fork marker is a note about a
  // move that was not played, so stepping past it would put a position on the board that
  // this line never reached.
  get stepRows() {
    return this.playoutRows.filter((r) => r.kind !== "fork");
  },
  get forkRows() {
    return this.playoutRows.filter((r) => r.kind === "fork");
  },
  // Who chose the move. Your moves are always Stockfish's; an opponent move is either one
  // both engines picked or the human one, and that distinction is the whole point of the
  // tree — a move only maia played is a move best play would have avoided.
  agentLabel(p) {
    if (p.by === "you") return "you";
    return (p.agents || []).length > 1 ? "both" : "human";
  },
  // The position the selected row leads to; "root" is the start. Null when nothing is
  // selected, which is what makes syncBoard fall back to the row's own fen.
  get playoutFen() {
    if (!this.playoutAt) return null;
    if (this.playoutAt === "root") return this.playout?.fen || null;
    return this.playoutRows.find((r) => r.id === this.playoutAt)?.fen || null;
  },
  showPly(id) {
    // A fork marker is a door, not a position: clicking it opens that branch and lands on
    // the alternative move, which is where the two lines start to differ.
    const row = this.playoutRows.find((r) => r.id === id);
    if (row?.kind === "fork") {
      this.openFork(row.forkPly, row.forkIdx);
      return;
    }
    // Clicking the row already on the board puts the position back, so the selection is a
    // toggle rather than something you have to navigate out of.
    this.playoutAt = this.playoutAt === id ? null : id;
    this.syncBoard();
  },
  openFork(ply, idx = 0) {
    this.playoutLine = `a${ply}.${idx}`;
    this.playoutAt = `a${ply}`;
    this.syncBoard();
  },
  backToMainLine() {
    const at = this.activeFork?.ply ?? null;
    this.playoutLine = "main";
    // Land on the move the line actually played at the fork, so closing a branch leaves you
    // where you opened it instead of back at the start.
    this.playoutAt = at === null ? null : `m${at}`;
    this.syncBoard();
  },
  isAtPly(id) {
    return this.playoutAt === id;
  },
  // Step along the active line only. Arrows used to walk the flattened tree, which meant
  // they wandered into a branch and back out again and the board jumped between two
  // different games; a branch is only entered by clicking its fork. Deliberately on buttons
  // rather than the arrow keys: those move between positions in the browse view, and
  // silently repurposing them while a tab happens to be open would be worse.
  stepPly(d) {
    const rows = this.stepRows;
    if (!rows.length) return;
    const at = rows.findIndex((r) => r.id === this.playoutAt);
    const next = at === -1 ? (d > 0 ? 0 : rows.length - 1) : at + d;
    this.playoutAt = next < 0 ? "root" : rows[Math.min(next, rows.length - 1)].id;
    this.syncBoard();
  },
  get playoutAtLabel() {
    const where = this.activeFork
      ? `${this.activeFork.alt.by || "best play"}'s ${this.activeFork.alt.san} line`
      : "the main line";
    if (!this.playoutAt || this.playoutAt === "root") return `${where} · at the start position`;
    const row = this.playoutRows.find((r) => r.id === this.playoutAt);
    if (!row) return where;
    return `${where} · ply ${row.n}`;
  },
  // Why a divergence was recorded but not played out — "these two moves are near enough to
  // be the same" and "the ply budget ran out here" are opposite readings of the same row.
  unbranchedLabel(alt) {
    return UNBRANCHED[alt?.reason] || "not played out";
  },
  stoppedLabel(x) {
    return STOPPED[x?.stopped] || x?.stopped || "";
  },
  // The two numeric columns, in whichever units the toggle asks for: the win percentages
  // that define quietness, or the evals they were computed from. Same numbers either way —
  // the percentage is a fitted curve over the eval, not extra information.
  // A finished game has no eval on either side — nothing is being estimated, the result is
  // known — so in eval units both columns read the outcome rather than an empty cell.
  terminalMark(p) {
    return p?.terminal === "checkmate" ? "#" : p?.terminal === "draw" ? "½" : null;
  },
  staticCell(p) {
    if (this.playoutUnits === "eval") return this.terminalMark(p) || this.fmtPawns(p?.static_eval);
    return this.fmtPct(p?.static_win);
  },
  searchCell(p) {
    if (this.playoutUnits === "eval") return this.terminalMark(p) || this.fmtEval(p?.eval);
    return this.fmtPct(p?.search_win);
  },
  fmtPct(v) {
    return v === null || v === undefined ? "—" : `${v.toFixed(1)}%`;
  },
  fmtPawns(v) {
    return v === null || v === undefined ? "—" : (v > 0 ? "+" : "") + v.toFixed(2);
  },
  fmtGap(v) {
    return v === null || v === undefined ? "—" : v.toFixed(1);
  },

  selectTab(tab) {
    this.panelTab = tab;
    // Opening the tab starts the playout rather than making you press a button for it. It is
    // seconds of engine work, which is what the spinner is for, and `playoutCache` means
    // stepping back to a position you already opened costs nothing.
    if (tab === "playout" && !this.playout && !this.playoutLoading) this.runPlayout();
  },
  sfEval(uci) {
    return this.sf.moves?.[uci] || null;
  },
  fmtEval(e) {
    if (!e) return "—";
    if (e.mate !== null && e.mate !== undefined) return (e.mate > 0 ? "#" : "#-") + Math.abs(e.mate);
    if (e.cp === null || e.cp === undefined) return "—";
    const v = e.cp / 100;
    return (v > 0 ? "+" : "") + v.toFixed(2);
  },
  pct(x) {
    return x == null ? "—" : (x * 100).toFixed(0) + "%";
  },

  go(delta) {
    this.i = Math.max(0, Math.min(this.viewRows.length - 1, this.i + delta));
    this.resetPlayout();
    this.syncBoard();
    if (this.panelTab === "playout") this.runPlayout();
  },

  // Keyed off playoutBase, not the row, so these work on the FEN page too — there the
  // position is whatever was pasted, and there is no row at all.
  async copyPrompt() {
    const fen = this.playoutBase;
    if (!fen) return;
    await this._copy(this.promptTemplate.replaceAll("{fen}", fen), "copyLabel", "copy prompt");
  },
  async copyFen() {
    const fen = this.playoutBase;
    if (!fen) return;
    await this._copy(fen, "copyFenLabel", "copy FEN");
  },
  // Copy text and briefly flash the button label back to `original`.
  async _copy(text, labelKey, original) {
    await navigator.clipboard.writeText(text);
    this[labelKey] = "copied!";
    setTimeout(() => (this[labelKey] = original), 1200);
  },
}));

Alpine.start();
