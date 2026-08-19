import Alpine from "https://cdn.jsdelivr.net/npm/alpinejs@3.15.12/dist/module.esm.js";
import {Chessboard, COLOR, BORDER_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/Chessboard.js";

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

// Playground requests in flight at once. Each is a thinking-model call taking tens of
// seconds, so serially a 10-position run is minutes of watching one card; the cap is there
// because the far side is a rate-limited API, not because the browser cares.
const PG_CONCURRENCY = 3;

// One cm-chessboard per playground card, keyed by the card. Module scope for the same
// reason `board` and `fenBoard` are: the instances are imperative and Alpine's proxy breaks
// Map methods on the receiver check.
const pgBoards = new Map();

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
  page: "browse", // "browse" | "fen"  — the dataset browser, or an arbitrary pasted position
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

  // --- prompt playground ---
  // One prompt for the whole run; each result carries the exact text its request was sent
  // with, which is what the cards render. pgResults is created up front, one entry per
  // position, and filled in as the answers land — so the run's shape is visible immediately
  // and the cards do not reorder as they finish.
  pgDatasets: [],
  pgPuzzleDatasets: [],
  pgModels: [],
  pgModes: [],
  pgMode: "tool",
  pgThinkingLevels: [],
  pgThinking: "auto",
  pgSource: "dataset", // "dataset" | "fen"
  pgPick: "first",     // "first" | "random" — random resamples on every run
  pgFen: "",
  pgDataset: "",
  pgModel: "",
  pgLimit: 5,
  pgResults: [],
  pgRunning: false,
  pgCancel: false,
  pgStatus: "",
  pgRanDataset: "",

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
  // --- prompt playground ---
  // Whether the run's dataset is a puzzle set, which is the difference between the expected
  // move being a solution and it being what a human happened to play.
  get isPuzzleRun() {
    return this.pgPuzzleDatasets.includes(this.pgRanDataset);
  },
  // Cost/latency for one card, as far as the provider reported it.
  pgCost(r) {
    const t = r.meta?.thinking_tokens;
    return `${r.secs}s` + (t ? ` · ${t} thinking tokens` : "");
  },
  get pgCanRun() {
    return this.pgSource === "fen" ? Boolean(this.pgFen.trim()) : Boolean(this.pgDataset);
  },
  // How the position reads, as the badge says it. `clear` and `unknown` are the bands the
  // note itself stays silent on, so they are shown as a dash rather than dressed up.
  pgCharLabel(r) {
    const c = r.character;
    if (!c) return "";
    const choice = {forced: "one move", open: "several moves"}[c.choice] || "—";
    return `${c.calculation} · ${choice}`;
  },
  // Counts rather than a deduplicated name list: a checking tool called six times is a
  // different card from one called once, and the old Set collapsed the two.
  pgToolLabel(r) {
    const calls = r.meta?.tool_calls || [];
    if (!calls.length) return "called no tool";
    const by = new Map();
    for (const c of calls) by.set(c.name, (by.get(c.name) || 0) + 1);
    const parts = [...by].map(([n, k]) => n.replace("get_", "").replace("check_", "") + (k > 1 ? `×${k}` : ""));
    const refuted = calls.filter((c) => this.toolVerdict(c) === "refuted").length;
    return parts.join(" + ") + (refuted ? ` · ${refuted} refuted` : "");
  },
  // The line as a pasteable PGN. Kept beside the lichess link rather than replacing it:
  // the link is one click, the clipboard is what you want for a board that is already open.
  async copyLinePgn() {
    if (!this.playout?.lichess_pgn) return;
    await this._copy(this.playout.lichess_pgn, "linePgnLabel", "copy pgn");
  },
  async copyPgn(r) {
    if (!r.playout?.lichess_pgn) return;
    await navigator.clipboard.writeText(r.playout.lichess_pgn);
    r.pgnCopied = true;
    setTimeout(() => (r.pgnCopied = false), 1200);
  },
  pgLineFoot(r) {
    if (!r.playout) return "";
    return `${r.playout.n_plies} plies · ${STOPPED[r.playout.stopped] || r.playout.stopped}`;
  },
  // Each card owns a board. Built on x-init: the card is in the DOM and visible by then, so
  // cm-chessboard measures a real element rather than the 0x0 one it would get if this ran
  // while the playground page was hidden.
  mountPgBoard(r, el) {
    if (pgBoards.has(r.key)) return;
    const b = new Chessboard(el, {
      position: r.fen,
      assetsUrl: CDN + "/assets/",
      style: {pieces: {file: "pieces/staunty.svg"}, borderType: BORDER_TYPE.frame},
    });
    b.setOrientation(r.side_to_move === "black" ? COLOR.black : COLOR.white, false);
    pgBoards.set(r.key, b);
  },
  // Put a ply on that card's board; null goes back to the position itself. `which` selects
  // between the best move's line and the alternative's — they share one board, so the
  // highlight key is prefixed to keep row 3 of one from lighting up row 3 of the other. The
  // orientation is never touched, so walking a line cannot flip the board under you.
  pgShowPly(r, pi, which = "main") {
    const rows = which === "second" ? r.playout?.second_rows : r.playout?.rows;
    const row = pi === null ? null : rows?.[pi];
    r.at = row ? (which === "second" ? `s${pi}` : pi) : null;
    pgBoards.get(r.key)?.setPosition(row ? row.fen : r.fen, false);
  },
  async loadPlayground() {
    if (this.pgDatasets.length) return; // the catalog is static
    const s = await (await fetch("/api/playground")).json();
    this.pgDatasets = s.datasets;
    this.pgPuzzleDatasets = s.puzzle_datasets;
    this.pgModels = s.models;
    this.pgModes = s.modes;
    this.pgThinkingLevels = s.thinking_levels;
    this.pgDataset = s.datasets[0] || "";
    this.pgModel = s.models.includes(s.default_model) ? s.default_model : s.models[0] || "";
  },
  // Run over the first N positions of a dataset. Model, mode and thinking level are read
  // once, at the start: changing a selector mid-run must not leave half the cards answering a
  // different question from the other half.
  async runPlayground() {
    if (this.pgRunning) return;
    this.pgRunning = true;
    this.pgCancel = false;
    this.pgResults = [];
    // The previous run's cards are going away. Clearing the map matters as much as the
    // teardown: a re-run over the same dataset produces the same card keys, and a stale
    // entry under one of them would make mountPgBoard skip a card that now has a fresh,
    // empty element.
    pgBoards.forEach((b) => b.destroy());
    pgBoards.clear();
    this.pgStatus = "loading positions…";
    const model = this.pgModel;
    const mode = this.pgMode;
    const thinking = this.pgThinking;
    try {
      let rows;
      if (this.pgSource === "fen") {
        // A pasted position has no dataset metadata — no id, no expected move. The server
        // validates the FEN (400 on a bad one), so there is no second parser here.
        rows = [{position_id: "pasted", fen: this.pgFen.trim(),
                 side_to_move: this.pgFen.trim().split(" ")[1] === "b" ? "black" : "white",
                 expected_san: null}];
        this.pgRanDataset = "";
      } else {
        const q = new URLSearchParams({dataset: this.pgDataset, limit: this.pgLimit,
                                       pick: this.pgPick});
        const res = await fetch(`/api/playground/positions?${q}`);
        if (!res.ok) throw new Error(await res.text());
        rows = (await res.json()).rows;
        this.pgRanDataset = this.pgDataset;
      }
      this.pgResults = rows.map((r, i) => ({
        key: `${r.position_id}|${i}`, pending: true, tab: "answer", at: null, ...r,
      }));
      let next = 0;
      let done = 0;
      const worker = async () => {
        while (next < rows.length && !this.pgCancel) {
          const i = next++;
          const out = await fetch("/api/playground/run", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({fen: rows[i].fen, model, mode, thinking}),
          })
            .then((r) => (r.ok ? r.json() : r.text().then((t) => ({error: t}))))
            .catch((e) => ({error: String(e)}));
          Object.assign(this.pgResults[i], out, {pending: false, sections: sectionsOf(out.text)});
          this.pgStatus = `${++done} / ${rows.length}`;
        }
      };
      await Promise.all(Array.from({length: PG_CONCURRENCY}, worker));
      // Cancelling leaves the untouched cards pending forever; drop them rather than
      // leaving rows that look like they are still running.
      if (this.pgCancel) this.pgResults = this.pgResults.filter((r) => !r.pending);
      this.pgStatus = this.pgCancel
        ? `stopped after ${done} of ${rows.length}`
        : `${done} position(s)`;
    } catch (e) {
      this.pgStatus = String(e);
    } finally {
      this.pgRunning = false;
    }
  },

  async setPage(page, view) {
    this.page = page;
    this.resetPlayout();
    if (page === "playground") {
      await this.loadPlayground();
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
