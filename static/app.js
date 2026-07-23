import Alpine from "https://cdn.jsdelivr.net/npm/alpinejs@3.15.12/dist/module.esm.js";
import {Chessboard, COLOR, BORDER_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/Chessboard.js";

const CDN = "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12";
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Browse-scope config keyed by the clicked metric: the row.outcomes field to filter on,
// the [positive, inverted] description wording, and the [positive, complement] nouns for
// the toggle button. One table drives viewRows, scopeLabel, and complementLabel.
const SCOPES = {
  solve: {field: "solved", label: ["solved puzzles", "unsolved puzzles"], toggle: ["solved", "unsolved"]},
  legal: {field: "legal", label: ["legal first move", "illegal first move"], toggle: ["legal", "illegal"]},
  mistake: {field: "mistake", label: ["first-move mistakes", "first move OK (not a mistake)"], toggle: ["first-move mistakes", "non-mistakes"]},
  any_mistake: {field: "any_mistake", label: ["≥1 candidate is a mistake", "no candidate is a mistake"], toggle: ["≥1-mistake positions", "clean positions"]},
};

// The cm-chessboard instance is imperative; keep it out of Alpine's reactive proxy.
let board = null;

Alpine.data("viewer", () => ({
  view: "puzzles", // "puzzles" | "positions"  (top-level dataset-type toggle)
  mode: "table", // "table" | "browse"  (browse is opened by clicking a metric number)
  metrics: null,
  rows: [],
  i: 0,
  browserModel: "",
  panelTab: "model",
  promptTemplate: "",
  counts: {puzzles: 0, positions: 0},
  copyLabel: "copy prompt",
  copyFenLabel: "copy FEN",
  // The active browse filter, set by clicking a metric: {name, kind, metric, invert}.
  // metric is "solve" (puzzles), "legal" or "mistake" (positions); invert flips to the
  // complement subset. null in table mode.
  scope: null,
  // Optional puzzle-rating range narrowing the browse (puzzles only); null = unbounded.
  ratingMin: null,
  ratingMax: null,
  // Model selected in the solved-vs-unsolved-by-rating scatter (puzzle metrics view).
  scatterModel: "",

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
  get lichessUrl() {
    if (!this.row) return "#";
    // Puzzles carry a prebuilt analysis URL with the whole solution line loaded (steppable
    // on the board); game positions just open the FEN.
    return this.row.lichess_line_url || "https://lichess.org/analysis/" + this.row.fen.replaceAll(" ", "_");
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
    this.ensureModel();
    this.syncBoard();
  },

  // Keep the selected browser model valid for the current row.
  ensureModel() {
    const models = this.browserModels;
    if (!models.includes(this.browserModel)) this.browserModel = models[0] || "";
  },

  // Construct the board lazily on first use. It lives in an x-show="browse" container, so
  // building it during init() (mode "table" → container display:none) measures a 0×0
  // element and cm-chessboard can render at the wrong size until a resize. By first-browse
  // the container is visible, so the initial layout is correct.
  mountBoard() {
    if (board) return;
    board = new Chessboard(this.$refs.board, {
      position: START_FEN,
      assetsUrl: CDN + "/assets/",
      style: {pieces: {file: "pieces/staunty.svg"}, borderType: BORDER_TYPE.frame},
    });
  },

  syncBoard() {
    const row = this.row;
    if (!row) return;
    this.mountBoard();
    this.ensureModel();
    board.setOrientation(row.side_to_move === "black" ? COLOR.black : COLOR.white, false);
    board.setPosition(row.fen, false);
  },

  selectTab(tab) {
    this.panelTab = tab;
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
    this.syncBoard();
  },

  async copyPrompt() {
    if (!this.row) return;
    await this._copy(this.promptTemplate.replaceAll("{fen}", this.row.fen), "copyLabel", "copy prompt");
  },
  async copyFen() {
    if (!this.row) return;
    await this._copy(this.row.fen, "copyFenLabel", "copy FEN");
  },
  // Copy text and briefly flash the button label back to `original`.
  async _copy(text, labelKey, original) {
    await navigator.clipboard.writeText(text);
    this[labelKey] = "copied!";
    setTimeout(() => (this[labelKey] = original), 1200);
  },
}));

Alpine.start();
