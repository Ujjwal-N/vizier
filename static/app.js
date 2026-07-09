import Alpine from "https://cdn.jsdelivr.net/npm/alpinejs@3.15.12/dist/module.esm.js";
import {Chessboard, COLOR, BORDER_TYPE} from "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12/src/Chessboard.js";

const CDN = "https://cdn.jsdelivr.net/npm/cm-chessboard@8.12.12";
const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Fields shown in the run panel — hidden from the raw metadata table in run mode.
const PANEL_KEYS = new Set([
  "model_raw", "position_analysis", "ideas", "candidates", "n_candidates",
  "n_legal_candidates", "all_candidates_legal", "played_move_matched", "parse_ok", "meta",
]);

// The cm-chessboard instance is imperative; keep it out of Alpine's reactive proxy.
let board = null;

Alpine.data("viewer", () => ({
  runs: [],
  datasets: [],
  promptTemplate: "",
  rows: [],
  summary: {},
  i: 0,
  mode: null,
  dsName: "",
  modelName: "",
  copyLabel: "copy prompt",
  illegalOnly: false,

  // Rows to navigate: in run mode with the filter on, only positions where the
  // model reported at least one illegal candidate move.
  get viewRows() {
    if (this.mode === "run" && this.illegalOnly) {
      return this.rows.filter((r) => r.n_candidates > r.n_legal_candidates);
    }
    return this.rows;
  },
  get row() {
    return this.viewRows[this.i] || null;
  },
  get total() {
    return this.viewRows.length;
  },
  // Position id of the current row; used to hold position when switching models.
  get currentId() {
    return this.row?.position_id ?? null;
  },
  // Models that have a run on the selected dataset (drives the model dropdown).
  get models() {
    if (!this.dsName) return [];
    const set = new Set(this.runs.filter((r) => r.dataset === this.dsName).map((r) => r.model));
    return [...set].sort();
  },
  // Most recent run for the selected (dataset, model): `runs` is newest-first, so the
  // first match is the latest. Replaces the old run dropdown — one run, auto-picked.
  get currentRun() {
    if (!this.dsName || !this.modelName) return null;
    const match = this.runs.find((r) => r.dataset === this.dsName && r.model === this.modelName);
    return match ? match.value : null;
  },
  get modelMoves() {
    return this.row ? (this.row.candidates || []).map((c) => c.move).join(", ") : "";
  },
  get thoughtSummary() {
    return this.row?.meta?.thought_summary || "";
  },
  get thinkingTokens() {
    return this.row?.meta?.thinking_tokens ?? null;
  },
  get lichessUrl() {
    return this.row ? "https://lichess.org/analysis/" + this.row.fen.replaceAll(" ", "_") : "#";
  },
  get metaEntries() {
    if (!this.row) return [];
    return Object.entries(this.row).filter(
      ([k]) => !(this.mode === "run" && PANEL_KEYS.has(k)),
    );
  },
  // Whole-run aggregate stats (from summary.json); nested objects expanded one
  // level into "parent.child" rows so no single value is unwieldy.
  get summaryRows() {
    const out = [];
    for (const [k, v] of Object.entries(this.summary)) {
      if (v && typeof v === "object" && !Array.isArray(v)) {
        for (const [sk, sv] of Object.entries(v)) out.push([`${k}.${sk}`, sv]);
      } else {
        out.push([k, v]);
      }
    }
    return out;
  },

  async init() {
    board = new Chessboard(this.$refs.board, {
      position: START_FEN,
      assetsUrl: CDN + "/assets/",
      style: {pieces: {file: "pieces/staunty.svg"}, borderType: BORDER_TYPE.frame},
    });
    const s = await (await fetch("/api/sources")).json();
    this.runs = s.runs;
    this.datasets = s.datasets;
    this.promptTemplate = s.prompt_template;

    window.addEventListener("keydown", (e) => {
      if (e.key === "ArrowLeft") this.go(-1);
      if (e.key === "ArrowRight") this.go(1);
    });

    // Open on the most recent run overall (`runs` is newest-first); fall back to the
    // first dataset's raw positions if there are no runs yet.
    if (this.runs.length) {
      this.dsName = this.runs[0].dataset;
      this.modelName = this.runs[0].model;
      await this.refresh(false);
    } else if (this.datasets.length) {
      this.dsName = this.datasets[0].value;
      await this.onDataset();
    }
  },

  // Picking a dataset auto-selects its most recent run's model, so a run shows
  // immediately; falls back to raw dataset positions when the dataset has no runs.
  onDataset() {
    const recent = this.runs.find((r) => r.dataset === this.dsName);
    this.modelName = recent ? recent.model : "";
    return this.refresh(false);
  },

  // Switching model holds the current position, for comparing model responses on it.
  onModel() {
    return this.refresh(true);
  },

  // Show the (dataset, model)'s most recent run, else the dataset's raw positions.
  async refresh(keepPos) {
    const run = this.currentRun;
    if (run) await this.load("run", run, keepPos);
    else if (this.dsName) await this.load("dataset", this.dsName, keepPos);
    else {
      this.rows = [];
      this.mode = null;
      this.i = 0;
    }
  },

  async load(kind, name, keepPos) {
    const prevId = keepPos ? this.currentId : null;
    const data = await (await fetch(`/api/${kind}?name=${encodeURIComponent(name)}`)).json();
    this.rows = data.rows;
    this.summary = data.summary || {};
    this.mode = kind;
    const found = prevId ? this.viewRows.findIndex((r) => r.position_id === prevId) : -1;
    this.i = found >= 0 ? found : 0;
    this.syncBoard();
  },

  syncBoard() {
    const row = this.row;
    if (!board || !row) return;
    board.setOrientation(row.side_to_move === "black" ? COLOR.black : COLOR.white, false);
    board.setPosition(row.fen, false);
  },

  go(delta) {
    this.i = Math.max(0, Math.min(this.viewRows.length - 1, this.i + delta));
    this.syncBoard();
  },

  // Re-clamp to the filtered view (it may have shrunk) and resync the board.
  onFilter() {
    this.i = 0;
    this.syncBoard();
  },

  async copyPrompt() {
    if (!this.row) return;
    await navigator.clipboard.writeText(this.promptTemplate.replaceAll("{fen}", this.row.fen));
    this.copyLabel = "copied!";
    setTimeout(() => {
      this.copyLabel = "copy prompt";
    }, 1200);
  },
}));

Alpine.start();
