# The hand-crafted eval branch — removed, and how to rebuild it

Removed from the tree on 2026-08-11. It was never committed, so this file is the only
record: git has nothing to `revert` to. Everything needed to rebuild it is here, and the
parts that were genuinely hard to get right — the Stockfish 11 build, the source patch, the
trace parser, the scale-factor inversion — are reproduced verbatim rather than described.

**What it was.** A second, standalone web UI (`hce.py`, port 8001) for a different question
than `viewer.py` answers. Not *which move did each model pick* but *why is this position
worth what it's worth, and how does that change move by move*. It ran Stockfish **11** — the
last release with a hand-crafted evaluation — purely for its `eval` command, which prints
the static score broken into named terms: material, imbalance, per-piece, mobility, king
safety, threats, passed pawns, space, initiative. Legible, and in roughly the vocabulary a
person or a model uses to explain a position, which was the point: it gives a claim like
"black's king is exposed" something concrete to be checked against.

`sheet.py` was the second half — the same trace distilled into a compact feature sheet
written for a language model, plus the prompt around it.

**Why it went.** It shares no machinery with the playout/prompt work that the rest of the
tree is now about, it carries a from-source engine build with a patched C++ file, and its
one consumer was a viewer nobody else runs. It was ~1,700 lines of surface area for a
question currently on hold.

---

## 1. Inventory — what to restore, and where

| Path | Lines | Role |
|---|---|---|
| `hce.py` | 476 | the server: puzzle loading, `/api/eval`, `/api/search_moves`, `/api/sheet`, `/api/fens` |
| `sheet.py` | 520 | trace → feature sheet → prose; library + CLI |
| `static/hce.js` | 491 | Alpine component: line stepper, filters, term table, move panel |
| `static/hce.html` | 262 | markup (links `style.css` *and* `hce.css`) |
| `static/hce.css` | 308 | HCE-only styling on top of the shared shell |
| `HCE_TERMS.md` | 168 | what every term means — folded into §6 below |
| `HCE_CONTEXT.md` | 148 | the cue design — folded into §7 below |

Plus hunks inside modules that stayed:

| Module | What was removed |
|---|---|
| `config.py` | `SF11_DIR`, `SF11_SRC`, `SF11_BIN` |
| `download.py` | the whole `sf11` subcommand (§3) |
| `engines.py` | the SF11 block, `sf_static_eval`, `sf_search_moves` + its engine and lock (§4) |
| `.gitignore` | `.sf11/` |
| `README.md` | the `hce.py` section, the SF11 bullets in `download.py` / `engines.py`, pipeline-map and file-map entries |

**Not removed, and must not be** — these look like HCE machinery and are not:

- `engines._MAIA_LOCK` and the locking inside `maia_moves`. maia is one shared loaded model
  behind that lock; `viewer.py`'s playground is threaded and drives the same module global, so
  the lock is load-bearing independently of HCE.
- `engines._sf_local` (a `threading.local()`) and the `_sf_get_engine()` / `_sf_multipv_engine()`
  accessors that `sf_position` / `sf_multipv_moves` / `sf_white_eval` / `sf_top_evals` go
  through. Stockfish concurrency is handled by giving each thread its own engine process rather
  than by serialising a shared one — there is no Stockfish lock and never has been. **Note for
  anyone rebuilding from this document:** `_SF_LOCK` does not exist in this repository and does
  not appear anywhere in `engines.py`'s history (`git log -S"_SF_LOCK" -- engines.py` is empty).
  Where §4's snippets below write `with _SF_LOCK:`, read `engine = _sf_get_engine()` instead;
  the correction is spelled out at the `sf_static_eval` snippet.
- `maia_moves(fen, elo)` — the `elo` parameter is what lets `playout.py` ask at a second
  rating cheaply.
- `sf_position(fen, wdl=False)` — halves the call cost for `playout.py`.
- `sf_top_evals` — `playout.py`'s choice-margin question.

`playout.py` never depended on SF11. (The old README claimed under `playout.py` that it
"needs the SF11 binary"; that was already wrong when written.)

---

## 2. Restoring: the order that works

1. `uv run download.py sf11` needs `config.SF11_*` and the `download.py` subcommand — do
   those two first and confirm the build verifies before writing any consumer.
2. `engines.py` next; `engines.sf11_terms(chess.STARTING_FEN)` in a REPL is the whole test.
3. `sheet.py` — pure arithmetic over a trace, testable from the CLI with no server.
4. `hce.py` and the frontend last.

---

## 3. Building Stockfish 11

`.sf11/` is git-ignored and regenerable in ~10 s. Two things are deliberate and both cost
real time to rediscover.

### The Makefile is bypassed

SF11's own Makefile cannot build on Apple Silicon:

- `ARCH=general-64` sets `arch = any`, which the Darwin branch expands to a literal
  `-arch any` that clang rejects.
- `arch = arm64` fails `config-sanity`.
- `-mdynamic-no-pic` is unsupported on Apple Silicon.

The OBJS list is fixed and the tree has no dependencies (SF11 predates NNUE, so there is no
net to fetch), so one direct `clang++` call sidesteps all three.

`-std=c++11`, **not** c++17: SF11 defines its own `::clamp`, which C++17 makes ambiguous.

### The lazy-trace patch

`Evaluation<T>::value()` returns a cheap material-only approximation once the score is
lopsided. SF12+ guards that branch with `if constexpr (!T)`; SF11 takes the exit while
*tracing* too. Unpatched, `eval` on a decided position prints zeros for every positional
term — the annotation goes silently blank on exactly the positions where a model's
explanation is most worth checking. The patch is upstream's own fix, backported, and it is
one line.

```
old:     if (abs(v) > LazyThreshold + pos.non_pawn_material() / 64)
new:     if (!T && abs(v) > LazyThreshold + pos.non_pawn_material() / 64)
```

in `src/evaluate.cpp`. Exactly one match; if the count differs, the checkout is not what
the patch was written against and the build should fail rather than guess.

### Verification

Never publish an unverified binary — build to a `.part` file, verify, then `replace()`.
Two checks:

1. `uci` prints `id name Stockfish 11`.
2. On the probe FEN below, the `Mobility` row is **not** `0.00 0.00 | 0.00 0.00`. That
   position is White up a queen with a full board: heavy enough to trip the lazy exit, but
   not a material configuration with a specialised endgame function. It is the one position
   that proves the patch made it into the binary.

```
rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1
```

### The code, verbatim

`config.py`:

```python
# Stockfish 11, the last release with a hand-crafted (legible, term-by-term) evaluation.
# Stockfish 16 deleted the classical eval, so the modern binary engines.py grades with
# cannot produce a term table at all — SF11 is built from source into `.sf11/` and used
# only for `eval`. Gitignored; built by `download.py sf11` (engines.py fails loud if absent).
SF11_DIR: Path = PROJECT_ROOT / ".sf11"
SF11_SRC: Path = SF11_DIR / "Stockfish"  # the sf_11 checkout, patched (see download.py)
SF11_BIN: Path = SF11_DIR / "stockfish11"  # never named `stockfish`: see _sf11_binary
```

`download.py` (needs `import os, subprocess` and `from pathlib import Path`):

```python
# Stockfish 11 (the `sf11` HCE annotation block in engines.py). Built, not downloaded:
# no official Apple Silicon binary exists for a 2020 release, and the source build is
# quick (~10 s) and dependency-free — SF11 predates NNUE, so there is no net to fetch.
_SF11_REPO = "https://github.com/official-stockfish/Stockfish"
_SF11_TAG = "sf_11"
_SF11_N_SOURCES = 20  # the Makefile's OBJS list; a mismatch means the checkout drifted

# SF11's own Makefile cannot build this: ARCH=general-64 sets `arch = any`, which the
# Darwin branch expands to a literal `-arch any` clang rejects; `arch = arm64` fails
# config-sanity; and `-mdynamic-no-pic` is unsupported on Apple Silicon. The OBJS list is
# fixed and the tree has no dependencies, so one direct compile sidesteps all three.
# -std=c++11, not c++17: SF11 defines its own ::clamp, which C++17 makes ambiguous.
_SF11_CXXFLAGS = (
    "-std=c++11", "-O3", "-DNDEBUG", "-DIS_64BIT", "-DUSE_POPCNT",
    "-fno-exceptions", "-pthread",
)

# White is up a queen with a full board: heavy enough to trip SF11's lazy eval exit, but
# not a material configuration with a specialized endgame function. Unpatched, its trace
# prints all zeros; patched, the positional terms are populated. The one position that
# proves _patch_sf11_lazy_trace actually made it into the binary.
_SF11_LAZY_FEN = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_SF11_LAZY_OLD = "    if (abs(v) > LazyThreshold + pos.non_pawn_material() / 64)"
_SF11_LAZY_NEW = "    if (!T && abs(v) > LazyThreshold + pos.non_pawn_material() / 64)"


def _sf11_run(binary: Path, commands: str) -> str:
    """Feed `commands` to a one-shot SF11 process and return its stdout."""
    return subprocess.run(
        [str(binary)], input=commands, capture_output=True, text=True, check=True
    ).stdout


def _patch_sf11_lazy_trace(src_dir: Path) -> None:
    """Exempt the tracing instantiation from SF11's lazy evaluation exit.

    Evaluation<T>::value() returns a cheap material-only approximation once the score is
    lopsided, and — unlike SF12+, which guards the same branch with `if constexpr (!T)` —
    SF11 takes that exit while tracing too. Unpatched, `eval` on a decided position prints
    zeros for every positional term, i.e. the annotation would silently go blank on exactly
    the positions where a model's explanation is most worth checking. This is upstream's
    own fix, backported. Idempotent: a re-run on a patched tree is a no-op."""
    path = src_dir / "evaluate.cpp"
    source = path.read_text()
    if _SF11_LAZY_NEW in source:
        print("  lazy-trace patch: already applied")
        return
    found = source.count(_SF11_LAZY_OLD)
    if found != 1:
        raise SystemExit(
            f"lazy-trace patch: expected 1 match in {path}, found {found}. "
            f"The {_SF11_TAG} checkout is not what this patch was written against."
        )
    path.write_text(source.replace(_SF11_LAZY_OLD, _SF11_LAZY_NEW))
    print("  lazy-trace patch: applied")


def _verify_sf11(binary: Path) -> None:
    """Fail loud unless `binary` is Stockfish 11 *and* carries the lazy-trace patch."""
    banner = _sf11_run(binary, "uci\nquit\n")
    if "id name Stockfish 11" not in banner:
        raise SystemExit(f"{binary} is not Stockfish 11:\n{banner.splitlines()[:3]}")
    trace = _sf11_run(binary, f"position fen {_SF11_LAZY_FEN}\neval\nquit\n")
    mobility = next((ln for ln in trace.splitlines() if ln.startswith("    Mobility")), "")
    if not mobility or "0.00  0.00 |  0.00  0.00" in mobility:
        raise SystemExit(
            "the lazy-trace patch is not in the built binary: on a decided position "
            f"the Mobility row is still blank.\n  {mobility.strip() or trace!r}"
        )
    print(f"  verified: Stockfish 11, patched trace ({mobility.strip()})")


def _build_sf11(args: argparse.Namespace) -> None:
    """Clone, patch and build Stockfish 11 into `.sf11/`.

    The SF11 analogue of `lc0-net`: a bulky external engine asset that engines.py needs,
    kept out of git and regenerable from this one command."""
    if config.SF11_BIN.is_file() and not args.force:
        print(f"Stockfish 11 present: {config.SF11_BIN}")
        _verify_sf11(config.SF11_BIN)
        return

    config.SF11_DIR.mkdir(parents=True, exist_ok=True)
    if not config.SF11_SRC.is_dir():
        print(f"Cloning {_SF11_REPO} @ {_SF11_TAG} ...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", _SF11_TAG,
             _SF11_REPO, str(config.SF11_SRC)],
            check=True,
        )

    src = config.SF11_SRC / "src"
    _patch_sf11_lazy_trace(src)

    sources = sorted(p.name for p in src.glob("*.cpp"))
    sources += [f"syzygy/{p.name}" for p in sorted((src / "syzygy").glob("*.cpp"))]
    if len(sources) != _SF11_N_SOURCES:
        raise SystemExit(
            f"expected {_SF11_N_SOURCES} source files in {src}, found {len(sources)}"
        )

    cxx = os.environ.get("CXX") or "clang++"
    staged = config.SF11_BIN.with_name(config.SF11_BIN.name + ".part")
    print(f"Building Stockfish 11 with {cxx} ({len(sources)} sources) ...")
    subprocess.run(
        [cxx, *_SF11_CXXFLAGS, *sources, "-o", str(staged)], cwd=src, check=True
    )
    staged.chmod(0o755)
    _verify_sf11(staged)  # verify before publishing: never leave a bad binary in place
    staged.replace(config.SF11_BIN)
    print(f"  -> {config.SF11_BIN} ({config.SF11_BIN.stat().st_size / 1e6:.1f} MB)")
```

Subparser:

```python
sf11 = sub.add_parser("sf11", help="build Stockfish 11 (classical HCE) into .sf11/")
sf11.add_argument(
    "--force", action="store_true", help="rebuild even if the binary already exists"
)
sf11.set_defaults(func=_build_sf11)
```

---

## 4. The `engines.py` interface

Three additions, all on-demand and none part of the annotation pass. Values from SF11 are
in **pawns**, not centipawns — the only place in the repo that isn't cp, because they are
kept exactly as SF11 prints them (2 dp, ~1 cp of resolution).

### Design notes that are easy to get wrong

- **Never resolve the binary via PATH.** `_resolve_binary`'s fallback finds the *modern*
  Stockfish, whose `eval` prints an unrelated NNUE table that this parser reads as garbage.
  Hence a dedicated `_sf11_binary()` and the deliberate name `stockfish11`.
- **Own the line buffer.** A text-mode `readline()` can block past a timeout on bytes
  Python has already buffered but the OS pipe no longer signals, which makes the deadline
  meaningless. Hence `select` + a module-level `bytes` buffer.
- **The lock spans send-then-read-to-`Total evaluation:`.** A trace is a multi-line read
  off one pipe; two concurrent callers splice each other's tables together.
- **Parse rows by label, not by position**, so a spacing change can't shift every term by
  one.
- **Two silent failure modes**, both returned as `skipped` rather than as zeros:
  `in-check` (SF11's trace refuses a side to move in check — ~24% of puzzle-line positions,
  and the modern net's static eval declines too) and `endgame-table` (the material
  configuration matched a specialised endgame function: KPK, KNNK, KBNK, KRKP, KRKB, KRKN,
  KQKP, KQKR, KNNKP, or a bare king facing at least a rook. The trace array is left
  untouched while a real total still prints, so an all-zero table is the only signal).
- **`go` is never sent**, so no search state exists to perturb a trace.
- **The startup handshake verifies both** the SF11 identity and the patch, because either
  failure otherwise surfaces as plausible-looking wrong numbers.

### The code, verbatim

Needs `import select, subprocess, threading, time` and the pre-existing `re`, `os`, `Path`.

```python
# --- Stockfish 11: the classical hand-crafted eval, decomposed -----------------
# Every other eval in this module is one number. SF11's `eval` prints the term-by-term
# table behind that number (Material, Pawns, Mobility, King safety, Threats, Space, ...)
# in the same vocabulary the models use in prose, which is the point: it gives a claim
# like "black's king is exposed" something concrete to be checked against.
#
# It has to be Stockfish 11 specifically — SF16 deleted the classical evaluation, so the
# modern binary the rest of this module grades with cannot produce these terms at all.
# SF11 is used ONLY for `eval`; it never searches and is never a grader or a generator.
SF11_LABEL = "Stockfish 11 (classical HCE)"

# Trace row label -> our key, in SF11's own print order (evaluate.cpp, Eval::trace).
# Parsed by label rather than by row position so a spacing change can't silently shift
# every term by one. `total` is split out of the table into its own block field.
SF11_TERMS: dict[str, str] = {
    "Material": "material",
    "Imbalance": "imbalance",
    "Pawns": "pawns",
    "Knights": "knights",
    "Bishops": "bishops",
    "Rooks": "rooks",
    "Queens": "queens",
    "Mobility": "mobility",
    "King safety": "king_safety",
    "Threats": "threats",
    "Passed": "passed",
    "Space": "space",
    "Initiative": "initiative",
}
SF11_TOTAL_LABEL = "Total"

# SF11's game phase (material.cpp gamePhase): non-pawn material clamped to
# [EndgameLimit, MidgameLimit] and mapped onto [0, PHASE_MIDGAME]. Mirrored in Python so a
# stored (mg, eg) pair can be tapered without a second engine round-trip — see sf11_phase.
SF11_MIDGAME_LIMIT = 15258
SF11_ENDGAME_LIMIT = 3915
SF11_PHASE_MIDGAME = 128
SF11_PIECE_MG: dict[int, int] = {
    chess.KNIGHT: 781,
    chess.BISHOP: 825,
    chess.ROOK: 1276,
    chess.QUEEN: 2538,
}

SF11_TIMEOUT_S = 10.0
SF11_MAX_TRACE_LINES = 64  # the table is ~20 lines; more means the stream desynced
# Same position as download.py's _SF11_LAZY_FEN (duplicated rather than imported: that
# module pulls in huggingface_hub). White up a queen — heavy enough to trip SF11's lazy
# eval exit, so a binary without the trace patch prints a blank Mobility row here.
_SF11_PATCH_PROBE_FEN = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_SF11_TOTAL_RE = re.compile(r"Total evaluation:\s*(-?\d+\.\d+)")

_sf11_proc: "subprocess.Popen[bytes] | None" = None
_sf11_buf: bytes = b""
# Guards the process AND `_sf11_buf`: a trace is a multi-line read off one pipe, so two
# concurrent callers would splice each other's tables together. Held for a whole
# send-then-read-to-`Total evaluation:` cycle, which is the atomic unit here.
_SF11_LOCK = threading.Lock()


def _sf11_binary() -> str:
    """Path to the Stockfish 11 build, from VIZIER_STOCKFISH11_BIN or `.sf11/`.

    Deliberately not _resolve_binary: its PATH fallback would find the *modern* Stockfish,
    whose `eval` prints an unrelated NNUE table that this parser would read as garbage.
    This binary is never guessed at."""
    path = os.environ.get("VIZIER_STOCKFISH11_BIN") or str(config.SF11_BIN)
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Stockfish 11 not found at {path} — build it with `uv run download.py sf11` "
            f"or set VIZIER_STOCKFISH11_BIN. The classical eval was removed in Stockfish "
            f"16, so the Stockfish on PATH cannot produce HCE terms."
        )
    return path


def _sf11_send(proc: "subprocess.Popen[bytes]", command: str) -> None:
    assert proc.stdin is not None
    proc.stdin.write(f"{command}\n".encode())
    proc.stdin.flush()


def _sf11_readline(proc: "subprocess.Popen[bytes]", deadline: float) -> str:
    """One line of SF11 output, raising past `deadline` or if the process died.

    The pipe is unbuffered and the line buffer is ours: a text-mode readline() can block
    past a timeout on bytes Python has already buffered but the OS pipe no longer signals,
    which would make the deadline meaningless."""
    global _sf11_buf
    assert proc.stdout is not None
    while b"\n" not in _sf11_buf:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([proc.stdout], [], [], remaining)[0]:
            raise TimeoutError(f"Stockfish 11 produced no output within {SF11_TIMEOUT_S}s")
        chunk = proc.stdout.read(4096)  # one read() syscall; select said it won't block
        if not chunk:
            raise RuntimeError("Stockfish 11 exited unexpectedly")
        _sf11_buf += chunk
    line, _, _sf11_buf = _sf11_buf.partition(b"\n")
    return line.decode("utf-8", "replace").rstrip("\r")


def _sf11_read_until(proc: "subprocess.Popen[bytes]", prefix: str) -> list[str]:
    """Lines up to and including the first one starting with `prefix`."""
    deadline = time.monotonic() + SF11_TIMEOUT_S
    lines: list[str] = []
    while len(lines) < SF11_MAX_TRACE_LINES:
        line = _sf11_readline(proc, deadline)
        lines.append(line)
        if line.startswith(prefix):
            return lines
    raise RuntimeError(f"Stockfish 11: no {prefix!r} within {SF11_MAX_TRACE_LINES} lines")


def _sf11_get_proc() -> "subprocess.Popen[bytes]":
    """The persistent SF11 process, started and verified on first use.

    The handshake checks two things that would otherwise surface as plausible-looking
    wrong numbers rather than an error: that this really is Stockfish 11 (a mis-set
    VIZIER_STOCKFISH11_BIN pointing at a modern build), and that the binary carries the
    lazy-trace patch (see download.py, which applies it). `go` is never sent, so no search
    state exists to perturb a trace."""
    global _sf11_proc, _sf11_buf
    if _sf11_proc is not None:
        return _sf11_proc
    _sf11_buf = b""
    proc = subprocess.Popen(
        [_sf11_binary()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    try:
        _sf11_send(proc, "uci")
        banner = _sf11_read_until(proc, "uciok")
        if not any(ln.startswith("id name Stockfish 11") for ln in banner):
            raise RuntimeError(
                f"{_sf11_binary()} is not Stockfish 11 — its `eval` output would be "
                f"parsed as garbage. Build one with `uv run download.py sf11`."
            )
        _sf11_send(proc, "isready")
        _sf11_read_until(proc, "readyok")
        probe = _sf11_parse_trace(_sf11_eval(proc, f"position fen {_SF11_PATCH_PROBE_FEN}"))
        if probe.get("skipped"):
            raise RuntimeError(
                f"{_sf11_binary()} lacks the lazy-trace patch: it reports no terms on a "
                f"decided position. Rebuild with `uv run download.py sf11 --force`."
            )
    except BaseException:
        proc.kill()
        raise
    _sf11_proc = proc
    return proc


def _sf11_eval(proc: "subprocess.Popen[bytes]", position_cmd: str) -> list[str]:
    """Raw `eval` output for a UCI `position ...` command."""
    _sf11_send(proc, position_cmd)
    _sf11_send(proc, "eval")
    return _sf11_read_until(proc, "Total evaluation:")


def _sf11_parse_cell(cell: str) -> "list[float] | None":
    """The (mg, eg) pair in one trace cell, or None for SF11's `----` placeholder —
    Material/Imbalance/Initiative/Total are position-wide and have no per-side split."""
    parts = cell.split()
    if len(parts) != 2 or parts[0].startswith("--"):
        return None
    # -0.00 is a real cell value in the trace; normalize it so the JSON has one zero.
    return [float(p) or 0.0 for p in parts]


def _sf11_blank(terms: dict[str, dict[str, object]]) -> bool:
    """True when every per-side cell is exactly zero — SF11 computed no terms at all.

    Its `value()` returns early for material configurations with a specialized endgame
    function (KXK, KBNK, KRKP, ...), leaving the trace array untouched while still printing
    a real total. Nothing in the output says so, and the resulting table of zeros would
    otherwise be stored as if it meant something. A genuine position always has a non-zero
    mobility or piece term for at least one side, so an all-zero table only ever means
    this."""
    cells = [c for t in terms.values() for k in ("w", "b") if (c := t.get(k)) is not None]
    return all(v == 0.0 for cell in cells for v in cast(list[float], cell))


def _sf11_parse_trace(lines: Iterable[str]) -> dict[str, object]:
    """Parse one `eval` response into {terms, total, eval}, or {..., skipped: why}.

    Values keep the engine's own printed units — **pawns**, at the 2 decimal places it
    prints (~1 cp of resolution). This is the one place in the repo that isn't centipawns.
    """
    terms: dict[str, dict[str, object]] = {}
    total: dict[str, float] | None = None
    evaluation: float | None = None
    for line in lines:
        if (m := _SF11_TOTAL_RE.search(line)) is not None:
            evaluation = float(m.group(1))
            continue
        fields = line.split("|")
        if len(fields) != 4:  # skips the rules and the startup banner
            continue
        label = fields[0].strip()
        key = SF11_TERMS.get(label)
        if key is None and label != SF11_TOTAL_LABEL:
            continue  # the "MG EG" column header, whose shape is otherwise a term row
        cells = [_sf11_parse_cell(f) for f in fields[1:]]
        if label == SF11_TOTAL_LABEL and cells[2] is not None:
            total = {"mg": cells[2][0], "eg": cells[2][1]}
        elif key is not None:
            terms[key] = {"w": cells[0], "b": cells[1], "t": cells[2]}

    blank: dict[str, object] = {"terms": None, "total": None, "eval": evaluation}
    if evaluation is None:  # "Total evaluation: none (in check)"
        return {**blank, "skipped": "in-check"}
    if len(terms) != len(SF11_TERMS) or total is None:
        return {**blank, "skipped": "unparsed"}
    if _sf11_blank(terms):
        return {**blank, "skipped": "endgame-table"}
    return {"terms": terms, "total": total, "eval": evaluation}


def sf11_phase(board: chess.Board) -> int:
    """SF11's game phase for `board`: SF11_PHASE_MIDGAME (128) is a pure middlegame, 0 a
    pure endgame. A Python mirror of material.cpp's gamePhase, so the viewer can taper a
    stored (mg, eg) pair itself. Integer division matches C++ (both operands non-negative).
    """
    npm = sum(
        SF11_PIECE_MG[piece] * len(board.pieces(piece, color))
        for piece in SF11_PIECE_MG
        for color in chess.COLORS
    )
    npm = max(SF11_ENDGAME_LIMIT, min(SF11_MIDGAME_LIMIT, npm))
    span = SF11_MIDGAME_LIMIT - SF11_ENDGAME_LIMIT
    return ((npm - SF11_ENDGAME_LIMIT) * SF11_PHASE_MIDGAME) // span


def sf11_terms(fen: str, uci: str | None = None) -> dict[str, object]:
    """SF11's HCE term table for `fen` (or for the position after `uci`), White's
    perspective, in pawns.

    Returns {terms, total, eval}; when SF11 computes no terms the same keys are present as
    None alongside a `skipped` reason — `in-check` (its trace refuses a side to move in
    check, so the decomposition genuinely does not exist) or `endgame-table` (see
    _sf11_blank). Both are common enough in tactical positions to be worth distinguishing
    from "the engine was never asked".

    Passing `uci` asks for the position *after* that move via `position ... moves <uci>`,
    which is one command and lets Stockfish apply the move itself — no FEN re-serialization,
    and no chance of the board the caller pushed drifting from the one the engine scores."""
    position = f"position fen {fen}" + (f" moves {uci}" if uci else "")
    with _SF11_LOCK:
        return _sf11_parse_trace(_sf11_eval(_sf11_get_proc(), position))


def sf11_close() -> None:
    global _sf11_proc, _sf11_buf
    if _sf11_proc is None:
        return
    proc, _sf11_proc, _sf11_buf = _sf11_proc, None, b""
    try:
        _sf11_send(proc, "quit")
        proc.wait(timeout=5)
    except Exception:
        proc.kill()
```

### The modern-side companions

`sf_static_eval` — the NNUE static score, so the comparison in the UI is static-vs-static.
It goes through the shared thread-local engine, exactly like `sf_position` and `sf_white_eval`:

```python
def sf_static_eval(fen: str) -> "float | None":
    """Stockfish's *static* eval of `fen` (White POV, pawns) — the NNUE score with no search.

    The modern counterpart to sf11_terms: same question (what is this position worth before
    any search?), answered by the net instead of by hand-written terms. hce.py shows the two
    side by side, so the comparison has to be static-vs-static — `eval`, never `go`."""
    engine = _sf_get_engine()
    engine.set_fen_position(fen)
    return engine.get_static_eval()
```

**Corrected against the current repo.** An earlier draft of this snippet wrapped the body in
`with _SF_LOCK:` and argued about contention on a shared Stockfish process. There is no such
lock — `engines.py` gives each thread its own engine via `_sf_local` / `_sf_get_engine()`, so a
caller on the HCE server's thread never contends with a playout worker in the first place. The
intent the lock was standing in for is preserved by the thread-local: one static eval must not
observe another thread's `set_fen_position`.

`sf_search_moves` — a searched eval for every legal move from one multi-PV search, roughly
20x cheaper than searching each resulting position separately, at the cost of the tail
lines getting less effort than the principal one. **Its own engine process**, separate from the
thread-local one: a full-width search costs seconds where a static eval costs milliseconds, and
sharing one process per thread between the two would put an interactive static eval behind a
multi-second search on the same thread. (The `_SF_ALLMOVES_LOCK` in the snippet below was in the
original HCE code, guarding that single extra process; the thread-local pattern would make it
unnecessary, but it is reproduced here as written.)

```python
_sf_allmoves: "Stockfish | None" = None
_SF_ALLMOVES_LOCK = threading.Lock()


def _sf_allmoves_engine() -> "Stockfish":
    global _sf_allmoves
    if _sf_allmoves is None:
        from stockfish import Stockfish

        path = _resolve_binary("stockfish", "VIZIER_STOCKFISH_BIN")
        engine = Stockfish(path=path, depth=STOCKFISH_DEPTH)
        engine.set_turn_perspective(False)  # report evals from White's perspective
        _sf_allmoves = engine
    return _sf_allmoves


def sf_search_moves(fen: str) -> dict[str, dict[str, object]]:
    """A searched eval (White POV) for every legal move in `fen`: {uci: {cp, mate}}."""
    board = chess.Board(fen)
    n = board.legal_moves.count()
    if not n:
        return {}
    with _SF_ALLMOVES_LOCK:
        engine = _sf_allmoves_engine()
        engine.send_ucinewgame_command()  # cleared hash → reproducible sequence
        engine.set_fen_position(fen)
        tops = engine.get_top_moves(n)
    return {
        str(t["Move"]): {"cp": t["Centipawn"], "mate": t["Mate"]}
        for t in tops
        if t.get("Move")
    }


def sf_search_moves_close() -> None:
    global _sf_allmoves
    if _sf_allmoves is not None:
        try:
            _sf_allmoves.send_quit_command()
        except Exception:
            pass
        _sf_allmoves = None
```

`close_all()` gains `sf_search_moves_close()` and `sf11_close()`.

---

## 5. `hce.py` — the server

Port 8001, `ThreadingHTTPServer`, `--no-search` to drop the one slow call. Nothing is
precomputed or stored: the static half of a request is ~25 ms warm (~14 ms with
`--no-search`), including the term table for *every* legal move, so flipping positions is
free and there is no sidecar to regenerate. Puzzle FENs and solution lines are the only
thing read from disk, and only at startup.

### API

| Route | Returns |
|---|---|
| `GET /` | `static/hce.html` |
| `GET /static/<file>` | a static asset (path-escape checked against `_STATIC_DIR`) |
| `GET /api/puzzles` | `{n, search_depth, terms: [[key, label], …], sf11_label, puzzles}` |
| `GET /api/eval?fen=` | both static evals, the searched reference, and every legal move's terms |
| `GET /api/search_moves?fen=` | `{fen, depth, moves: {uci: {eval, win}}}` — slow, separate on purpose |
| `GET /api/sheet?fen=` | `{fen, sheet}` — `sheet.render(sheet.build(fen))` |
| `POST /api/fens` | pasted FEN text in, walkable positions out |

`terms` is `[[key, label], …]` in SF11's own print order so the frontend renders the table
in engine order without duplicating the list.

### `/api/eval` payload

```
{fen, side_to_move, phase, in_check,
 sf11: {terms, total, eval} | {…, skipped},
 sf11_win, sf_static, sf_static_win,
 search: {depth, eval, win, best_move, top} | null,
 moves: [{uci, san, fen_after, phase, sf11_eval, sf11_win, sf11_skipped, terms}]}
```

**Every legal move, not a curated shortlist** — the point of the tool is to ask "what if
they'd played X", and pre-deciding which X are worth asking about defeats it. Legality and
the landing FEN come from python-chess server-side; the frontend plays a move by naming an
entry the server already listed, so legality is never reimplemented in JS. Castling, en
passant and promotion decided in two places would surface as an eval for a position you
aren't looking at.

Per-move `terms` is flattened to the White-minus-Black pair only — the per-side split is
interesting for the position you're looking at, not in a move list where a delta reads off
the totals.

### Win percentages

Every eval carries White's expected win chance from `metrics.win_percent`, the same lichess
curve the puzzle metrics use, so a percentage means the same thing here as everywhere else.
Worth being explicit that it is a logistic *fitted* to real game outcomes rather than a
derivation: +1.00 reads as ~59% because that is how games at that eval actually finished,
and a different population (engines only, say, or bullet) would fit a different curve.

`_terminal_win` overrides it for a finished game — checkmate is 100% for the side that
delivered it, a draw 50%, whatever a static eval would have said. This matters most in the
move list, where SF11 declines to trace any position with the side to move in check, so the
**mating move — the one move whose value is certain — is exactly the one that would
otherwise show no number at all.**

### Puzzle loading

Every registered puzzle dataset's positions and solution lines, deduped by FEN (the same
puzzle appears in several of the overlapping datasets), sorted by rating with unrated last.
The dataset FEN is the position to solve — the puzzle's setup move has already been applied
— so the solution line is playable from it directly. A line is truncated at the first move
that doesn't parse or isn't legal: a malformed tail shouldn't cost the whole puzzle.

Each puzzle carries `line: [{ply, uci, san, fen_after}]` so the frontend can jump straight
to any ply without replaying moves itself.

### Pasted FENs

`POST /api/fens` turns pasted text into the same `{fen, line}` shape a puzzle has (with an
empty line), so a position from anywhere else needs no special case downstream.

- A FEN is matched **longest-first at 6, 5, then 4 fields**, so move counters are used when
  present and defaulted when not, and whatever follows is the label.
- The label is the EPD `id` if there is one (`… bm Qg6; id "WAC.001";`), else the trailing
  text, else `position N`.
- Blank lines and `#` comments are skipped silently — that is what makes a paste from a
  notes file work unedited.
- A partly-bad paste still loads: each unusable line comes back as its own message rather
  than costing the paste. Nothing usable at all is a 400.
- **Fewer than four fields is refused by name.** The missing castling and en-passant fields
  cannot be defaulted honestly — assuming `-` silently changes the evaluation of any
  position whose king and rook are still at home.
- Capped at 50 positions and 256 KB of body.

### Startup

`engines.sf11_terms(chess.STARTING_FEN)` is called before serving, so a missing or wrong
binary fails loud at startup rather than on the first request.

---

## 6. The term reference

*(was `HCE_TERMS.md` — what every cell of a `Total evaluation` table means, read off SF11's
`evaluate.cpp` / `pawns.cpp` / `material.cpp`. Engineering reference; **not** the thing to
put in a prompt — see §7.)*

### The table

```
     Term    |    White    |    Black    |    Total
             |   MG    EG  |   MG    EG  |   MG    EG
 ------------+-------------+-------------+------------
    Material |  ----  ---- |  ----  ---- | -0.48 -0.25
       Pawns |  0.69 -0.05 |  0.46 -0.10 |  0.23  0.05
       ...
       Total |  ----  ---- |  ----  ---- | -0.13  0.25

Total evaluation: 0.00 (white side)
```

Thirteen terms, each printed as a middlegame/endgame pair in three column groups.

### Units and sign

- **Every number is divided by 213 (the endgame pawn value), including the MG column.**
  A pawn of material therefore reads **0.60 in MG and 1.00 in EG**. Never describe an MG
  figure as "N pawns" without that correction.
- The **White** and **Black** columns are each computed from that side's own perspective:
  positive is good for that side. A negative number in White's column is not evidence that
  Black is better.
- **Total = White − Black**, positive favours White. This is the only directional column
  and the only one that enters the evaluation.
- `Material`, `Imbalance`, `Initiative` and `Total` are computed position-wide as a single
  differential, so their side columns print `----` and only the Total column carries a
  value.

### The terms

**Material** — piece values **plus piece-square tables**, summed over all pieces. A piece
moving to a better square changes this row; it is not a pure material count. Dominant in
magnitude — a queen is 11.9 MG / 12.6 EG in these units.

**Imbalance** — a polynomial over *piece counts only* (bishop pair, knights-like-pawns,
rook redundancy, queen vs. two rooks…). Identical value in MG and EG. **Cannot change
except on a capture or promotion.** Typically small (±0.3); a bishop pair is the largest
single contributor.

**Pawns** — pawn structure only, cached by structure: connected/phalanx/supported bonuses
(rising sharply by rank: rank 5 is 48, rank 6 is 86, against 7 on rank 2), isolated
−(5,15), backward −(9,24), an extra −(13,27) when an isolated or backward pawn is
unopposed, doubled −(11,56) only when unsupported, and −(0,56) for an unsupported pawn
attacked by two pawns. Passed pawns are *detected* here but scored in **Passed**.

**Knights / Bishops / Rooks / Queens** — placement terms for that piece type. These rows
**exclude the pieces' material, their PSQT, and their mobility** — all of which live in
Material and Mobility. So "Bishops −0.42" means bad-bishop / outpost / king-distance
factors, not "the bishops are worthless".
- N/B: outpost +(30,21), doubled for a knight, on a pawn-defended square on relative ranks
  4–6 that no enemy pawn can attack; a knight that can *reach* one +(32,10); minor behind a
  pawn +(18,3); a penalty of (7,8) **per square of distance from its own king**.
- B: −(3,7) per own pawn on the bishop's colour, doubled again per blocked centre pawn;
  +(45,0) for a bishop that sees both centre squares along a long diagonal.
- R: +(7,6) on a file with any queen; +(21,4) semi-open, +(47,25) open; −(52,10) when
  trapped by its own king with ≤3 mobility, doubled if castling rights are gone.
- Q: −(49,15) if any enemy slider has a relative pin or discovered attack on it.

**Mobility** — the count of squares each knight/bishop/rook/queen attacks inside the
*mobility area*, mapped through a per-piece-type table. The area excludes own blocked pawns
and own pawns on the first two ranks, the own king and queen squares, pieces pinned to the
own king, and every square attacked by an enemy pawn. Squares occupied by friendly pieces
still count. Bishops and rooks x-ray through queens (rooks also through friendly rooks).
Steeply nonlinear at the low end: a knight with 0 moves scores (−62,−81), with 4 moves
(3,8) — so "the knight is entombed" is a Mobility statement, and a large negative here is
usually one or two specific pieces, not a general lack of space.

**King safety** — the most compound row, and always about *that side's own* king. Three
ingredients:
1. Pawn shelter and enemy storm over the king file ±1, by file and rank. **If castling
   rights exist, the engine takes the best of the king's actual square, g1 and c1** — so
   for an uncastled king this number partly describes a shelter that does not yet exist.
2. An EG-only term of −16 per square of distance to the nearest own pawn. Much of this
   row's EG value is "king near its pawns", not danger.
3. A `kingDanger` accumulator: attacker count × attacker weight (N 81, B 52, R 44, Q 10;
   pawns count as attackers at weight 0), safe checks as flat lumps (rook 1080, knight 790,
   queen 780, bishop 635), +185 per weak king-ring square, +148 per unsafe check, +98 per
   pinned/blocking piece, +69 per attack on a king-adjacent square, a squared king-flank
   attack term, the mobility differential, −873 if the attacker has no queen, −100 for a
   knight defending the ring.
   Only past 100 does it bite, and then **quadratically in MG**: danger 1000 costs 1.15
   pawns, danger 2000 costs 4.58. Plus −(17,95) for a king on a flank with no pawns at all
   and −(8,0) per attacked square in the king's flank.

**Threats** — what this side is attacking *right now*, statically: bonuses per enemy piece
attacked by a minor or rook and not strongly defended; +(24,89) for a king attack; +(69,36)
per enemy piece that is loose or double-attacked; +(7,7) per square we contest that the
enemy would like to use; **+(173,94) per non-pawn piece attacked by a safe pawn — the
largest per-unit bonus in the whole evaluation**; +(48,39) per piece that a safe pawn push
would attack next move; +(16,12) / +(59,18) for knights and sliders eyeing squares that hit
the enemy queen. A large Threats value means "there are hanging or attacked pieces here",
which is the row most likely to be describing a tactic.

**Passed** — per passed pawn: a rank bonus (0/10/17/15/62/168/276 in MG — note the jump
from rank 4 to rank 5 to rank 6), then for pawns past rank 3 an EG king-proximity term
(enemy king far from the square in front, own king near), and a large bonus if the square
ahead is empty, graded by how much of the path to promotion is attacked (35 / 20 / 9 / 0,
+5 if the blocking square is defended or a friendly rook or queen is behind it), all scaled
by rank. Halved for candidate passers that need another push or are blocked. Central files
are penalised slightly relative to the a/h files.

**Space** — **0 unless total non-pawn material ≥ 12222** (roughly: before two minors have
been traded), and **always 0 in EG**. Counts safe squares in files C–F on the side's own
ranks 2–4, double-counting those sheltered behind its own pawns, scaled by the square of
the side's piece count. An opening/early-middlegame term only.

**Initiative** — a correction applied to the *sum of every row above it*, from pawn count,
passed pawns, whether pawns are on both flanks, king outflanking and infiltration, and
whether the position is close to unwinnable. Both halves are clamped so they can never flip
the sign of the score they correct; the MG half is always ≤ 0. Read it as "how winnable is
this for whoever is already ahead", never as a cause of an advantage.

**Total** — the running `(mg, eg)` sum, **before** phase interpolation. It equals the sum of
the Total column above it, up to two-decimal display rounding.

### From the Total row to the printed evaluation

```
eval = (mg × phase + eg × (128 − phase) × sf/64) / 128  + tempo
```

- **phase** — 128 (pure middlegame) to 0 (pure endgame), from the non-pawn material of both
  sides clamped to [3915, 15258]. Pawns do not affect it. At phase 128 only the MG column
  matters; at 0 only the EG column.
- **sf**, applied to the endgame half only — 64 is normal. Opposite-coloured bishops with
  nothing else drops it to 22; it is also capped at `36 + 7 × the leading side's pawn count`,
  so **fewer than four pawns already scales the endgame score down**, and a halfmove clock
  above 12 shrinks it further. This is how the engine says "drawish".
- **tempo** — a flat 0.13 pawns for whoever is to move, present in the printed evaluation
  and in nothing else.

The per-term contribution at the current phase is `(mg × phase + eg × (128 − phase)) / 128`,
and because interpolation is linear those contributions sum to the evaluation minus tempo —
**as long as sf is 64**. In a drawish endgame they overstate the endgame terms.

### When the table is blank

- **Side to move is in check** — the engine refuses to evaluate at all and prints
  `Total evaluation: none (in check)`. The decomposition does not exist; say so rather than
  inferring anything.
- **All rows exactly zero with a real total** — the position matched a specialised endgame
  function (KPK, KNNK, KBNK, KRKP, KRKB, KRKN, KQKP, KQKR, KNNKP, or a bare king facing at
  least a rook) and was scored by tablebase-style logic instead of by terms. The total is
  meaningful and can be huge; the rows carry no information.

### Using the table honestly

- Quote the **Total** column for who-stands-better claims; quote a side column only to say
  what that side has.
- Weight by phase before comparing rows. At phase 20 an MG-only figure describes nothing.
- The terms are computed independently and summed. **Nothing in this table sees a tactic.**
  If a searched evaluation disagrees sharply with the total, the terms are describing static
  features of a position that a concrete sequence refutes — describe them as features, not
  as an assessment.
- Rows that move on a single move are the informative ones: Material moves on captures and
  on piece placement, Imbalance only on captures, Space vanishes at a material threshold
  rather than gradually, and King safety can move a full pawn on a check that changes
  nothing structural.

---

## 7. Turning the table into context for a model

*(was `HCE_CONTEXT.md` — the context-engineering design, implemented in `sheet.py`.)*

The guiding constraint: **the model should never see the term table.** Thirteen rows × six
numbers is 78 uncalibrated figures with no locus. A model handed that will paraphrase the
biggest one (always Material) and invent the rest. What it needs instead is a short ranked
list of *cues*: which theme, how strong relative to normal, and which piece or square it is
about.

```
FEN ──> SF11 trace ─────> normalise (one pawn-unit, phase-tapered) ──┐
                                                                    ├──> rank ──> sheet
FEN ──> pawn / file facts ──────────────────────────────────────────┘              │
                                                     prose <── model <── prompt <──┘
```

Nothing in the pipeline plays a move. What a candidate move does to these features is a
separate question and a separate pass.

### 1. Normalise

Only one number per term is comparable: the phase-tapered Total,
`now = (mg × phase + eg × (128 − phase)) / 128`. Do this before anything else. An MG figure
at phase 20 describes almost nothing, and comparing a term's MG cell against another term's
EG cell is meaningless.

### 2. Rank, don't filter

The engine's print order is not a reading order. Sort the terms by size so the biggest
differences come first, and let the reader stop when they stop being interesting.

A stronger version — and one the shipped sheet deliberately did *not* use — is to rank by
percentile against a corpus of positions at the same phase. It is measurably a different
ordering: over 366 positions, ranking by raw size makes King safety the headline in 27% of
them and three naturally-large terms (King safety, Placement, Threats) the headline in 62%,
which is those terms' scales talking rather than the positions. Percentile ranking flattens
that to an 11% maximum, and the two orderings disagree on the headline 55% of the time.

The cost is a corpus, a quantile table, and a number in every row that the writer is then
told not to quote. Raw size is simpler and the values are on the page, so the reader can
weigh them directly. **Worth revisiting if the prose leads with King safety in every third
position.**

### 3. Attach a locus

Magnitude comes from the engine; the *name* has to come from somewhere else.

**Predicates.** Reimplement the sub-term conditions in python-chess. Worth doing for these —
each is cheap, and each names a specific piece, pawn or file in ordinary chess vocabulary:

| Predicate | Names | Term it explains |
|---|---|---|
| pawn is isolated / backward / doubled / connected | the pawn's file | Pawns |
| pawn is passed, its rank, whether its path is attacked | the pawn, "clean" vs "blockaded" | Passed |
| rook on open / semi-open file | the file | Rooks |
| knight or bishop on an outpost, or able to reach one | the square | Knights / Bishops |
| own pawns on the bishop's colour | which bishop, how many pawns | Bishops |
| rook trapped by its own king | the rook | Rooks |
| enemy piece attacked and not defended | the piece | Threats |
| enemy piece attacked by a safe pawn | pawn and target | Threats |
| pieces attacking the king ring; available safe checks | the attackers, the check square | King safety |
| shelter hole: file near the king with no own pawn | the file | King safety |

Skip the rest — KingProtector, MinorBehindPawn, RestrictedPiece, PassedFile, the Space
count, the Imbalance polynomial, Initiative's complexity. They are not human-nameable and
not actionable; term-level magnitude is all you can honestly say about them.

**Not ablation.** Removing a piece and re-tracing looks like a free attribution mechanism
and mostly is not. Only the piece-type rows are sums over pieces, and even they miss the row
they came from by ~0.08 pawns once pins and x-rays couple the pieces together. King safety
is the clear case against it: `kingDanger` is fed from all over the board and applied
*quadratically*, and one of its inputs is the mobility differential — so removing any piece
at all raises your own king danger, and the method will confidently report that a bishop on
the far side of the board is worth five pawns of king safety. Measured, that is what it
reports.

The honest conclusion is that **the term is the unit.** A well-written glossary entry lets a
model locate the feature itself from the piece list; a fabricated per-piece number does not.

### 4. Say it in one unit

The trace divides both columns by the *endgame* pawn value, so the same material edge reads
0.60 in a middlegame and 1.00 in an endgame purely from the units. Divide every tapered
figure by the phase-tapered pawn value and a pawn is 1.00 everywhere — then "much" and
"slightly" mean the same thing in every position, which is what makes a single set of
instructions work across a corpus.

Split the Material row too: subtract the countable material and what is left is placement,
whose pieces stand on better squares. Material should not compete in a salience ranking it
wins in every position while telling the reader what the piece list already told them — but
it cannot simply be dropped either, or the rows stop adding up to the evaluation and the
sheet becomes unauditable. Pin it above the ranking instead.

And report the endgame scale factor. The engine multiplies the endgame half of the *whole*
score by `sf/64` before interpolating, so a term table read at face value overstates every
endgame term in exactly the positions where conversion is the entire question. It never
appears in the table, but it does not need reimplementing: everything else in the
interpolation is printed, so invert it. On this corpus it falls below 60/64 in 16% of
positions and as low as 6.

### 5. Emit words, not numbers

Models calibrate badly on `0.29` and well on `top decile, rising`. Bucket every magnitude
into a small vocabulary — `slight / clear / large / decisive`, plus `rising / falling` from
the delta — and emit that. Keep the raw number out of the prompt entirely unless the task
is explicitly numeric.

Two things to withhold deliberately:

- **The evaluation itself.** Give a model the score and it will describe the score instead
  of the position.
- **Anything derived from search.** If the surrounding harness is measuring the model's own
  move choice, feeding it engine-derived cues contaminates the measurement — these cues are
  for a description task, not for the graded one.

### The split: glossary in the prompt, numbers in the sheet

What each term measures is the same for every position, so it lives in the prompt prefix
(`sheet.PROSE_PROMPT`) and is paid for once. The sheet carries only what changes: the piece
inventory (the reader cannot see a board and a FEN is not something prose can be written
from), every term as one number with its per-side split, the material count, the drawishness
discount when it applies, pawn labels, and file occupancy.

### Edge cases to encode

- **Side to move is in check** — there is no decomposition at all. Emit no cues and say so;
  do not let the model fill the silence.
- **All-zero table** — a specialised endgame function scored the position. No cues are
  available, and the total (which can be enormous) is not a term-level statement.
- **Drawish endgames** — handled by the recovered scale factor, stated as a DRAWISH line
  whenever it bites. Without it the terms overstate the endgame in exactly the positions
  where that misleads most.
- **Space** is identically zero below a material threshold, so it disappears abruptly rather
  than fading. Never emit "White has lost their space advantage" from a Space delta alone.
- **Imbalance** only changes on captures and promotions. A delta there is always a trade.

---

## 8. `sheet.py` — the arithmetic

Four pieces of maths that took work to get right. The rest of the module (inventory, pawn
labels, file facts, rendering) is straightforward board reading.

### Piece values, as the trace prints them

Divided by `PawnValueEg = 213`, so a pawn is 128/213 in MG and 1.00 in EG:

```python
_PIECE_VALUES: dict[int, tuple[float, float]] = {
    chess.PAWN: (128 / 213, 213 / 213),
    chess.KNIGHT: (781 / 213, 854 / 213),
    chess.BISHOP: (825 / 213, 915 / 213),
    chess.ROOK: (1276 / 213, 1380 / 213),
    chess.QUEEN: (2538 / 213, 2682 / 213),
}
_PAWN_MG_PRINTED = _PIECE_VALUES[chess.PAWN][0]

PHASE_BUCKETS = (("endgame", 0, 42), ("late", 43, 96), ("middlegame", 97, 128))
```

### The pawn unit and the taper

```python
def _pawn_unit(phase: int) -> float:
    """One pawn of material, in printed trace units, at this phase."""
    return (_PAWN_MG_PRINTED * phase + 1.0 * (128 - phase)) / 128.0


def _taper(pair: "list[float] | None", phase: int, unit: float) -> "float | None":
    """An (mg, eg) trace pair as a single pawn-equivalent figure at `phase`.

    Interpolation is linear in every term, so per-term tapered values sum to the position's
    evaluation (less the tempo). The endgame scale factor is *not* applied — it is a
    position-wide drawishness multiplier, reported separately rather than smeared across
    rows that would then no longer sum."""
    if pair is None:
        return None
    return (pair[0] * phase + pair[1] * (128 - phase)) / 128.0 / unit
```

### Splitting Material into countable material + placement

```python
def _material(board: chess.Board, phase: int, unit: float) -> float:
    """White-minus-Black material in pawn-equivalents, tapered the way the engine tapers it.

    Subtracting this from the Material row leaves the piece-square component — whose pieces
    stand on better squares — which is a real feature, unlike the material count, which any
    reader of the position already has."""
    total = 0.0
    for piece_type, pair in _PIECE_VALUES.items():
        n = (len(board.pieces(piece_type, chess.WHITE))
             - len(board.pieces(piece_type, chess.BLACK)))
        value = _taper([pair[0], pair[1]], phase, unit)
        if value is not None:
            total += n * value
    return total
```

The Material row is then relabelled **Placement** in the sheet, and the countable figure is
pinned above the ranking.

### Recovering the endgame scale factor

The single cleverest thing in the module. `sf` never appears in the table, but everything
else in the interpolation is printed, so invert it rather than reimplementing
`scale_factor()` and its specialised endgame functions. Checked against a hand-computed
case (opposite bishops, one pawn, rule-50 credit: 41).

```python
def _scale_factor(trace: dict[str, object], phase: int, unit: float,
                  white_to_move: bool) -> "float | None":
    total = trace.get("total")
    evaluation = trace.get("eval")
    if phase >= 128 or not isinstance(total, dict) or not isinstance(evaluation, (int, float)):
        return None
    mg, eg = total["mg"] / unit, total["eg"] / unit
    if abs(eg) < 0.01:
        return None
    tempo = (28 / 213) / unit * (1 if white_to_move else -1)
    interpolated = float(evaluation) / unit - tempo
    sf = 64.0 * (interpolated * 128.0 - mg * phase) / (eg * (128 - phase))
    return sf if 0.0 <= sf <= 128.0 else None
```

Undefined at a pure middlegame, where the endgame half has no weight anyway. The sheet
prints a `DRAWISH` line whenever `sf < 60`.

### Pawn-structure labels

Definitions mirror `pawns.cpp`. `backward` means behind every friendly pawn on the adjacent
files, with its advance square held by an enemy pawn or blocked. Labels are deduped
(`doubled` fires once per pawn on the file) and ordered `passed, backward, isolated,
doubled` — **a structure with eight labels has no defining feature, and a prose writer given
eight will pick at random.**

File facts keep every open/semi-open file that has a rook or queen on it, plus no more than
two of the rest: in an open endgame six empty files are true and useless.

### The rendered sheet

```
WHITE     Kg1, Qd1, Rf1 Ra1, …, pawns a2 b2 …
BLACK     …
MATERIAL  level (+0.00) · black to move
PHASE     97/128 (middlegame) · units: pawns, positive = better for White
STATIC    +0.34 overall (the position as it stands; no move has been played out)
DRAWISH   the engine discounts the endgame content of every term below to 64%
          of face value here — its way of saying this is hard to convert

TERMS  the countable material first, then every positional term, largest first.
       Side columns are each written from that side's own point of view.
     Material      +0.00  (countable; see the pieces above)
     King safety   -0.71  (w +0.12 / b +0.83, black better on this term)
     Placement     +0.44  …

PAWNS white  isolated d4
PAWNS black  no weaknesses

FILES     e-file semi-open for white (WRe1 on it); c-file open
```

### `PROSE_PROMPT`

The glossary lives in the prompt, not the sheet: same for every position, so it costs one
static prefix. Reproduced verbatim because the wording was tuned:

```
You will be given a feature sheet for a chess position, produced by a hand-crafted
evaluation function that decomposes a position into named terms. Write a description of
the position from it.

What the terms measure:
- Material — the pieces each side has, counted. Listed first and outside the ranking: it
is the largest number in most positions and the one the reader can already see, so it sets
the frame rather than being the story.
- Placement — whose pieces stand on better squares (piece-square tables). The material
count is reported separately and is not in this number.
- Imbalance — what the mix of pieces is worth beyond their face value: the bishop pair,
knights wanting pawns on the board, redundant rooks. Changes only on a trade.
- Pawns — structure alone: connected and supported pawns count for, isolated, backward,
doubled and unsupported ones against.
- Knights / Bishops / Rooks / Queens — placement quality for that piece type only, with
material and mobility excluded: outposts, minors far from their own king, a bishop blocked
by its own pawns, a rook on an open file or trapped by its king, a loose queen.
- Mobility — how many useful squares each side's pieces have, counting only squares an
enemy pawn does not control. Very negative for a piece with nowhere to go.
- King safety — pawn shelter and enemy pawn storms in front of the king, plus the weight of
enemy pieces bearing on the squares around it and the checks available to them. In an
endgame it also rewards a king near its own pawns. Grows sharply, not smoothly, as
attackers accumulate.
- Threats — what is attacked right now: enemy pieces that are loose or under-defended,
pieces attacked by a pawn, pieces a pawn push would attack next move.
- Passed — passed pawns, weighted by how far advanced they are, whether the road ahead is
controlled, and in an endgame how near each king is.
- Space — safe squares behind own pawns in the centre. Only meaningful in the opening and
early middlegame; it is zero once enough material comes off.
- Initiative — a correction for how winnable the position is for whoever is already better
(pawns on both wings, passed pawns, king activity). Never a cause of an advantage.

If a DRAWISH line is present, the engine is discounting the endgame content of every term
because the position is hard to convert — opposite-coloured bishops, too few pawns, or a
long stretch without a capture or pawn move. Say that the position has drawish tendencies
rather than treating the terms at face value.

How to read it: positive is good for White, negative for Black, in pawns. Material and the
terms below it add up to the overall figure. The White and Black columns are each written
from that side's own point of view, so the side with the smaller number is the one with the
problem on that term.

Rules:
- The reader cannot see the board. Say where things are.
- Lead with the term ranked first and work down; the ranking is the priority order. Three
or four features carry a description — do not walk the whole table.
- Name the specific pieces, pawns, files and squares. "Active pieces" without a square is
worthless. Where a term is high but the sheet does not say which piece is responsible, work
it out from the piece list and say what you can defend — do not invent a culprit to have
one, and do not attribute a term to a piece the position does not support.
- Do not quote the numbers, and do not give an evaluation in pawns or centipawns. Say
"much" and "slightly", not "+0.8".
- Everything here describes the position as it stands. No move has been played and no line
calculated, so never claim a combination, a forced sequence, that a move wins material, or
that anything is "about to" happen. Describe what is there, not what follows.
- If the sheet says no features are available, say the evaluation cannot decompose this
position, and stop.
- Four to eight sentences of plain prose. No headings, no lists, no preamble.

{sheet}
```

### CLI

```
uv run sheet.py show  --fen "<fen>" [--json]              print the sheet
uv run sheet.py prose --fen "<fen>" [--model gemini-flash] sheet -> a model -> prose
```

Both also accept `--position-id` + `--dataset` (default `puzzles-strat`) instead of `--fen`.
`main()` wraps the dispatch in `try/finally: engines.close_all()`.

---

## 9. The frontend

`hce.html` links `style.css` **as well as** `hce.css`, so the shell (palette, buttons,
board, panels) is defined once and shared with `viewer.py`'s page. Alpine.js component,
cm-chessboard 8.12.12 from jsDelivr — same versions as `app.js`.

### State worth keeping

```js
puzzles, terms,          // terms: [[key, label]] in SF11's trace order, from the API
length, ratingMin, ratingMax, pi,   // filters + index into `filtered`, not `puzzles`
path,                    // [{uci, san, fen}] — fen is the position AFTER the move
cursor,                  // 0 = start position; k = after path[k-1]
cur, prev, prevBack,     // eval payloads; prevBack > 1 when checks were skipped over
searched, searching,     // the slow column, filled in when it lands
sortBy,                  // "eval" | "san"
view, sheetText,         // "table" | "sheet"
imported, fenText,       // pasted positions, persisted under localStorage "hce.positions"
```

Three fen-keyed browser caches (`evalCache` capped at 500, `searchCache`, `sheetCache`) so
revisiting a position is instant. `PREV_LOOKBACK = 6`.

### Behaviours that were deliberate

- **Δ is measured against the nearest earlier position that has a term table**, not strictly
  one ply back. Forcing lines alternate check and quiet move, so a strict one-ply delta
  would be blank for the entire sequence — exactly the lines worth stepping through. When it
  spans more than one ply the header says so. `prevBack` carries the distance.
- **In-check moves are listed *first*** in the move panel with an explanation, not sorted
  last. In a tactical puzzle the checking move is usually the solution; burying it under
  thirty quiet moves defeats the tool. (~24% of puzzle-line positions.)
- **The searched column renders as `…` until it lands.** Static side ~25 ms, full-width
  multi-PV search seconds — bundling them would make every step wait.
- **The move list is the legality oracle** (see §5).
- Solution-length filter uses Lichess's vocabulary (1 move / short / long / very long) but
  is keyed off the solution *line*, not the theme tag: the two agree exactly (1/3/5/7+
  plies) and a few puzzles carry no length tag at all.
- Rating floor starts at 1500; clearing the box means unbounded. Changing a filter keeps the
  puzzle you were on if it survived.
- Imported positions sit **ahead** of the puzzles and ignore both filters (they have no
  rating or solution line, and both filters would hide them). Re-pasting one you already
  have moves it to the front rather than duplicating it.
- "Open in lichess" follows the cursor, not the puzzle start.
- ←/→ step plies; the term table has a diverging bar per term.

---

## 10. Measurements

Recorded so a rebuild doesn't have to rediscover them.

| | |
|---|---|
| SF11 build | ~10 s, 20 source files, no dependencies |
| SF11 binary | a few MB |
| One `eval` | ~0.1 ms (search-free) |
| A whole `/api/eval` | ~25 ms warm, including the term table for every legal move; ~14 ms with `--no-search` |
| `sf_search_moves` | seconds — one full-width multi-PV at depth 15 |
| vs. searching each move separately | ~20x cheaper |
| `in-check` positions on puzzle lines | ~24% |
| `sf < 60` (drawish discount bites) | 16% of positions, as low as 6 |
| Ablation error on piece-type rows | ~0.08 pawns; useless for King safety |
| Raw-size ranking → King safety headline | 27% of 366 positions; percentile ranking flattens to 11% |

---

## 11. Loose ends, if it comes back

- **Percentile ranking** (§7 step 2) is the one clearly identified improvement, and it
  needs a corpus + quantile table.
- **`sheet.py` never emitted the word-buckets** that §7 step 5 argues for — it prints the
  numbers and tells the prose writer not to quote them. Closing that gap was next.
- **The delta pass** — what a *candidate move* does to these features — was designed as a
  separate pass and never built. `sf11_terms(fen, uci)` already answers it per move; nothing
  consumed the result beyond the move list's totals.
- `sheet.term_totals` and `bucket_of` were public for a consumer that never arrived.
