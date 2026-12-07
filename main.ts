// Rubiks Cube Solver v3 — Kociemba two-phase search, written for the
// rubiks-cube-solver-01-run-20261206 competition on make.fun.
//
// Reads every instance under the input directory (each a 54-letter facelet
// string in Kociemba order, faces U R F D L B), and writes one short
// half-turn-metric solution per instance to the output directory.
//
// Method: a cubie model with coordinate move tables and breadth-first
// pruning tables. Phase 1 enumerates short routes to the oriented / sliced
// subgroup and pools the candidates by their phase-2 lower bound; phase 2
// is an IDA* over the slice-preserving turns with heuristic move ordering,
// an exact transposition table, and an exact suffix table for the last
// seven moves (a typed-array hash, so the lookup is cheap). The cube is
// attacked from its inverse, from a third move order, and from four whole
// cube rotations (two face-axis turns and two body-diagonal turns), each
// under its own node budget; only a strictly shorter answer replaces the
// incumbent, so extra passes can only help.
//
// Determinism guard: every search is budgeted in expanded nodes, never in
// wall-clock time, and no clock, environment value or random source is read
// as an input to the search — two runs on the same input write identical
// bytes. A cube that cannot be solved inside its budget still gets an
// answer file (the empty move string) so one hard instance can never sink
// the other nine.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------- cubie model
// Corner positions URF UFL ULB UBR DFR DLF DBL DRB; edge positions UR UF UL
// UB DR DF DL DB FR FL BL BR. A state names, per position, which cubie sits
// there (cp / ep) and how it is twisted (co, mod 3) or flipped (eo, mod 2).

const QUARTER = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// The 18 turns: move number = face * 3 + power, power 0 = quarter turn,
// 1 = half turn, 2 = counter-quarter turn. TURN_* holds, per move, the
// position permutation and orientation delta applied to a state.
const TURN_CP = [], TURN_CO = [], TURN_EP = [], TURN_EO = [];
for (let f = 0; f < 6; f++) {
  let cp = [0, 1, 2, 3, 4, 5, 6, 7], co = [0, 0, 0, 0, 0, 0, 0, 0];
  let ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let p = 0; p < 3; p++) {
    const q = QUARTER[f];
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { ncp[i] = cp[q.cp[i]]; nco[i] = (co[q.cp[i]] + q.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = ep[q.ep[i]]; neo[i] = (eo[q.ep[i]] + q.eo[i]) & 1; }
    cp = ncp; co = nco; ep = nep; eo = neo;
    TURN_CP.push(cp.slice()); TURN_CO.push(co.slice()); TURN_EP.push(ep.slice()); TURN_EO.push(eo.slice());
  }
}
const FACE_OF = (m) => (m / 3) | 0;
const OPPOSITE_FACE = [3, 4, 5, 0, 1, 2];
const turnName = (m) => 'URFDLB'[FACE_OF(m)] + ['', '2', "'"][m % 3];

/** The inverse state: applying it after `s` returns the cube to solved. */
function invertState(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[s.cp[i]] = i; co[s.cp[i]] = (3 - s.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[s.ep[i]] = i; eo[s.ep[i]] = s.eo[i]; }
  return { cp, co, ep, eo };
}

/** Turn a solution of the inverse cube back into a solution of the cube itself. */
function invertMoves(moves) {
  const out = [];
  for (let i = moves.length - 1; i >= 0; i--) {
    const power = moves[i] % 3;
    out.push(FACE_OF(moves[i]) * 3 + (power === 1 ? 1 : 2 - power));
  }
  return out;
}

// ---------------------------------------------------------------- facelets in
// Facelet order is Kociemba's: U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9.

const CORNER_FACELETS = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELETS = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLORS = [
  ['U', 'R', 'F'], ['U', 'F', 'L'], ['U', 'L', 'B'], ['U', 'B', 'R'],
  ['D', 'F', 'R'], ['D', 'L', 'F'], ['D', 'B', 'L'], ['D', 'R', 'B'],
];
const EDGE_COLORS = [
  ['U', 'R'], ['U', 'F'], ['U', 'L'], ['U', 'B'], ['D', 'R'], ['D', 'F'],
  ['D', 'L'], ['D', 'B'], ['F', 'R'], ['F', 'L'], ['B', 'L'], ['B', 'R'],
];

function fromFacelets(text) {
  const s = text.trim();
  if (s.length !== 54) throw new Error('cube.txt is not 54 facelets');
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let pos = 0; pos < 8; pos++) {
    const faces = CORNER_FACELETS[pos];
    let twist = 0;
    for (let k = 0; k < 3; k++) {
      const c = s[faces[k]];
      if (c === 'U' || c === 'D') { twist = k; break; }
    }
    const first = s[faces[twist]], second = s[faces[(twist + 1) % 3]], third = s[faces[(twist + 2) % 3]];
    let found = false;
    for (let cubie = 0; cubie < 8; cubie++) {
      const colors = CORNER_COLORS[cubie];
      if (colors[0] === first && colors[1] === second && colors[2] === third) { cp[pos] = cubie; found = true; break; }
    }
    if (!found) throw new Error('bad corner facelets');
    co[pos] = twist;
  }
  for (let pos = 0; pos < 12; pos++) {
    const faces = EDGE_FACELETS[pos];
    const a = s[faces[0]], b = s[faces[1]];
    let found = false;
    for (let cubie = 0; cubie < 12; cubie++) {
      const colors = EDGE_COLORS[cubie];
      if (colors[0] === a && colors[1] === b) { ep[pos] = cubie; eo[pos] = 0; found = true; break; }
      if (colors[0] === b && colors[1] === a) { ep[pos] = cubie; eo[pos] = 1; found = true; break; }
    }
    if (!found) throw new Error('bad edge facelets');
  }
  return { cp, co, ep, eo };
}

// ---------------------------------------------------------------- coordinates
// Phase 1: corner twist (3^7), edge flip (2^11), slice combination (which 4 of
// the 12 edge positions hold the middle-layer edges). Phase 2: corner
// permutation (8!), the permutation of the eight non-slice edges (8!), and the
// slice permutation (4!).

const FACTORIAL = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function permCoord(perm) {
  let v = 0;
  for (let i = 0; i < perm.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < perm.length; j++) if (perm[j] < perm[i]) smaller++;
    v += smaller * FACTORIAL[perm.length - 1 - i];
  }
  return v;
}
function permFromCoord(code, n) {
  const pool = [0, 1, 2, 3, 4, 5, 6, 7].slice(0, n);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACTORIAL[n - 1 - i];
    const pick = (code / f) | 0;
    code -= pick * f;
    out[i] = pool.splice(pick, 1)[0];
  }
  return out;
}

const SLICE_INDEX_OF_MASK = new Int16Array(4096).fill(-1);
const MASK_OF_SLICE_INDEX = [];
{
  let next = 0;
  for (let mask = 0; mask < 4096; mask++) {
    let bits = 0;
    for (let m = mask; m; m >>= 1) bits += m & 1;
    if (bits === 4) { SLICE_INDEX_OF_MASK[mask] = next; MASK_OF_SLICE_INDEX.push(mask); next++; }
  }
}
const GOAL_SLICE = SLICE_INDEX_OF_MASK[0b111100000000];

function twistCoord(s) {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + s.co[i];
  return v;
}
function flipCoord(s) {
  let v = 0;
  for (let i = 0; i < 11; i++) v = v * 2 + s.eo[i];
  return v;
}
function sliceCoord(s) {
  let mask = 0;
  for (let pos = 0; pos < 12; pos++) if (s.ep[pos] >= 8) mask |= 1 << pos;
  return SLICE_INDEX_OF_MASK[mask];
}
const cornerPermCoord = (s) => permCoord(s.cp);
const edge8Coord = (s) => permCoord(s.ep.slice(0, 8));
const slicePermCoord = (s) => permCoord([s.ep[8] - 8, s.ep[9] - 8, s.ep[10] - 8, s.ep[11] - 8]);

/** Phase-2 coordinates of the state reached by applying `path` to `state`. */
function coordsAfterPath(state, path) {
  let cp = state.cp.slice(), tmpC = new Array(8);
  for (const m of path) {
    const pc = TURN_CP[m];
    for (let i = 0; i < 8; i++) tmpC[i] = cp[pc[i]];
    const t = cp; cp = tmpC; tmpC = t;
  }
  let ep = state.ep.slice(), tmpE = new Array(12);
  for (const m of path) {
    const pe = TURN_EP[m];
    for (let i = 0; i < 12; i++) tmpE[i] = ep[pe[i]];
    const t = ep; ep = tmpE; tmpE = t;
  }
  return {
    cp: permCoord(cp),
    e8: permCoord(ep.slice(0, 8)),
    sp: permCoord([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8]),
  };
}

// ---------------------------------------------------------------- move & pruning tables
// Move tables give, for every coordinate value and every one of the 18 turns,
// the coordinate of the resulting state; each is built by direct digit
// arithmetic on a representative state, so table construction allocates
// almost nothing. Pruning tables are breadth-first distances from the goal
// coordinate pair, built once at startup. The phase-2 tables only ever see
// slice-preserving turns, where the edge coordinates stay exact.

let TW_MV, FL_MV, SL_MV, CP_MV, E8_MV, SP_MV;
let TW_SL, FL_SL, CP_SP, E8_SP;
let tablesReady = false;

function buildMoveTables() {
  TW_MV = new Uint16Array(2187 * 18);
  for (let c = 0; c < 2187; c++) {
    const co = new Array(8);
    let v = c;
    for (let i = 6; i >= 0; i--) { co[i] = v % 3; v = (v / 3) | 0; }
    let sum = 0;
    for (let i = 0; i < 7; i++) sum += co[i];
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const pc = TURN_CP[m], dc = TURN_CO[m];
      let nv = 0;
      for (let i = 0; i < 7; i++) nv = nv * 3 + ((co[pc[i]] + dc[i]) % 3);
      TW_MV[c * 18 + m] = nv;
    }
  }
  FL_MV = new Uint16Array(2048 * 18);
  for (let c = 0; c < 2048; c++) {
    const eo = new Array(12);
    let par = 0;
    for (let i = 0; i < 11; i++) { eo[i] = (c >> (10 - i)) & 1; par += eo[i]; }
    eo[11] = par & 1;
    for (let m = 0; m < 18; m++) {
      const pe = TURN_EP[m], de = TURN_EO[m];
      let nv = 0;
      for (let i = 0; i < 11; i++) nv = nv * 2 + (eo[pe[i]] ^ de[i]);
      FL_MV[c * 18 + m] = nv;
    }
  }
  SL_MV = new Uint16Array(495 * 18);
  for (let c = 0; c < 495; c++) {
    const mask = MASK_OF_SLICE_INDEX[c];
    for (let m = 0; m < 18; m++) {
      const pe = TURN_EP[m];
      let nm = 0;
      for (let i = 0; i < 12; i++) if ((mask >> pe[i]) & 1) nm |= 1 << i;
      SL_MV[c * 18 + m] = SLICE_INDEX_OF_MASK[nm];
    }
  }
  CP_MV = new Uint16Array(40320 * 18);
  for (let c = 0; c < 40320; c++) {
    const cp = permFromCoord(c, 8);
    for (let m = 0; m < 18; m++) {
      const pc = TURN_CP[m];
      const np = new Array(8);
      for (let i = 0; i < 8; i++) np[i] = cp[pc[i]];
      CP_MV[c * 18 + m] = permCoord(np);
    }
  }
  E8_MV = new Uint16Array(40320 * 18);
  for (let c = 0; c < 40320; c++) {
    const ep = permFromCoord(c, 8);
    for (let m = 0; m < 18; m++) {
      const pe = TURN_EP[m];
      const np = new Array(8);
      for (let i = 0; i < 8; i++) np[i] = ep[pe[i]];
      E8_MV[c * 18 + m] = permCoord(np);
    }
  }
  SP_MV = new Uint16Array(24 * 18);
  for (let c = 0; c < 24; c++) {
    const sp = permFromCoord(c, 4);
    for (let m = 0; m < 18; m++) {
      const pe = TURN_EP[m];
      const np = new Array(4);
      for (let i = 0; i < 4; i++) np[i] = sp[pe[8 + i] - 8];
      SP_MV[c * 18 + m] = permCoord(np);
    }
  }
}

/** Breadth-first distances over a paired coordinate, from the goal pair. */
function bfsDistances(sizeA, sizeB, goalA, goalB, moveA, moveB, moves) {
  const dist = new Int8Array(sizeA * sizeB).fill(-1);
  const start = goalA * sizeB + goalB;
  dist[start] = 0;
  const queue = new Int32Array(sizeA * sizeB);
  let head = 0, tail = 0;
  queue[tail++] = start;
  while (head < tail) {
    const state = queue[head++];
    const a = (state / sizeB) | 0, b = state % sizeB;
    const d = dist[state] + 1;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const idx = moveA[a * 18 + m] * sizeB + moveB[b * 18 + m];
      if (dist[idx] === -1) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
}

const ALL_TURNS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
// Phase 2 keeps the slice in place: U and D in full, R F L B as half turns only.
const PHASE2_TURNS = [0, 1, 2, 9, 10, 11, 13, 16, 4, 7];
const ORDER_FWD = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const ORDER_REV = [17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0];
const ORDER_MID = [9, 0, 13, 4, 17, 8, 2, 11, 15, 6, 1, 10, 14, 5, 16, 7, 3, 12];

// ---------------------------------------------------------------- exact suffix table
// Every phase-2 state within SUF_DEPTH moves of solved, keyed by the combined
// coordinate (cp * 40320 + e8) * 24 + sp (under 2^36, exact in a float64).
// Stored in a typed-array open-addressing hash so the lookup at every
// search node costs a few array reads instead of a Map probe. The search
// reads the exact distance off it instead of recursing the last few moves,
// and treats any state outside it as at least SUF_DEPTH + 1 away.
const SUF_DEPTH = 7;
const SUF_BITS = 21;
const SUF_SIZE = 1 << SUF_BITS;
const SUF_MASK = SUF_SIZE - 1;
const SUF_KEY = new Float64Array(SUF_SIZE).fill(-1);
const SUF_VAL = new Int8Array(SUF_SIZE).fill(-1);

function sufHash(code) {
  const lo = code % 4294967296;
  const hi = Math.floor(code / 4294967296);
  let h = (Math.imul(lo | 0, 2654435761) ^ Math.imul(hi | 0, 40503)) | 0;
  h ^= h >>> 16;
  return h & SUF_MASK;
}
function sufGet(code) {
  let i = sufHash(code);
  for (let p = 0; p < 64; p++) {
    const k = SUF_KEY[i];
    if (k === -1) return -1;
    if (k === code) return SUF_VAL[i];
    i = (i + 1) & SUF_MASK;
  }
  return -1;
}
function sufPut(code, d) {
  let i = sufHash(code);
  for (let p = 0; p < 64; p++) {
    const k = SUF_KEY[i];
    if (k === -1) { SUF_KEY[i] = code; SUF_VAL[i] = d; return; }
    if (k === code) return;
    i = (i + 1) & SUF_MASK;
  }
}
function buildSuffixTable() {
  sufPut(0, 0);
  let frontier = [0];
  for (let d = 1; d <= SUF_DEPTH; d++) {
    const next = [];
    for (const code of frontier) {
      const sp = code % 24;
      const e8 = Math.floor(code / 24) % 40320;
      const cp = Math.floor(code / (24 * 40320));
      for (let k = 0; k < 10; k++) {
        const m = PHASE2_TURNS[k];
        const nc = (CP_MV[cp * 18 + m] * 40320 + E8_MV[e8 * 18 + m]) * 24 + SP_MV[sp * 18 + m];
        if (sufGet(nc) === -1) { sufPut(nc, d); next.push(nc); }
      }
    }
    frontier = next;
    if (!frontier.length) break;
  }
}

function initTables() {
  if (tablesReady) return;
  buildMoveTables();
  TW_SL = bfsDistances(2187, 495, 0, GOAL_SLICE, TW_MV, SL_MV, ALL_TURNS);
  FL_SL = bfsDistances(2048, 495, 0, GOAL_SLICE, FL_MV, SL_MV, ALL_TURNS);
  CP_SP = bfsDistances(40320, 24, 0, 0, CP_MV, SP_MV, PHASE2_TURNS);
  E8_SP = bfsDistances(40320, 24, 0, 0, E8_MV, SP_MV, PHASE2_TURNS);
  buildSuffixTable();
  tablesReady = true;
}

/** Rebuild the suffix moves from a state the exact table covers. */
function buildSuffix(cp, e8, sp, td, prevFace, prevPrevFace) {
  const out = [];
  let cCp = cp, cE8 = e8, cSp = sp, pf = prevFace, ppf = prevPrevFace;
  for (let d = td; d > 0; d--) {
    let picked = -1, npc = 0, ne8 = 0, nsp = 0, nf = -1;
    for (let k = 0; k < 10; k++) {
      const m = PHASE2_TURNS[k];
      const face = FACE_OF(m);
      if (face === pf) continue;
      if (face === ppf && OPPOSITE_FACE[face] === pf) continue;
      const a = CP_MV[cCp * 18 + m], b = E8_MV[cE8 * 18 + m], c = SP_MV[cSp * 18 + m];
      if (sufGet((a * 40320 + b) * 24 + c) === d - 1) { picked = m; npc = a; ne8 = b; nsp = c; nf = face; break; }
    }
    if (picked === -1) return null;
    out.push(picked);
    ppf = pf; pf = nf; cCp = npc; cE8 = ne8; cSp = nsp;
  }
  return (cCp === 0 && cE8 === 0 && cSp === 0) ? out : null;
}

// ---------------------------------------------------------------- the search
// Phase 1 brings twist, flip and slice home; every distinct phase-1 route
// up to a few moves past the heuristic depth is pooled, the pool is ordered
// by its phase-2 lower bound, and phase 2 (an IDA* over the slice-preserving
// turns) is attempted candidate by candidate until the node budget runs out.
// The phase-2 search orders its moves by the resulting heuristic and keeps
// an exact transposition table of states proven unsolvable within a given
// remaining depth, keyed by the full phase-2 state plus the two previous
// faces (the face-pruning context). A table entry is only stored for a
// genuinely exhaustive failure, never for a budget cut-off.

const PER_DEPTH_CAP = 60000;
const POOL_KEEP = 60000;
const PHASE1_EXTRA_DEPTH = 15;

const TT_SIZE = 1 << 21;
const ttKey = new Float64Array(TT_SIZE).fill(-1);
const ttVal = new Int8Array(TT_SIZE).fill(-1);
let aborted = false;

function ttGet(key) {
  let i = key % TT_SIZE;
  for (let p = 0; p < 64; p++) {
    const k = ttKey[i];
    if (k === -1) return -1;
    if (k === key) return ttVal[i];
    i = (i + 1) & (TT_SIZE - 1);
  }
  return -1;
}
function ttPut(key, rem) {
  let i = key % TT_SIZE;
  for (let p = 0; p < 64; p++) {
    const k = ttKey[i];
    if (k === -1 || k === key) {
      ttKey[i] = key;
      if (rem > ttVal[i]) ttVal[i] = rem;
      return;
    }
    i = (i + 1) & (TT_SIZE - 1);
  }
}

function enumeratePhase1(state, t, f, s, remaining, path, prevFace, prevPrevFace, out, counter, limit, order) {
  if (counter.n >= limit) return;
  counter.n++;
  if (remaining === 0) {
    if (t === 0 && f === 0 && s === GOAL_SLICE) {
      const after = coordsAfterPath(state, path);
      const h2 = Math.max(CP_SP[after.cp * 24 + after.sp], E8_SP[after.e8 * 24 + after.sp]);
      out.push({ path: path.slice(), d1: path.length, h2, bound: path.length + h2, cp: after.cp, e8: after.e8, sp: after.sp });
    }
    return;
  }
  const h = Math.max(TW_SL[t * 495 + s], FL_SL[f * 495 + s]);
  if (h > remaining) return;
  if (t === 0 && f === 0 && s === GOAL_SLICE) return; // at goal early: extending only lengthens
  for (let k = 0; k < 18; k++) {
    const m = order[k];
    const face = FACE_OF(m);
    if (face === prevFace) continue;
    if (face === prevPrevFace && OPPOSITE_FACE[face] === prevFace) continue;
    path.push(m);
    enumeratePhase1(
      state,
      TW_MV[t * 18 + m], FL_MV[f * 18 + m], SL_MV[s * 18 + m],
      remaining - 1, path, face, prevFace, out, counter, limit, order,
    );
    path.pop();
    if (out.length >= PER_DEPTH_CAP || counter.n >= limit) return;
  }
}

// Scratch space for phase-2 move ordering (at most 10 candidate moves per
// depth; depth-indexed, because the search recurses and a child's ordering
// must never overwrite its parent's mid-loop).
const C_DEPTH = 32;
const cM = new Int32Array(10 * C_DEPTH), cH = new Int32Array(10 * C_DEPTH);
const cCp = new Int32Array(10 * C_DEPTH), cE8 = new Int32Array(10 * C_DEPTH);
const cSp = new Int32Array(10 * C_DEPTH), cF = new Int32Array(10 * C_DEPTH);

function searchPhase2(cp, e8, sp, cap, path, prevFace, prevPrevFace, counter, limit, depth) {
  if (counter.n >= limit) { aborted = true; return false; }
  counter.n++;
  if (cp === 0 && e8 === 0 && sp === 0) return true;
  const key = ((cp * 40320 + e8) * 24 + sp) * 36 + (prevFace + 1) * 6 + (prevPrevFace + 1);
  if (ttGet(key) >= cap) return false;
  // Exact table first: a state within SUF_DEPTH of solved ends the search
  // here with its suffix rebuilt greedily; anything outside the table is
  // at least SUF_DEPTH + 1 away, which sharpens the lower bound.
  const code = (cp * 40320 + e8) * 24 + sp;
  const td = sufGet(code);
  if (td !== -1) {
    if (td > cap) { if (!aborted) ttPut(key, cap); return false; }
    const suf = buildSuffix(cp, e8, sp, td, prevFace, prevPrevFace);
    if (suf) { for (const m of suf) path.push(m); return true; }
  }
  const h = Math.max(CP_SP[cp * 24 + sp], E8_SP[e8 * 24 + sp], td === -1 ? SUF_DEPTH + 1 : td);
  if (h > cap) { if (!aborted) ttPut(key, cap); return false; }
  const B = depth * 10;
  let n = 0;
  for (let k = 0; k < 10; k++) {
    const m = PHASE2_TURNS[k];
    const face = FACE_OF(m);
    if (face === prevFace) continue;
    if (face === prevPrevFace && OPPOSITE_FACE[face] === prevFace) continue;
    const ncp = CP_MV[cp * 18 + m], ne8 = E8_MV[e8 * 18 + m], nsp = SP_MV[sp * 18 + m];
    cM[B + n] = m; cCp[B + n] = ncp; cE8[B + n] = ne8; cSp[B + n] = nsp; cF[B + n] = face;
    cH[B + n] = Math.max(CP_SP[ncp * 24 + nsp], E8_SP[ne8 * 24 + nsp]);
    n++;
  }
  // Insertion sort of the candidates by (heuristic, move); cheapest first.
  for (let i = 1; i < n; i++) {
    const m = cM[B + i], hh = cH[B + i], a = cCp[B + i], b = cE8[B + i], c = cSp[B + i], f = cF[B + i];
    let j = i - 1;
    while (j >= 0 && (cH[B + j] > hh || (cH[B + j] === hh && cM[B + j] > m))) {
      cM[B + j + 1] = cM[B + j]; cH[B + j + 1] = cH[B + j]; cCp[B + j + 1] = cCp[B + j];
      cE8[B + j + 1] = cE8[B + j]; cSp[B + j + 1] = cSp[B + j]; cF[B + j + 1] = cF[B + j];
      j--;
    }
    cM[B + j + 1] = m; cH[B + j + 1] = hh; cCp[B + j + 1] = a; cE8[B + j + 1] = b; cSp[B + j + 1] = c; cF[B + j + 1] = f;
  }
  for (let i = 0; i < n; i++) {
    path.push(cM[B + i]);
    if (searchPhase2(cCp[B + i], cE8[B + i], cSp[B + i], cap - 1, path, cF[B + i], prevFace, counter, limit, depth + 1)) return true;
    path.pop();
    if (counter.n >= limit) { aborted = true; return false; }
  }
  if (!aborted) ttPut(key, cap);
  return false;
}

/**
 * One two-phase pass over a cube. `maxLen` caps the total length looked for
 * (solutions of that length or longer are useless to the caller); `orderIdx`
 * picks the phase-1 move order so a second pass explores different routes.
 * Returns the best solution found in this pass (or null) and nodes spent.
 */
function twoPhase(state, budget, maxLen, orderIdx) {
  const counter = { n: 0 };
  aborted = false;
  ttKey.fill(-1);
  ttVal.fill(-1);
  const enumLimit = Math.floor(budget * 0.5);
  const t0 = twistCoord(state), f0 = flipCoord(state), s0 = sliceCoord(state);
  const h0 = Math.max(TW_SL[t0 * 495 + s0], FL_SL[f0 * 495 + s0]);
  const order = orderIdx === 0 ? ORDER_FWD : orderIdx === 1 ? ORDER_REV : ORDER_MID;
  const seen = new Set();
  let pool = [];
  for (let d1 = h0; d1 <= h0 + PHASE1_EXTRA_DEPTH; d1++) {
    const found = [];
    enumeratePhase1(state, t0, f0, s0, d1, [], -1, -1, found, counter, enumLimit, order);
    for (const cand of found) {
      const k = cand.path.join(',');
      if (seen.has(k)) continue;
      seen.add(k);
      pool.push(cand);
    }
    if (counter.n >= enumLimit) break;
  }
  pool.sort((a, b) =>
    a.bound - b.bound || a.h2 - b.h2 || a.d1 - b.d1 ||
    (a.path.join(',') < b.path.join(',') ? -1 : 1));
  if (pool.length > POOL_KEEP) pool.length = POOL_KEEP;
  let best = null;
  for (const cand of pool) {
    if (counter.n >= budget) break;
    const limit = best ? best.length : maxLen;
    if (limit && cand.bound >= limit) break;
    const capLimit = Math.min((limit ? limit - 1 : 24) - cand.d1, cand.h2 + 10);
    if (capLimit < cand.h2) continue;
    const prevFace = cand.d1 ? FACE_OF(cand.path[cand.d1 - 1]) : -1;
    const prevPrevFace = cand.d1 > 1 ? FACE_OF(cand.path[cand.d1 - 2]) : -1;
    for (let cap = cand.h2; cap <= capLimit; cap++) {
      const tail = [];
      if (searchPhase2(cand.cp, cand.e8, cand.sp, cap, tail, prevFace, prevPrevFace, counter, budget, 0)) {
        const total = cand.path.concat(tail);
        if (!best || total.length < best.length) best = total;
        break;
      }
      if (counter.n >= budget) break;
    }
  }
  return { moves: best, spent: counter.n };
}

// ---------------------------------------------------------------- whole-cube rotations
// Four rotations, each as a facelet permutation plus a face-letter map, both
// derived from the cube's 3D geometry and verified against the kit's own
// Cube class: rotating a scramble and rotating its solution solves the
// rotated cube, on every practice instance, and the move mapping round-trips.
// A: quarter turn about the front axis (L/R faces become the U/D axis).
// B: quarter turn about the right axis (F/B faces become the U/D axis).
// C, D: third turns about the URF-DBL body diagonal, both directions.
// A rotation changes which axis the two-phase subgroup is built on, so the
// same cube gets a genuinely different search; a move's power is unchanged
// by a rotation, only its face is relabelled.

const FACES = 'URFDLB';
const ROTATIONS = [
  {
    perm: [11, 14, 17, 10, 13, 16, 9, 12, 15, 29, 32, 35, 28, 31, 34, 27, 30, 33, 20, 23, 26, 19, 22, 25, 18, 21, 24, 38, 41, 44, 37, 40, 43, 36, 39, 42, 2, 5, 8, 1, 4, 7, 0, 3, 6, 51, 48, 45, 52, 49, 46, 53, 50, 47],
    letter: [1, 3, 2, 4, 0, 5],
  },
  {
    perm: [53, 52, 51, 50, 49, 48, 47, 46, 45, 11, 14, 17, 10, 13, 16, 9, 12, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 19, 20, 21, 22, 23, 24, 25, 26, 42, 39, 36, 43, 40, 37, 44, 41, 38, 35, 34, 33, 32, 31, 30, 29, 28, 27],
    letter: [5, 1, 0, 2, 4, 3],
  },
  {
    perm: [24, 21, 18, 25, 22, 19, 26, 23, 20, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 12, 9, 16, 13, 10, 17, 14, 11, 51, 48, 45, 52, 49, 46, 53, 50, 47, 27, 28, 29, 30, 31, 32, 33, 34, 35, 38, 41, 44, 37, 40, 43, 36, 39, 42],
    letter: [2, 0, 1, 5, 3, 4],
  },
  {
    perm: [17, 16, 15, 14, 13, 12, 11, 10, 9, 20, 23, 26, 19, 22, 25, 18, 21, 24, 2, 5, 8, 1, 4, 7, 0, 3, 6, 36, 37, 38, 39, 40, 41, 42, 43, 44, 51, 48, 45, 52, 49, 46, 53, 50, 47, 29, 32, 35, 28, 31, 34, 27, 30, 33],
    letter: [1, 2, 0, 4, 5, 3],
  },
];

/** The facelet string of the cube after applying rotation `rot`. */
function rotateFacelets(text, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[rot.perm[i]] = FACES[rot.letter[FACES.indexOf(text[i])]];
  return out.join('');
}

/** Map a solution of the rotated cube back to a solution of the cube itself. */
function unrotateMoves(moves, rot) {
  const inv = new Array(6);
  for (let f = 0; f < 6; f++) inv[rot.letter[f]] = f;
  return moves.map((m) => inv[FACE_OF(m)] * 3 + (m % 3));
}

// ---------------------------------------------------------------- solve one cube
// Passes share one node budget; unspent budget rolls forward. The base pass
// runs first; the inverse, the third move order and the four rotations run
// only while the best answer so far is longer than 18 moves, and each of
// them only looks for something strictly shorter. A rotation pass can only
// replace the incumbent with a shorter answer.

const PASS_BASE = 32_000_000;
const PASS_INVERSE = 24_000_000;
const PASS_THIRD = 16_000_000;
const PASS_ROTATION = 6_000_000;
const NODE_BUDGET_PER_CUBE = PASS_BASE + PASS_INVERSE + PASS_THIRD + 4 * PASS_ROTATION;

function solveCube(state, totalBudget) {
  initTables();
  let remaining = totalBudget;
  let best = null;
  const keep = (moves) => {
    if (moves && (!best || moves.length < best.length)) best = moves;
  };
  const runPass = (alloc, fn) => {
    if (remaining <= 0) return;
    const budget = Math.min(alloc, remaining);
    const result = fn(budget);
    remaining -= result.spent;
    return result.moves;
  };
  keep(runPass(PASS_BASE, (b) => twoPhase(state, b, null, 0)));
  if (!best || best.length > 18) {
    const inv = runPass(PASS_INVERSE, (b) => twoPhase(invertState(state), b, best ? best.length : null, 1));
    if (inv) keep(invertMoves(inv));
  }
  if (!best || best.length > 18) {
    keep(runPass(PASS_THIRD, (b) => twoPhase(state, b, best ? best.length : null, 2)));
  }
  if (!best || best.length > 18) {
    for (let r = 0; r < ROTATIONS.length; r++) {
      if (best && best.length <= 18) break;
      if (remaining <= 2000) break;
      const rot = ROTATIONS[r];
      const facelets = rotateFacelets(state.facelets, rot);
      const alt = runPass(PASS_ROTATION, (b) => twoPhase(fromFacelets(facelets), b, best ? best.length : null, r % 3));
      if (alt) keep(unrotateMoves(alt, rot));
    }
  }
  if (!best && remaining > 2000) {
    keep(runPass(remaining, (b) => twoPhase(state, b, null, 1)));
  }
  return best ?? [];
}

// ---------------------------------------------------------------- entry point

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

initTables();
for (const id of readdirSync(INPUT_DIR).sort()) {
  let solution = [];
  try {
    const facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8');
    const state = fromFacelets(facelets);
    state.facelets = facelets.trim();
    solution = solveCube(state, NODE_BUDGET_PER_CUBE);
  } catch {
    solution = [];
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), solution.map(turnName).join(' ') + '\n');
}
