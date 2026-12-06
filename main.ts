// Rubik's Cube solver (make.fun rubiks-cube-solver-01).
// Two-phase solver (Kociemba's algorithm) with an extended deterministic
// search: phase 1 reduces the cube to the G1 subgroup, phase 2 finishes it,
// and the pair is optimised jointly over increasing total length, on both the
// cube and its inverse. All search budgets are node counts, never the clock,
// so two runs of the program write byte-identical output.
//
// Written from the published description of the two-phase algorithm.
// Cube conventions are Kociemba's: corners URF UFL ULB UBR DFR DLF DBL DRB,
// edges UR UF UL UB DR DF DL DB FR FL BL BR, facelet string in the order
// U R F D L B, nine facelets per face.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cubie cube: cp/co (8 corners), ep/eo (12 edges).
// ---------------------------------------------------------------------------

// The six clockwise quarter turns as cubie permutations (the physical cube).
const BASIC_CP = [
  [3, 0, 1, 2, 4, 5, 6, 7], // U
  [4, 1, 2, 0, 7, 5, 6, 3], // R
  [1, 5, 2, 3, 0, 4, 6, 7], // F
  [0, 1, 2, 3, 5, 6, 7, 4], // D
  [0, 2, 6, 3, 4, 1, 5, 7], // L
  [0, 1, 3, 7, 4, 5, 2, 6], // B
];
const BASIC_CO = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const BASIC_EP = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], // U
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], // R
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], // F
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], // D
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], // L
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], // B
];
const BASIC_EO = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

// Facelet indices of each corner/edge position (Kociemba's net).
const F = (face, n) => 9 * face + n - 1;
const CORNER_FACELET = [
  [F(0, 9), F(1, 1), F(2, 3)], [F(0, 7), F(2, 1), F(4, 3)],
  [F(0, 1), F(4, 1), F(5, 3)], [F(0, 3), F(5, 1), F(1, 3)],
  [F(3, 3), F(2, 9), F(1, 7)], [F(3, 1), F(4, 9), F(2, 7)],
  [F(3, 7), F(5, 9), F(4, 7)], [F(3, 9), F(1, 9), F(5, 7)],
];
const EDGE_FACELET = [
  [F(0, 6), F(1, 2)], [F(0, 8), F(2, 2)], [F(0, 4), F(4, 2)], [F(0, 2), F(5, 2)],
  [F(3, 6), F(1, 8)], [F(3, 2), F(2, 8)], [F(3, 4), F(4, 8)], [F(3, 8), F(5, 8)],
  [F(2, 6), F(1, 4)], [F(2, 4), F(4, 6)], [F(5, 6), F(4, 4)], [F(5, 4), F(1, 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
const FACE_LETTERS = 'URFDLB';

function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const c1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const c2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = 0;
    while (j < 8 && !(CORNER_COLOR[j][0] === s[CORNER_FACELET[i][ori]] && CORNER_COLOR[j][1] === c1 && CORNER_COLOR[j][2] === c2)) j++;
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = 0, o = 0;
    while (j < 12 && !(EDGE_COLOR[j][0] === a && EDGE_COLOR[j][1] === b)) j++;
    if (j === 12) { j = 0; while (!(EDGE_COLOR[j][0] === b && EDGE_COLOR[j][1] === a)) j++; o = 1; }
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

// Apply basic move `face` (0..5, clockwise quarter) to a cubie cube in place.
function applyBasic(c, face) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const mcp = BASIC_CP[face], mco = BASIC_CO[face], mep = BASIC_EP[face], meo = BASIC_EO[face];
  for (let i = 0; i < 8; i++) { const f = mcp[i]; cp[i] = c.cp[f]; co[i] = (c.co[f] + mco[i]) % 3; }
  for (let i = 0; i < 12; i++) { const f = mep[i]; ep[i] = c.ep[f]; eo[i] = (c.eo[f] + meo[i]) % 2; }
  c.cp = cp; c.co = co; c.ep = ep; c.eo = eo;
}

// Move number m = face*3 + power (0 quarter, 1 half, 2 counter-quarter).
function applyMove(c, m) {
  const face = (m / 3) | 0, p = m % 3;
  for (let k = 0; k <= p; k++) applyBasic(c, face);
}

function cloneCube(c) {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}

function inverseCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}

function isSolved(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Coordinates. Each coordinate is read off a cubie cube; move tables are built
// by applying the 18 moves to one representative cube per coordinate value,
// so every table is consistent with the cubie model by construction.
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk = (n, k) => (k < 0 || k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k]));

function getTwist(c) {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + c.co[i];
  return t;
}
function getFlip(c) {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + c.eo[i];
  return f;
}
// Occupancy mask of the four slice edges (values 8..11) over the 12 slots.
function sliceMask(c) {
  let m = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) m |= 1 << i;
  return m;
}
const MASK_TO_RANK = new Int16Array(4096).fill(-1);
const RANK_TO_MASK = new Int16Array(495);
{
  let r = 0;
  for (let m = 0; m < 4096; m++) {
    let bits = 0;
    for (let x = m; x; x >>= 1) bits += x & 1;
    if (bits === 4) { MASK_TO_RANK[m] = r; RANK_TO_MASK[r] = m; r++; }
  }
}
const SLICE_GOAL = MASK_TO_RANK[0b111100000000]; // slice edges in slots 8..11
function getSlice(c) { return MASK_TO_RANK[sliceMask(c)]; }

function permRank(p, n) {
  let r = 0;
  for (let i = 0; i < n - 1; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    r += cnt * FACT[n - 1 - i];
  }
  return r;
}
function getCornerPerm(c) { return permRank(c.cp, 8); }
function getUDEdgePerm(c) { return permRank(c.ep.slice(0, 8), 8); }
function getSlicePerm(c) {
  return permRank([c.ep[8] - 8, c.ep[9] - 8, c.ep[10] - 8, c.ep[11] - 8], 4);
}

// Representative cubes: one per coordinate value.
function twistRep(t) {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co, ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0) };
}
function flipRep(f) {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = f & 1; sum += eo[i]; f >>= 1; }
  eo[11] = sum % 2;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo };
}
function sliceRep(rank) {
  const mask = RANK_TO_MASK[rank];
  const ep = new Array(12);
  let s = 8, o = 0;
  for (let i = 0; i < 12; i++) ep[i] = (mask >> i) & 1 ? s++ : o++;
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep, eo: new Array(12).fill(0) };
}
function permRep(rank, n, base) {
  const p = new Array(n);
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const idx = (rank / f) | 0;
    rank -= idx * f;
    p[i] = avail.splice(idx, 1)[0] + base;
  }
  return p;
}
function cornerPermRep(r) {
  return { cp: permRep(r, 8, 0), co: new Array(8).fill(0), ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: new Array(12).fill(0) };
}
function udEdgePermRep(r) {
  const ep = permRep(r, 8, 0).concat([8, 9, 10, 11]);
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep, eo: new Array(12).fill(0) };
}
function slicePermRep(r) {
  const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permRep(r, 4, 8));
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: new Array(8).fill(0), ep, eo: new Array(12).fill(0) };
}

function buildMoveTable(size, rep, get) {
  const tab = new Uint16Array(size * 18);
  for (let v = 0; v < size; v++) {
    for (let m = 0; m < 18; m++) {
      const c = rep(v);
      applyMove(c, m);
      tab[v * 18 + m] = get(c);
    }
  }
  return tab;
}

const twistMove = buildMoveTable(2187, twistRep, getTwist);
const flipMove = buildMoveTable(2048, flipRep, getFlip);
const sliceMove = buildMoveTable(495, sliceRep, getSlice);
const cornMove = buildMoveTable(40320, cornerPermRep, getCornerPerm);
const edgeMove = buildMoveTable(40320, udEdgePermRep, getUDEdgePerm);
const slicePermMove = buildMoveTable(24, slicePermRep, getSlicePerm);

// ---------------------------------------------------------------------------
// Pruning tables: breadth-first distances, generated once and shared by all
// cubes of the set. Phase 1 pairs each orientation coordinate with the slice
// coordinate; phase 2 pairs each permutation coordinate with the slice
// permutation, over the ten G1 moves only.
// ---------------------------------------------------------------------------

function buildPrunePairs(sizeA, sizeB, moveA, moveB, moves) {
  const tab = new Uint8Array(sizeA * sizeB).fill(255);
  const start = 0 * sizeB + 0; // solved pair is (0,0) for phase 2 tables
  tab[start] = 0;
  const queue = new Int32Array(sizeA * sizeB);
  let qh = 0, qt = 0;
  queue[qt++] = start;
  while (qh < qt) {
    const cur = queue[qh++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = tab[cur] + 1;
    for (const m of moves) {
      const na = moveA[a * 18 + m], nb = moveB[b * 18 + m];
      const ni = na * sizeB + nb;
      if (tab[ni] === 255) { tab[ni] = d; queue[qt++] = ni; }
    }
  }
  return tab;
}

const ALL_MOVES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16]; // U U2 U' D D2 D' R2 F2 L2 B2

// Phase 1 tables need the BFS root at (0, SLICE_GOAL), so they get their own
// builder with an explicit root pair.
function buildPruneP1(sizeA, moveA, rootB) {
  const sizeB = 495;
  const tab = new Uint8Array(sizeA * sizeB).fill(255);
  const start = 0 * sizeB + rootB;
  tab[start] = 0;
  const queue = new Int32Array(sizeA * sizeB);
  let qh = 0, qt = 0;
  queue[qt++] = start;
  while (qh < qt) {
    const cur = queue[qh++];
    const a = (cur / sizeB) | 0, b = cur % sizeB;
    const d = tab[cur] + 1;
    for (let m = 0; m < 18; m++) {
      const ni = moveA[a * 18 + m] * sizeB + sliceMove[b * 18 + m];
      if (tab[ni] === 255) { tab[ni] = d; queue[qt++] = ni; }
    }
  }
  return tab;
}

const pruneTwist = buildPruneP1(2187, twistMove, SLICE_GOAL);
const pruneFlip = buildPruneP1(2048, flipMove, SLICE_GOAL);
const pruneCorn = buildPrunePairs(40320, 24, cornMove, slicePermMove, G1_MOVES);
const pruneEdge = buildPrunePairs(40320, 24, edgeMove, slicePermMove, G1_MOVES);

// ---------------------------------------------------------------------------
// Search. Phase 1 (IDA* over twist/flip/slice) drives the cube into G1; at a
// G1 node the phase-2 coordinates are read off the cubie cube and phase 2
// (IDA* over the G1 moves) finishes optimally for that prefix. An outer loop
// bids the total length down from the first solution found, per variant
// (the cube, then its inverse), until the node budget for the cube runs out.
// ---------------------------------------------------------------------------

const BUDGET_OUT = { marker: 'budget' };
let nodesLeft = 0;

// Axis of each face: U/D = 0, R/L = 1, F/B = 2. Opposite faces share an axis
// and commute, so a canonical order (lower face index first) loses nothing.
const FACE_AXIS = [0, 1, 2, 0, 1, 2];

function solvePhase2(corn, edge, sp, maxDepth, movesOut, prevFace) {
  // IDA*: returns the length of the shortest G1 completion, or -1.
  const h0 = Math.max(pruneCorn[corn * 24 + sp], pruneEdge[edge * 24 + sp]);
  for (let bound = h0; bound <= maxDepth; bound++) {
    let r;
    try {
      r = dfs2(corn, edge, sp, 0, bound, prevFace, movesOut);
    } catch (e) {
      if (e === ATTEMPT_OUT) return -1;
      throw e;
    }
    if (r >= 0) return r;
    if (nodesLeft <= 0) return -1;
  }
  return -1;
}

function dfs2(corn, edge, sp, depth, bound, prevFace, movesOut) {
  if (--nodesLeft < 0) throw BUDGET_OUT;
  if (--attemptLeft < 0) throw ATTEMPT_OUT;
  if (corn === 0 && edge === 0 && sp === 0) return depth;
  const h = Math.max(pruneCorn[corn * 24 + sp], pruneEdge[edge * 24 + sp]);
  if (depth + h > bound) return -1;
  const prevAxis = prevFace < 0 ? -1 : FACE_AXIS[prevFace];
  for (let gi = 0; gi < G1_MOVES.length; gi++) {
    const m = G1_MOVES[gi];
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (FACE_AXIS[face] === prevAxis && face < prevFace) continue;
    movesOut[depth] = m;
    const r = dfs2(
      cornMove[corn * 18 + m], edgeMove[edge * 18 + m], slicePermMove[sp * 18 + m],
      depth + 1, bound, face, movesOut);
    if (r >= 0) return r;
  }
  return -1;
}

// Phase-1 DFS with an exact depth bound; on reaching G1 it tries phase 2
// within the total-length cap and throws FOUND with the full move list.
const FOUND = { marker: 'found' };
let foundMoves = null;

function dfs1(twist, flip, slice, depth, bound, maxTotal, prevFace, moves, startCube) {
  if (--nodesLeft < 0) throw BUDGET_OUT;
  if (twist === 0 && flip === 0 && slice === SLICE_GOAL) {
    // In G1: read the phase-2 coordinates off the cubie cube.
    const c = cloneCube(startCube);
    for (let i = 0; i < depth; i++) applyMove(c, moves[i]);
    const corn = getCornerPerm(c), edge = getUDEdgePerm(c), sp = getSlicePerm(c);
    const h2 = Math.max(pruneCorn[corn * 24 + sp], pruneEdge[edge * 24 + sp]);
    if (depth + h2 <= maxTotal) {
      const out = new Array(24);
      const d2 = solvePhase2(corn, edge, sp, maxTotal - depth, out, prevFace);
      if (d2 >= 0) {
        foundMoves = moves.slice(0, depth).concat(out.slice(0, d2));
        throw FOUND;
      }
    }
    return;
  }
  if (depth >= bound) return;
  const h = Math.max(pruneTwist[twist * 495 + slice], pruneFlip[flip * 495 + slice]);
  if (depth + h > bound) return;
  const prevAxis = prevFace < 0 ? -1 : FACE_AXIS[prevFace];
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (FACE_AXIS[face] === prevAxis && face < prevFace) continue;
    moves[depth] = m;
    dfs1(
      twistMove[twist * 18 + m], flipMove[flip * 18 + m], sliceMove[slice * 18 + m],
      depth + 1, bound, maxTotal, face, moves, startCube);
  }
}

// Improvement search, min2phase-style: phase-1 prefixes are enumerated by
// increasing depth level; at every G1 node, if the phase-2 lower bound
// leaves room under the current best total, phase 2 is solved optimally
// within that room (with a per-attempt node cap, so hopeless prefixes fail
// fast) and any improvement is kept, tightening the room for the rest. The
// search runs on the cube and then on its inverse, whose solutions invert
// back to the original cube at the same length.
let enumBest = null;
let enumBestLen = 0;
let attemptLeft = Number.MAX_SAFE_INTEGER;
const ATTEMPT_OUT = { marker: 'attempt' };

function dfs1Level(twist, flip, slice, depth, bound, prevFace, moves, startCube) {
  if (--nodesLeft < 0) throw BUDGET_OUT;
  if (twist === 0 && flip === 0 && slice === SLICE_GOAL) {
    const c = cloneCube(startCube);
    for (let i = 0; i < depth; i++) applyMove(c, moves[i]);
    const corn = getCornerPerm(c), edge = getUDEdgePerm(c), sp = getSlicePerm(c);
    const h2 = Math.max(pruneCorn[corn * 24 + sp], pruneEdge[edge * 24 + sp]);
    if (depth + h2 < enumBestLen) {
      const out = new Array(28);
      const savedAttempt = attemptLeft;
      attemptLeft = 150000;
      let d2 = -1;
      try {
        d2 = solvePhase2(corn, edge, sp, enumBestLen - 1 - depth, out, prevFace);
      } catch (e) {
        if (e !== ATTEMPT_OUT) throw e;
      }
      attemptLeft = savedAttempt;
      if (d2 >= 0 && depth + d2 < enumBestLen) {
        enumBest = moves.slice(0, depth).concat(out.slice(0, d2));
        enumBestLen = depth + d2;
      }
    }
    return;
  }
  if (depth >= bound) return;
  const h = Math.max(pruneTwist[twist * 495 + slice], pruneFlip[flip * 495 + slice]);
  if (depth + h > bound) return;
  const prevAxis = prevFace < 0 ? -1 : FACE_AXIS[prevFace];
  // Visit children in order of their own lower bound, so promising prefixes
  // (and the improvements that tighten later phase-2 attempts) come first.
  const cand = [];
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === prevFace) continue;
    if (FACE_AXIS[face] === prevAxis && face < prevFace) continue;
    const nt = twistMove[twist * 18 + m], nf = flipMove[flip * 18 + m], ns = sliceMove[slice * 18 + m];
    const nh = Math.max(pruneTwist[nt * 495 + ns], pruneFlip[nf * 495 + ns]);
    if (depth + 1 + nh <= bound) cand.push([nh, m, nt, nf, ns]);
  }
  cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  for (const [, m, nt, nf, ns] of cand) {
    moves[depth] = m;
    dfs1Level(nt, nf, ns, depth + 1, bound, (m / 3) | 0, moves, startCube);
  }
}

// Best solution for `cube` strictly shorter than capLen, or null.
function improveVariant(cube, capLen) {
  const t0 = getTwist(cube), f0 = getFlip(cube), s0 = getSlice(cube);
  const h1 = Math.max(pruneTwist[t0 * 495 + s0], pruneFlip[f0 * 495 + s0]);
  enumBest = null;
  enumBestLen = capLen;
  const moves = new Array(32);
  for (let b1 = h1; b1 <= h1 + 5 && nodesLeft > 0; b1++) {
    try {
      dfs1Level(t0, f0, s0, 0, b1, -1, moves, cube);
    } catch (e) {
      if (e !== BUDGET_OUT) throw e;
      break;
    }
  }
  return enumBest;
}

// First solution, no length cap pressure: phase 1 at its own IDA* bound,
// then phase 2 at its own. Fast; banks a valid answer for the cube.
function greedySolve(cube) {
  const t0 = getTwist(cube), f0 = getFlip(cube), s0 = getSlice(cube);
  const h1 = Math.max(pruneTwist[t0 * 495 + s0], pruneFlip[f0 * 495 + s0]);
  const moves = new Array(32);
  for (let b1 = h1; b1 <= 20; b1++) {
    try {
      dfs1(t0, f0, s0, 0, b1, 30, -1, moves, cube);
    } catch (e) {
      if (e === FOUND) return foundMoves;
      throw e;
    }
  }
  return null;
}

function invertMoves(moves) {
  const invP = [2, 1, 0];
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + invP[m % 3];
  }
  return out;
}

// Merge adjacent turns of one face (can occur at the phase boundary).
function mergeAdjacent(moves) {
  const quarters = [1, 2, 3];
  const out = [];
  for (const m of moves) {
    const face = (m / 3) | 0, q = quarters[m % 3];
    const last = out[out.length - 1];
    if (last && ((last / 3) | 0) === face) {
      const sum = (quarters[last % 3] + q) % 4;
      out.pop();
      if (sum === 1) out.push(face * 3);
      else if (sum === 2) out.push(face * 3 + 1);
      else if (sum === 3) out.push(face * 3 + 2);
    } else out.push(m);
  }
  return out;
}

const PER_CUBE_BUDGET = 9000000;

function solveCube(cube) {
  if (isSolved(cube)) return [];
  let best = null;
  nodesLeft = PER_CUBE_BUDGET;
  attemptLeft = Number.MAX_SAFE_INTEGER;
  try {
    best = greedySolve(cube);
  } catch (e) {
    if (e !== BUDGET_OUT) throw e;
  }
  if (!best) return null;
  best = mergeAdjacent(best);
  // Improvement: enumerate phase-1 prefixes on the cube, then on its inverse
  // (whose solutions invert back to this cube at the same length).
  const variants = [cube, inverseCube(cube)];
  for (let v = 0; v < 2 && nodesLeft > 0; v++) {
    const sol = improveVariant(variants[v], best.length);
    if (sol) {
      const mapped = mergeAdjacent(v === 1 ? invertMoves(sol) : sol);
      if (mapped.length < best.length) best = mapped;
    }
  }
  return best;
}

const moveName = (m) => FACE_LETTERS[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Entry point: one run answers every instance of the set.
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = fromFacelets(text);
  const sol = cube ? solveCube(cube) : null;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol ? sol.map(moveName).join(' ') + '\n' : '\n');
}
