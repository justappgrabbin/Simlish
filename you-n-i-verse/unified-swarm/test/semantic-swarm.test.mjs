import test from 'node:test';
import assert from 'node:assert/strict';
import {createUnifiedSwarm, UnifiedSwarm} from '../src/unified-swarm.mjs';
import {SemanticSwarm, GATE_DIMENSION, AXIS} from '../src/semantic-swarm-adapter.mjs';
import {sixForGate} from '../vendor/pass05/king-wen-fuxi-map.mjs';

// existing primitive formations, formed by the existing Pass05 kernel
const FORMS = [
  {name: 'double', steps: [{id: 'k', op: 'const', args: [], value: 2}, {id: 'o', op: 'mul', args: ['x', 'k']}]},
  {name: 'plus3', steps: [{id: 'k', op: 'const', args: [], value: 3}, {id: 'o', op: 'add', args: ['x', 'k']}]},
  {name: 'minus1', steps: [{id: 'k', op: 'const', args: [], value: 1}, {id: 'o', op: 'sub', args: ['x', 'k']}]},
  {name: 'halve', steps: [{id: 'k', op: 'const', args: [], value: 2}, {id: 'o', op: 'div', args: ['x', 'k']}]},
];
function build(gates, seed = 3) {
  const u = createUnifiedSwarm();
  for (const f of FORMS) u.form({name: f.name, inputs: ['x'], steps: f.steps, output: 'o', ontology: {status: 'primitive'}});
  const s = new SemanticSwarm(u, {seed});
  gates.forEach((g, i) => s.addBeing({id: `g${g}`, gate: g, formation: FORMS[i % FORMS.length].name, x: 0, y: 0}));
  return s;
}
const ALL = Array.from({length: 64}, (_, i) => i + 1);

test('identity is preserved across dimensional views', () => {
  const s = build([1, 2, 3]);
  for (const d of ['Movement', 'Evolution', 'Being', 'Design', 'Space']) {
    const v = s.view('g3', d);
    assert.equal(v.id, 'g3'); assert.equal(v.gate, 3); assert.equal(v.six, sixForGate(3)); assert.equal(v.native, GATE_DIMENSION[3]);
  }
});

test('dimensional switching changes which contacts qualify, per dimension', () => {
  const s = build([1]);
  assert.deepEqual(s.view('g1', 'Being').qualifiesLines, [1, 2, 3]);
  assert.deepEqual(s.view('g1', 'Space').qualifiesLines, [4, 5, 6]);
  assert.deepEqual(s.view('g1', 'Design').qualifiesLines, [1, 2, 3, 4, 5, 6]);
});

test('contact qualification: only one-moving-line contacts the initiator\'s dimension admits', () => {
  const s = build(ALL);
  const cs = s.contacts();
  assert.ok(cs.length > 0);
  for (const c of cs) {
    const a = s.beings.get(c.a), b = s.beings.get(c.b), x = a.six ^ b.six;
    assert.equal(x & (x - 1), 0, 'exactly one line differs');
    const axis = AXIS[a.dimension];
    if (axis === 'vertical') assert.ok(c.line <= 3); if (axis === 'horizontal') assert.ok(c.line >= 4);
  }
  // a pair two lines apart never qualifies
  const two = ALL.flatMap(a => ALL.map(b => [a, b])).find(([a, b]) => { const x = sixForGate(a) ^ sixForGate(b); return x && (x & (x - 1)) && !((x & (x - 1)) & ((x & (x - 1)) - 1)); });
  assert.equal(s.qualify(`g${two[0]}`, `g${two[1]}`).ok, false);
});

test('composition forms a real executable capability from two existing formations', async () => {
  const s = build(ALL);
  const c = s.contacts()[0], name = s.compose(c.a, c.b);
  const A = s.beings.get(c.a).formation, B = s.beings.get(c.b).formation;
  const a = (await s.u.executeFormation(A, {x: 5})).value, ab = (await s.u.executeFormation(B, {x: a})).value;
  assert.equal((await s.u.executeFormation(name, {x: 5})).value, ab);
});

test('execution changes observable world state and leaves a receipt', async () => {
  const s = build(ALL); s.world.value = 1;
  const r = await s.step(40);
  assert.equal(r.status, 'executed'); assert.notEqual(r.after, r.before); assert.equal(s.world.value, r.after);
  assert.equal(s.u.receipts.at(-1).status, 'executed'); assert.equal(s.u.receipts.at(-1).seq, r.receipt);
});

test('adaptation: feedback changes later choices and the swarm settles near the target', async () => {
  const s = build(ALL, 11); const target = 40; s.world.value = 1;
  const picks = [];
  for (let i = 0; i < 300; i++) { const r = await s.step(target); picks.push(r.contact); }
  const err = xs => xs.reduce((t, v) => t + Math.abs(target - v), 0) / xs.length;
  const early = err(s.world.history.slice(0, 30)), late = err(s.world.history.slice(-30));
  assert.ok(Math.max(...s.weights.values()) > 0, 'some contact earned positive weight from outcomes');
  assert.ok(new Set(picks.slice(-30)).size < new Set(picks.slice(0, 30)).size, 'choices concentrate after feedback');
  assert.ok(late < early, `late mean error ${late.toFixed(1)} < early ${early.toFixed(1)}`);
});

test('persistence: composed formations and receipts survive restore', async () => {
  const s = build(ALL); s.world.value = 2; const r = await s.step(30);
  const snap = s.snapshot(), u2 = UnifiedSwarm.restore(snap.unified);
  assert.equal(u2.receipts.length, s.u.receipts.length);
  assert.equal((await u2.executeFormation(r.capability, {x: 2})).value, r.after);
  assert.deepEqual(snap.beings.map(b => b.id), [...s.beings.keys()]);
});
