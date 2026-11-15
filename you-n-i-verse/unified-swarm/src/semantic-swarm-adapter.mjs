// semantic-swarm-adapter.mjs
// ADAPTER around the existing UnifiedSwarm (unified-swarm.mjs is not modified).
// Adds what the existing swarm does not do on its own: contact discovery, contact qualification per dimension,
// composition of existing formations into new executable capabilities, execution against an observable world,
// receipts, and adaptation from feedback.
//
// Evidence status of each rule (kept explicit, see RULES below):
//   SOURCE    gate -> six lines uses the existing sixForGate (King Wen / Fu Xi lookup in vendor/pass05)
//   SOURCE    a one-line change between two hexagrams (moving line) is the documented I Ching transformation
//   SPEC      each gate's dimension comes from the gate table of the Consciousness Causal Graph spec (Base column)
//   SPEC      axis per dimension: Movement, Being vertical; Evolution, Space horizontal; Design diagonal (spec Section F)
//   USER      lines 1-3 face inward (self), lines 4-6 face outward (others)
//   PROVISIONAL  vertical axis qualifies inward-line contacts, horizontal outward-line contacts, diagonal either
//               (my pairing of the two statements above; replace when the source rule is known)
import {sixForGate} from '../vendor/pass05/king-wen-fuxi-map.mjs';

export const GATE_DIMENSION = Object.freeze({1:'Movement',2:'Movement',3:'Design',4:'Evolution',5:'Space',6:'Being',7:'Movement',8:'Movement',9:'Design',10:'Being',11:'Space',12:'Space',13:'Evolution',14:'Design',15:'Space',16:'Space',17:'Evolution',18:'Design',19:'Being',20:'Movement',21:'Design',22:'Space',23:'Evolution',24:'Evolution',25:'Evolution',26:'Design',27:'Being',28:'Being',29:'Being',30:'Space',31:'Movement',32:'Design',33:'Evolution',34:'Being',35:'Design',36:'Space',37:'Being',38:'Being',39:'Movement',40:'Design',41:'Space',42:'Design',43:'Evolution',44:'Design',45:'Design',46:'Being',47:'Evolution',48:'Design',49:'Being',50:'Design',51:'Movement',52:'Design',53:'Design',54:'Design',55:'Space',56:'Space',57:'Design',58:'Being',59:'Being',60:'Movement',61:'Evolution',62:'Space',63:'Evolution',64:'Evolution'}); // generated from the spec's gate table
export const AXIS = Object.freeze({Movement:'vertical',Being:'vertical',Evolution:'horizontal',Space:'horizontal',Design:'diagonal'});
export const RULES = Object.freeze({
  'six-lines':'SOURCE', 'moving-line':'SOURCE', 'gate-dimension':'SPEC', 'axis':'SPEC', 'inward-outward':'USER', 'axis-to-lines':'PROVISIONAL'
});
const changedLine = (a, b) => { const x = a ^ b; if (!x || (x & (x - 1))) return null; let k = 0; while (!(x >> k & 1)) k++; return k + 1; }; // 1..6, bottom = 1
const clone = v => structuredClone(v);

export class SemanticSwarm {
  constructor(unified, {seed = 1, explore = 0.15} = {}) {
    this.u = unified; this.beings = new Map(); this.weights = new Map(); this.world = {value: 0, history: []};
    this.seed = seed >>> 0 || 1; this.explore = explore; this.log = [];
  }
  rnd() { this.seed = (this.seed * 1664525 + 1013904223) >>> 0; return this.seed / 4294967296; }
  /** A being: stable id, gate, and one existing formation it carries as its capability. Identity never changes after this. */
  addBeing({id, gate, formation, x = 0, y = 0}) {
    const dim = GATE_DIMENSION[gate]; if (!dim) throw new TypeError('gate 1..64 required');
    this.u.add({id, label: `gate ${gate}`, kind: 'being', x, y, address: {gate, dimension: dim}, provenance: 'spec-gate-table'});
    this.beings.set(id, Object.freeze({id, gate, six: sixForGate(gate), dimension: dim, formation}));
    return this.beings.get(id);
  }
  /** Dimensional switching: the same being seen from a dimension. Identity fields are returned untouched. */
  view(id, dimension) {
    const b = this.beings.get(id); if (!b) throw new Error('unknown being');
    const axis = AXIS[dimension] ?? null;
    return {id: b.id, gate: b.gate, six: b.six, native: b.dimension, viewedAs: dimension, axis,
      qualifiesLines: axis === 'vertical' ? [1, 2, 3] : axis === 'horizontal' ? [4, 5, 6] : [1, 2, 3, 4, 5, 6]};
  }
  /** Contact qualification, decided by the initiating being's own dimension rule. */
  qualify(aId, bId) {
    const a = this.beings.get(aId), b = this.beings.get(bId);
    const line = changedLine(a.six, b.six);
    if (line == null) return {ok: false, why: 'hexagrams are not one moving line apart'};
    const allowed = this.view(aId, a.dimension).qualifiesLines;
    return allowed.includes(line) ? {ok: true, line, rule: `${a.dimension} (${AXIS[a.dimension]}) admits line ${line}`}
      : {ok: false, why: `${a.dimension} (${AXIS[a.dimension]}) does not admit line ${line}`};
  }
  /** Discover every qualified contact among current beings. */
  contacts() {
    const out = [];
    for (const a of this.beings.keys()) for (const b of this.beings.keys()) if (a !== b) { const q = this.qualify(a, b); if (q.ok) out.push({a, b, ...q}); }
    return out;
  }
  /** Compose two existing formations into a new executable one (b after a), formed by the existing Pass05 kernel. */
  compose(aId, bId) {
    const A = this.beings.get(aId), B = this.beings.get(bId), name = `cmp_${aId}_${bId}`;
    if (!this.u.capabilities.has(name)) {
      this.u.form({name, inputs: ['x'], parents: [...new Set([A.formation, B.formation])],
        steps: [{id: 's1', use: A.formation, args: ['x']}, {id: 's2', use: B.formation, args: ['s1']}], output: 's2',
        ontology: {status: 'composed-by-qualified-contact', from: [aId, bId]}});
      this.u.relate({from: aId, to: bId, predicate: 'composes', provenance: 'qualified-contact'});
      this.u.register({name, sideEffect: true, requires: ['world'], execute: async ({value}) => (await this.u.executeFormation(name, {x: value})).value});
    }
    return name;
  }
  /** One round: discover contacts, choose by learned weight (with exploration), compose, execute on the world, learn. */
  async step(target) {
    let cs = this.contacts(); if (!cs.length) return {status: 'no-qualified-contact'};
    // the existing UnifiedSwarm holds at most 26 capabilities: once full, only already-composed contacts can act
    if (this.u.capabilities.size >= 26) cs = cs.filter(c => this.u.capabilities.has(`cmp_${c.a}_${c.b}`));
    const err = target - this.world.value, band = `${Math.sign(err)}:${Math.min(8, Math.floor(Math.log2(Math.abs(err) + 1)))}`; // the situation the swarm is in
    const key = c => `${band}|${c.a}>${c.b}`;
    let c = cs[0];
    if (this.rnd() < this.explore) c = cs[(this.rnd() * cs.length) | 0];
    else c = cs.reduce((best, x) => (this.weights.get(key(x)) ?? 1) > (this.weights.get(key(best)) ?? 1) ? x : best, cs[0]);
    const cap = this.compose(c.a, c.b), before = this.world.value;
    const r = await this.u.dispatch(cap, {value: before}, {context: {features: ['world']}, autonomy: 'swarm',
      ownerPolicy: async ({op}) => op.startsWith('cmp_')}); // owner policy: the swarm may run only capabilities it composed
    if (r.status !== 'executed') return {status: r.status, receipt: r};
    const after = r.result; this.world.value = after; this.world.history.push(after);
    const gain = Math.abs(target - before) - Math.abs(target - after);
    this.weights.set(key(c), (this.weights.get(key(c)) ?? 0) + gain);
    const rec = {contact: `${c.a}>${c.b}`, situation: band, rule: c.rule, capability: cap, before, after, gain, receipt: r.seq};
    this.log.push(rec); return {status: 'executed', ...rec};
  }
  snapshot() { return {schema: 'synthia.semantic-swarm.v1', unified: this.u.snapshot(), beings: [...this.beings.values()], weights: [...this.weights], world: clone(this.world), seed: this.seed}; }
}
