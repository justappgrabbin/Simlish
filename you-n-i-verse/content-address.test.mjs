import test from 'node:test';import assert from 'node:assert/strict';
import './vendor/kernel.js';
import {contentAddress} from './content-address.mjs';
import {processFile} from './any-file-swarm.mjs';
import {missingPlaces} from './registration-swarm.mjs';
import {resolveAddress} from './address-resolution.mjs';
import {kingWenFromMask} from './vendor/swarm/kingwen.mjs';
const te=new TextEncoder();
test('a file gets its own full 13-place address from its content, valid in the Simlish kernel',()=>{
 for(const t of ['hello world','export const a=1;\n','héllo wörld ✓',Uint8Array.from({length:300},(_,i)=>(i*37+11)&255)]){
  const r=contentAddress(typeof t==='string'?te.encode(t):t);
  assert.deepEqual(missingPlaces(r.address).missing,[]);
  const k=resolveAddress({kernel:globalThis.AgentomagotchiKernel,leadingDimension:r.address.dimension,coordinates:r.address,evidence:{source:'test'}});
  assert.ok(k.ok,k.reason);
  assert.equal(r.address.gate,kingWenFromMask(r.derivation.wholeMask),'gate is the whole file\'s mask');
 }
});
test('same content, same address; different content, different address; empty has none',()=>{
 assert.deepEqual(contentAddress(te.encode('abc')).address,contentAddress(te.encode('abc')).address);
 assert.notDeepEqual(contentAddress(te.encode('abc')).address,contentAddress(te.encode('abd')).address);
 assert.equal(contentAddress(new Uint8Array(0)),null);
});
test('the resolver places a file with NO typed address (it used to be held), and a supplied address still wins',async()=>{
 const pick=async s=>{for(let i=0;i<40;i++){const b=te.encode(s+i),a=contentAddress(b).address;if(a.dimension!=='Space')return {b,a}}};
 const {b,a}=await pick('notes about the garden ');
 const r=await processFile({name:'notes.txt',bytes:b},{finish:false});
 assert.equal(r.address.from,'content (mask math)');
 assert.deepEqual(r.address.value,a);
 assert.equal(r.registration.status,'registered');
 assert.equal(r.placement.dimension,a.dimension);
 assert.notEqual(r.placement.status,'held');
 const sup={planetary:'Sun',dimension:'Being',zodiac:'Virgo',gate:6,line:4,color:4,tone:4,base:2,degree:25,minute:59,second:31,arcSecond:92,house:5};
 const r2=await processFile({name:'notes.txt',bytes:b},{finish:false,address:sup});
 assert.equal(r2.address.from,'supplied');assert.equal(r2.placement.dimension,'Being');
});
