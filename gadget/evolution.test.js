"use strict";

const assert = require("node:assert/strict");
const {
  classifyStep,
  exactStateAt,
  qiteCoefficient,
  qiteStep,
  qiteTrajectory,
  stateInfidelity,
} = require("./evolution.js");

const initial = exactStateAt(0);
assert.ok(Math.abs(initial.x - 1) < 1e-14);
assert.equal(initial.y, 0);
assert.equal(initial.z, 0);
assert.ok(Math.abs(qiteCoefficient(initial) - 1) < 1e-14);

for (const tau of [0, 0.1, 0.7, 2, 1000]) {
  const state = exactStateAt(tau);
  assert.ok(Math.abs(state.x ** 2 + state.y ** 2 + state.z ** 2 - 1) < 1e-14);
  assert.ok(Math.abs(state.x - 1 / Math.cosh(2 * tau)) < 1e-14);
  assert.ok(Math.abs(state.z + Math.tanh(2 * tau)) < 1e-14);
}

for (const step of [0.02, 0.1, 0.5, 1.5]) {
  const state = qiteStep(initial, step);
  assert.ok(Math.abs(state.x ** 2 + state.y ** 2 + state.z ** 2 - 1) < 1e-14);
  assert.ok(Math.abs(state.alpha - (Math.cos(step) - Math.sin(step)) / Math.sqrt(2)) < 1e-14);
  assert.ok(Math.abs(state.beta - (Math.sin(step) + Math.cos(step)) / Math.sqrt(2)) < 1e-14);
}

const fine = qiteTrajectory(0.02, 2).at(-1);
const medium = qiteTrajectory(0.1, 2).at(-1);
const coarse = qiteTrajectory(1, 2).at(-1);
assert.equal(qiteTrajectory(0.02, 2).length - 1, 100);
assert.equal(qiteTrajectory(0.1, 2).length - 1, 20);
assert.ok(stateInfidelity(fine, exactStateAt(fine.tau)) < 2e-6);
assert.ok(stateInfidelity(medium, exactStateAt(medium.tau)) < 4e-5);
assert.ok(stateInfidelity(coarse, exactStateAt(coarse.tau)) > 0.03);
assert.ok(
  stateInfidelity(fine, exactStateAt(fine.tau))
  < stateInfidelity(medium, exactStateAt(medium.tau))
);

assert.equal(classifyStep(0.5).key, "stable");
assert.equal(classifyStep(0.75).key, "oscillatory");
assert.equal(classifyStep(1).key, "marginal");
assert.equal(classifyStep(1.25).key, "unstable");
assert.equal(qiteTrajectory(0.3, 1).at(-1).tau, 0.8999999999999999);
assert.throws(() => exactStateAt(-0.1), RangeError);
assert.throws(() => qiteTrajectory(0, 1), RangeError);

console.log("QITE evolution model tests passed.");
