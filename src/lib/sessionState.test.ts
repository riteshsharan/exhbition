/// <reference types="node" />
import assert from 'node:assert/strict';
import { test } from 'vitest';
import {
  createInitialSessionCalibration,
  resetIndividualCalibration,
  validateAndBuildSessionCalibration,
} from './sessionState';

test('validateAndBuildSessionCalibration requires reference object, known length, Post 1 length, and Post 2 length', () => {
  const base = createInitialSessionCalibration();

  // Missing reference label
  assert.equal(validateAndBuildSessionCalibration(base, 1280, 720).ok, false);

  // Valid session parameters
  const ready = {
    ...base,
    referenceLabelInput: 'Goalpost calibration',
    calPoints: [
      { x: 400, y: 200 },
      { x: 400, y: 400 },
    ],
    knownLengthInput: '2.44',
    post1LengthInput: '2.44',
    post2LengthInput: '2.44',
    goalPostsNorm: {
      post1: [
        { x: 0.34, y: 0.65 },
        { x: 0.35, y: 0.38 },
      ],
      post2: [
        { x: 0.63, y: 0.54 },
        { x: 0.625, y: 0.38 },
      ],
    },
  };

  const res = validateAndBuildSessionCalibration(ready, 1280, 720);
  assert.equal(res.ok, true, res.error ?? '');
  assert.ok(res.calibration);
  assert.equal(res.calibration.referenceLabel, 'Goalpost calibration');
  assert.equal(res.calibration.knownLengthM, 2.44);
  assert.ok(res.goalCalibration);
  assert.equal(res.goalCalibration.post1LengthM, 2.44);
  assert.equal(res.goalCalibration.post2LengthM, 2.44);
});

test('resetIndividualCalibration resets only person and ball centre while session calibration stays intact', () => {
  const session = {
    ...createInitialSessionCalibration(),
    sessionActive: true,
    referenceLabelInput: '1m tape',
    calPoints: [
      { x: 100, y: 500 },
      { x: 300, y: 500 },
    ],
    knownLengthInput: '1.0',
    post1LengthInput: '2.44',
    post2LengthInput: '2.44',
  };
  const built = validateAndBuildSessionCalibration(session, 1280, 720);
  assert.equal(built.ok, true);

  const nextIndividual = resetIndividualCalibration();
  assert.equal(nextIndividual.personSeed, null);
  assert.equal(nextIndividual.personCellLabel, null);
  assert.equal(nextIndividual.ballSeed, null);
  assert.equal(nextIndividual.ballCellLabel, null);

  // Session-level parameters remain unchanged
  assert.equal(session.sessionActive, true);
  assert.equal(session.referenceLabelInput, '1m tape');
  assert.equal(session.knownLengthInput, '1.0');
  assert.equal(session.post1LengthInput, '2.44');
  assert.equal(session.post2LengthInput, '2.44');
  assert.equal(session.calPoints.length, 2);
});
