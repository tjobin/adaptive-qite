(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  }
  root.ImaginaryTime = api;
}(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const SAMPLE_LIMIT = 1_000_001;

  function requireNonnegativeFinite(value, name) {
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError(`${name} must be a finite nonnegative number`);
    }
  }

  function requirePositiveFinite(value, name) {
    if (!Number.isFinite(value) || value <= 0) {
      throw new RangeError(`${name} must be a finite positive number`);
    }
  }

  function stateFromAmplitudes(alpha, beta, tau) {
    const norm = Math.hypot(alpha, beta);
    if (!Number.isFinite(norm) || norm === 0) {
      throw new RangeError("state amplitudes must have a finite nonzero norm");
    }
    const normalizedAlpha = alpha / norm;
    const normalizedBeta = beta / norm;
    return {
      tau,
      alpha: normalizedAlpha,
      beta: normalizedBeta,
      x: 2 * normalizedAlpha * normalizedBeta,
      y: 0,
      z: normalizedAlpha ** 2 - normalizedBeta ** 2,
      energy: normalizedAlpha ** 2 - normalizedBeta ** 2,
      groundPopulation: normalizedBeta ** 2,
    };
  }

  function exactStateAt(tau) {
    requireNonnegativeFinite(tau, "tau");
    return stateFromAmplitudes(Math.exp(-2 * tau), 1, tau);
  }

  function qiteCoefficient(state) {
    return state.x;
  }

  function qiteStep(state, step) {
    requirePositiveFinite(step, "step");
    const coefficient = qiteCoefficient(state);
    const angle = step * coefficient;
    const cosine = Math.cos(angle);
    const sine = Math.sin(angle);
    return stateFromAmplitudes(
      cosine * state.alpha - sine * state.beta,
      sine * state.alpha + cosine * state.beta,
      state.tau + step
    );
  }

  function qiteTrajectory(step, timeLimit) {
    requirePositiveFinite(step, "step");
    requireNonnegativeFinite(timeLimit, "timeLimit");
    const fullSteps = Math.floor(timeLimit / step + 1e-10);
    if (fullSteps > SAMPLE_LIMIT - 1) {
      throw new RangeError(`trajectory cannot contain more than ${SAMPLE_LIMIT} samples`);
    }

    const points = [stateFromAmplitudes(1, 1, 0)];
    for (let index = 0; index < fullSteps; index += 1) {
      points.push(qiteStep(points[points.length - 1], step));
    }
    return points;
  }

  function stateInfidelity(first, second) {
    const overlap = first.alpha * second.alpha + first.beta * second.beta;
    return Math.max(0, Math.min(1, 1 - overlap ** 2));
  }

  function classifyStep(step) {
    requirePositiveFinite(step, "step");
    const localMultiplier = 1 - 2 * step;
    const magnitude = Math.abs(localMultiplier);
    if (Math.abs(step - 1) < 1e-12) {
      return {
        key: "marginal",
        label: "MARGINAL NEAR |1〉",
        localMultiplier,
        magnitude,
      };
    }
    if (step > 1) {
      return {
        key: "unstable",
        label: "LOCALLY UNSTABLE",
        localMultiplier,
        magnitude,
      };
    }
    if (step > 0.5) {
      return {
        key: "oscillatory",
        label: "LOCALLY OSCILLATORY",
        localMultiplier,
        magnitude,
      };
    }
    return {
      key: "stable",
      label: "LOCALLY MONOTONIC",
      localMultiplier,
      magnitude,
    };
  }

  return Object.freeze({
    classifyStep,
    exactStateAt,
    qiteCoefficient,
    qiteStep,
    qiteTrajectory,
    stateInfidelity,
    stateAt: exactStateAt,
    trajectory: qiteTrajectory,
  });
}));
