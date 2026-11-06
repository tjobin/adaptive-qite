(function () {
  "use strict";

  const MIN_STEP = 0.02;
  const MAX_STEP = 1.50;
  const STEP_INCREMENT = 0.02;
  const TIME_LIMIT = 2.0;
  const DIAL_SWEEP = 270;
  const DIAL_START = -135;

  const canvas = document.getElementById("bloch-canvas");
  const context = canvas.getContext("2d");
  const stepDial = document.getElementById("step-dial");
  const stepDialValue = document.getElementById("dial-value");
  const playButton = document.getElementById("play-button");
  const stepButton = document.getElementById("step-button");
  const resetButton = document.getElementById("reset-button");
  const status = document.getElementById("status");
  const stabilityBadge = document.getElementById("stability-badge");
  const readouts = {
    time: document.getElementById("time-value"),
    energy: document.getElementById("energy-value"),
    exactEnergy: document.getElementById("exact-energy-value"),
    error: document.getElementById("error-value"),
    infidelity: document.getElementById("infidelity-value"),
    coefficient: document.getElementById("coefficient-value"),
    rotation: document.getElementById("rotation-value"),
    state: document.getElementById("state-value"),
    fidelity: document.getElementById("fidelity-value"),
    progress: document.getElementById("progress-fill"),
    count: document.getElementById("step-count"),
  };

  let timeStep = 0.10;
  let trajectory = ImaginaryTime.qiteTrajectory(timeStep, TIME_LIMIT);
  let currentIndex = 0;
  let isPlaying = false;
  let timer = null;
  let yaw = -0.58;
  let pitch = -0.38;
  let dragStart = null;
  let geometry = { width: 0, height: 0, centerX: 0, centerY: 0, radius: 0 };

  function clamp(value, lower, upper) {
    return Math.max(lower, Math.min(upper, value));
  }

  function roundToIncrement(value, increment) {
    return Math.round(value / increment) * increment;
  }

  function stopPlayback() {
    isPlaying = false;
    window.clearInterval(timer);
    timer = null;
    playButton.classList.remove("is-playing");
    playButton.querySelector("span").textContent = "Run QITE";
  }

  function updateStepDiagnostics() {
    const classification = ImaginaryTime.classifyStep(timeStep);
    stabilityBadge.className = `stability-badge ${classification.key}`;
    document.getElementById("stability-name").textContent = classification.label;
    document.getElementById("stability-factor").textContent =
      `Near |1〉: |1 − 2Δτ| = ${classification.magnitude.toFixed(2)}`;
    document.getElementById("step-budget").textContent =
      `${trajectory.length - 1} full QITE steps to τ limit ${TIME_LIMIT.toFixed(2)}`;
    return classification;
  }

  function setTimeStep(value, announce) {
    stopPlayback();
    timeStep = clamp(
      roundToIncrement(value, STEP_INCREMENT),
      MIN_STEP,
      MAX_STEP
    );
    trajectory = ImaginaryTime.qiteTrajectory(timeStep, TIME_LIMIT);
    currentIndex = 0;

    const fraction = (timeStep - MIN_STEP) / (MAX_STEP - MIN_STEP);
    const angle = DIAL_START + fraction * DIAL_SWEEP;
    stepDial.querySelector(".dial-needle").style.transform = `rotate(${angle}deg)`;
    stepDialValue.textContent = timeStep.toFixed(2);
    stepDial.setAttribute("aria-valuenow", timeStep.toFixed(2));
    stepDial.setAttribute(
      "aria-valuetext",
      `${timeStep.toFixed(2)} imaginary-time units; ${trajectory.length - 1} full QITE steps`
    );

    const classification = updateStepDiagnostics();
    update();
    if (announce) {
      status.textContent =
        `QITE time step ${timeStep.toFixed(2)}. ${trajectory.length - 1} steps. ${classification.label}`;
    }
  }

  function stepForward() {
    if (currentIndex >= trajectory.length - 1) {
      currentIndex = 0;
    } else {
      currentIndex += 1;
    }
    update();
    status.textContent =
      `QITE step ${currentIndex}, imaginary time ${trajectory[currentIndex].tau.toFixed(2)}`;
  }

  function togglePlayback() {
    if (isPlaying) {
      stopPlayback();
      return;
    }
    if (currentIndex >= trajectory.length - 1) {
      currentIndex = 0;
    }
    isPlaying = true;
    playButton.classList.add("is-playing");
    playButton.querySelector("span").textContent = "Pause";
    stepForward();
    timer = window.setInterval(() => {
      if (currentIndex >= trajectory.length - 1) {
        stopPlayback();
        status.textContent = "QITE reached the time limit";
        return;
      }
      stepForward();
    }, 120);
  }

  function rotatePoint(point) {
    const cosYaw = Math.cos(yaw);
    const sinYaw = Math.sin(yaw);
    const cosPitch = Math.cos(pitch);
    const sinPitch = Math.sin(pitch);
    const x1 = point.x * cosYaw - point.y * sinYaw;
    const y1 = point.x * sinYaw + point.y * cosYaw;
    return {
      x: x1,
      y: y1 * cosPitch - point.z * sinPitch,
      depth: y1 * sinPitch + point.z * cosPitch,
    };
  }

  function project(point) {
    const rotated = rotatePoint(point);
    return {
      x: geometry.centerX + rotated.x * geometry.radius,
      y: geometry.centerY - rotated.y * geometry.radius,
      depth: rotated.depth,
    };
  }

  function pathForPoints(points) {
    context.beginPath();
    points.forEach((point, index) => {
      const screen = project(point);
      if (index === 0) {
        context.moveTo(screen.x, screen.y);
      } else {
        context.lineTo(screen.x, screen.y);
      }
    });
  }

  function drawSphereGrid() {
    context.save();
    context.lineWidth = 1;
    for (let latitude = -60; latitude <= 60; latitude += 30) {
      const z = Math.sin(latitude * Math.PI / 180);
      const ringRadius = Math.cos(latitude * Math.PI / 180);
      const points = [];
      for (let angle = 0; angle <= 360; angle += 4) {
        const radians = angle * Math.PI / 180;
        points.push({
          x: ringRadius * Math.cos(radians),
          y: ringRadius * Math.sin(radians),
          z,
        });
      }
      context.strokeStyle = "rgba(23, 32, 29, 0.13)";
      pathForPoints(points);
      context.stroke();
    }

    for (let longitude = 0; longitude < 180; longitude += 30) {
      const radians = longitude * Math.PI / 180;
      const points = [];
      for (let angle = -90; angle <= 90; angle += 3) {
        const polar = angle * Math.PI / 180;
        points.push({
          x: Math.cos(polar) * Math.cos(radians),
          y: Math.cos(polar) * Math.sin(radians),
          z: Math.sin(polar),
        });
      }
      context.strokeStyle = "rgba(23, 32, 29, 0.13)";
      pathForPoints(points);
      context.stroke();
    }

    const center = project({ x: 0, y: 0, z: 0 });
    context.beginPath();
    context.arc(center.x, center.y, geometry.radius, 0, Math.PI * 2);
    context.strokeStyle = "rgba(23, 32, 29, 0.55)";
    context.lineWidth = 1.4;
    context.stroke();
    context.restore();
  }

  function drawAxis(start, end, label, color) {
    const a = project(start);
    const b = project(end);
    context.save();
    context.beginPath();
    context.moveTo(a.x, a.y);
    context.lineTo(b.x, b.y);
    context.strokeStyle = color;
    context.lineWidth = 1.2;
    context.stroke();
    context.fillStyle = color;
    context.font = '500 12px "Cascadia Mono", Consolas, monospace';
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillText(
      label,
      b.x + (b.x - geometry.centerX) * 0.07,
      b.y + (b.y - geometry.centerY) * 0.07
    );
    context.restore();
  }

  function drawAxes() {
    drawAxis({ x: -1.12, y: 0, z: 0 }, { x: 1.12, y: 0, z: 0 }, "x", "rgba(23, 32, 29, 0.66)");
    drawAxis({ x: 0, y: -1.12, z: 0 }, { x: 0, y: 1.12, z: 0 }, "y", "rgba(23, 32, 29, 0.46)");
    drawAxis({ x: 0, y: 0, z: -1.12 }, { x: 0, y: 0, z: 1.12 }, "z", "rgba(23, 32, 29, 0.66)");
  }

  function drawTrajectories() {
    const exactPoints = [];
    for (let index = 0; index <= 180; index += 1) {
      exactPoints.push(ImaginaryTime.exactStateAt(TIME_LIMIT * index / 180));
    }

    context.save();
    pathForPoints(exactPoints);
    context.strokeStyle = "#0e7c73";
    context.lineWidth = 3.2;
    context.lineCap = "round";
    context.stroke();

    pathForPoints(trajectory);
    context.strokeStyle = "#e26035";
    context.lineWidth = 2.2;
    context.setLineDash([7, 5]);
    context.stroke();
    context.setLineDash([]);

    trajectory.forEach((point) => {
      const screen = project(point);
      context.beginPath();
      context.arc(screen.x, screen.y, 4, 0, Math.PI * 2);
      context.fillStyle = "#f3f0e7";
      context.fill();
      context.strokeStyle = "#e26035";
      context.lineWidth = 2;
      context.stroke();
    });
    context.restore();
  }

  function drawArrow(state, color, width, dotRadius) {
    const origin = project({ x: 0, y: 0, z: 0 });
    const tip = project(state);
    const angle = Math.atan2(tip.y - origin.y, tip.x - origin.x);
    const headLength = 12;
    context.save();
    context.beginPath();
    context.moveTo(origin.x, origin.y);
    context.lineTo(tip.x, tip.y);
    context.strokeStyle = color;
    context.lineWidth = width;
    context.lineCap = "round";
    context.stroke();
    context.beginPath();
    context.moveTo(tip.x, tip.y);
    context.lineTo(tip.x - headLength * Math.cos(angle - Math.PI / 7), tip.y - headLength * Math.sin(angle - Math.PI / 7));
    context.lineTo(tip.x - headLength * Math.cos(angle + Math.PI / 7), tip.y - headLength * Math.sin(angle + Math.PI / 7));
    context.closePath();
    context.fillStyle = color;
    context.fill();
    context.beginPath();
    context.arc(tip.x, tip.y, dotRadius, 0, Math.PI * 2);
    context.fillStyle = "#f3f0e7";
    context.fill();
    context.strokeStyle = color;
    context.lineWidth = 2.5;
    context.stroke();
    context.restore();
  }

  function drawPoleLabels() {
    const plus = project({ x: 1, y: 0, z: 0 });
    const zero = project({ x: 0, y: 0, z: 1 });
    const one = project({ x: 0, y: 0, z: -1 });
    context.save();
    context.font = '600 12px "Cascadia Mono", Consolas, monospace';
    context.fillStyle = "#075d57";
    context.fillText("|+〉", plus.x + 8, plus.y - 13);
    context.fillStyle = "#68716c";
    context.fillText("|0〉", zero.x + 9, zero.y - 7);
    context.fillStyle = "#e26035";
    context.fillText("|1〉", one.x + 9, one.y + 16);
    context.restore();
  }

  function draw() {
    context.clearRect(0, 0, geometry.width, geometry.height);
    drawSphereGrid();
    drawAxes();
    drawTrajectories();
    const qiteState = trajectory[currentIndex];
    const exactState = ImaginaryTime.exactStateAt(qiteState.tau);
    drawArrow(exactState, "#0e7c73", 2, 5);
    drawArrow(qiteState, "#e26035", 3, 7);
    drawPoleLabels();
  }

  function update() {
    const state = trajectory[currentIndex];
    const exact = ImaginaryTime.exactStateAt(state.tau);
    const coefficient = ImaginaryTime.qiteCoefficient(state);
    const rotation = 2 * timeStep * coefficient;
    const energyError = Math.abs(state.energy - exact.energy);
    const infidelity = ImaginaryTime.stateInfidelity(state, exact);

    readouts.time.textContent = state.tau.toFixed(2);
    readouts.energy.textContent = state.energy.toFixed(4);
    readouts.exactEnergy.textContent = exact.energy.toFixed(4);
    readouts.error.textContent = energyError.toFixed(4);
    readouts.infidelity.textContent = infidelity.toFixed(6);
    readouts.coefficient.textContent = coefficient.toFixed(4);
    readouts.rotation.textContent = `${rotation.toFixed(4)} rad`;
    readouts.state.textContent =
      `${state.alpha.toFixed(4)} |0〉 + ${state.beta.toFixed(4)} |1〉`;
    readouts.fidelity.textContent = `${(state.groundPopulation * 100).toFixed(1)}%`;
    readouts.progress.style.width = `${state.groundPopulation * 100}%`;
    readouts.count.textContent =
      `Step ${currentIndex} of ${trajectory.length - 1} · τ limit ${TIME_LIMIT.toFixed(2)}`;
    draw();
  }

  function resizeCanvas() {
    const bounds = canvas.getBoundingClientRect();
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(bounds.width * pixelRatio);
    canvas.height = Math.round(bounds.height * pixelRatio);
    context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
    geometry = {
      width: bounds.width,
      height: bounds.height,
      centerX: bounds.width * 0.49,
      centerY: bounds.height * 0.51,
      radius: Math.min(bounds.width, bounds.height) * 0.35,
    };
    draw();
  }

  function valueFromPointer(event) {
    const bounds = stepDial.getBoundingClientRect();
    const centerX = bounds.left + bounds.width / 2;
    const centerY = bounds.top + bounds.height / 2;
    let angle = Math.atan2(event.clientY - centerY, event.clientX - centerX) * 180 / Math.PI + 90;
    if (angle < 0) {
      angle += 360;
    }
    let sweepAngle = angle + 135;
    if (sweepAngle >= 360) {
      sweepAngle -= 360;
    }
    const deadZoneMidpoint = DIAL_SWEEP + (360 - DIAL_SWEEP) / 2;
    if (sweepAngle > deadZoneMidpoint) {
      sweepAngle = 0;
    } else {
      sweepAngle = clamp(sweepAngle, 0, DIAL_SWEEP);
    }
    return MIN_STEP + (sweepAngle / DIAL_SWEEP) * (MAX_STEP - MIN_STEP);
  }

  stepDial.addEventListener("pointerdown", (event) => {
    stepDial.setPointerCapture(event.pointerId);
    setTimeStep(valueFromPointer(event), false);
  });
  stepDial.addEventListener("pointermove", (event) => {
    if (stepDial.hasPointerCapture(event.pointerId)) {
      setTimeStep(valueFromPointer(event), false);
    }
  });
  stepDial.addEventListener("pointerup", (event) => {
    if (stepDial.hasPointerCapture(event.pointerId)) {
      stepDial.releasePointerCapture(event.pointerId);
    }
    status.textContent = `QITE time step set to ${timeStep.toFixed(2)}`;
  });
  stepDial.addEventListener("keydown", (event) => {
    const keys = [
      "ArrowLeft", "ArrowDown", "ArrowRight", "ArrowUp",
      "Home", "End", "PageDown", "PageUp",
    ];
    if (!keys.includes(event.key)) {
      return;
    }
    event.preventDefault();
    const changes = {
      ArrowLeft: -STEP_INCREMENT,
      ArrowDown: -STEP_INCREMENT,
      ArrowRight: STEP_INCREMENT,
      ArrowUp: STEP_INCREMENT,
      PageDown: -0.20,
      PageUp: 0.20,
    };
    if (event.key === "Home") {
      setTimeStep(MIN_STEP, true);
    } else if (event.key === "End") {
      setTimeStep(MAX_STEP, true);
    } else {
      setTimeStep(timeStep + changes[event.key], true);
    }
  });

  canvas.addEventListener("pointerdown", (event) => {
    canvas.setPointerCapture(event.pointerId);
    dragStart = { x: event.clientX, y: event.clientY, yaw, pitch };
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!dragStart || !canvas.hasPointerCapture(event.pointerId)) {
      return;
    }
    yaw = dragStart.yaw + (event.clientX - dragStart.x) * 0.009;
    pitch = clamp(dragStart.pitch + (event.clientY - dragStart.y) * 0.009, -1.35, 1.35);
    draw();
  });
  canvas.addEventListener("pointerup", (event) => {
    if (canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
    dragStart = null;
  });

  playButton.addEventListener("click", togglePlayback);
  stepButton.addEventListener("click", () => {
    stopPlayback();
    stepForward();
  });
  resetButton.addEventListener("click", () => {
    stopPlayback();
    currentIndex = 0;
    update();
    status.textContent = "QITE reset to the plus state";
  });
  window.addEventListener("resize", resizeCanvas);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      stopPlayback();
    }
  });

  setTimeStep(timeStep, false);
  resizeCanvas();
}());
