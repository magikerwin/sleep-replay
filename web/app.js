import init, { SleepSnn } from './pkg/sleep_snn.js?v=1';
import { WebGLRenderer } from './webgl_renderer.js?v=2';

const MODE_WAKE = 0;
const MODE_DEEP_SLEEP = 1;
const MODE_RECALL = 2;
const GRID_DIM = 8;

const DOMAIN_LABELS = {
  neuro: {
    subtitle: 'Hippocampus (RAM) → Neocortex (SSD)',
    mazeTitle: '8×8 Spatial Maze',
    mazeLegendWake: 'Wake path',
    mazeLegendRecall: 'Cortex recall',
    mazeHint: 'Drag to write into Hippocampus (RAM)',
    telemetryTitle: 'Memory Telemetry',
    shortTerm: 'Hippocampus (RAM)',
    longTerm: 'Neocortex (SSD)',
    synapses: 'Active Synapses / Noise',
    fwdCount: 'Fwd SWR',
    revCount: 'Rev SWR',
    prunedCount: 'Synaptic Pruning (SHY)',
    legCyan: 'Hipp / Fwd',
    legViolet: 'Cross',
    legMagenta: 'Reverse',
    legGold: 'Neocortex',
    legCrimson: 'Noise',
    presetsTitle: 'Experiments',
    presetNormal: 'Normal Learn → Sleep',
    presetAllNighter: 'All-Nighter Overload',
    presetFragmented: 'Fragmented Sleep',
    presetReset: 'Reset',
    modeWake: 'Wake',
    modeSleep: '10x Sleep Replay (SWR)',
    modeRecall: 'Recall',
    noiseToggle: 'Noise Disruption',
    phaseWake: 'Wake',
    phaseSleep: '10x Sleep Replay (SWR)',
    phaseDisrupted: 'Fragmented Sleep',
    phaseRecall: 'Cortex Recall',
    regimeWake: '6 Hz Theta',
    regimeSleep: '150–250 Hz SWR',
    regimeDisrupted: 'Erratic Static',
    regimeRecall: 'Beta / Gamma',
  },
  ml: {
    subtitle: 'Experience Replay Buffer → Slow-Weight Backbone',
    mazeTitle: '8×8 State Trajectory',
    mazeLegendWake: 'Rollout trace',
    mazeLegendRecall: 'Backbone rollout',
    mazeHint: 'Drag to push into Experience Replay Buffer',
    telemetryTitle: 'Model Telemetry',
    shortTerm: 'Experience Replay Buffer',
    longTerm: 'Slow-Weight Backbone',
    synapses: 'Active Weights / Noise',
    fwdCount: 'Fwd Distill',
    revCount: 'Rev TD',
    prunedCount: 'L2 Weight Decay & Pruning',
    legCyan: 'Buffer / Fwd',
    legViolet: 'Distill',
    legMagenta: 'Reverse TD',
    legGold: 'Backbone',
    legCrimson: 'Clutter',
    presetsTitle: 'Benchmarks',
    presetNormal: 'Normal Learn → Sleep',
    presetAllNighter: 'Catastrophic Forgetting',
    presetFragmented: 'Fragmented Sleep',
    presetReset: 'Reset',
    modeWake: 'Online Fit',
    modeSleep: 'Offline Knowledge Distillation',
    modeRecall: 'Eval Backbone',
    noiseToggle: 'Gradient Noise',
    phaseWake: 'Online Fit',
    phaseSleep: 'Offline Knowledge Distillation',
    phaseDisrupted: 'Noisy Distillation',
    phaseRecall: 'Backbone Eval',
    regimeWake: '6 Hz Theta (Online)',
    regimeSleep: '150–250 Hz SWR (Batch)',
    regimeDisrupted: 'Gradient Static',
    regimeRecall: 'Inference Wave',
  },
};

const CLEAN_DEMO_PATH = [8, 9, 10, 18, 26, 34, 42, 43];
const OVERLOAD_PATHS = [
  [0, 1, 2, 10, 18, 26, 34, 42],
  [7, 15, 14, 22, 21, 29, 37, 45],
  [56, 48, 40, 32, 33, 34, 35, 36],
  [59, 51, 43, 35, 27, 19, 11, 3],
];

const STORY_BEATS = [
  {
    neuro: {
      step: '1 / 5 · Fast Memory',
      question: "Why can't you keep a memory forever just by seeing it once?",
      body: 'Each tile in the 2D grid maps 1:1 to a <span class="hl-cyan">cyan place cell</span> inside. Walking a route wires them fast plus weak <span class="hl-crimson">noise</span>, while the outer <span class="hl-gold">gold shell</span> stays blank.',
      mazeTitle: '2D World',
      mazeCaption: '64 tiles = 64 inner cyan cells',
      action: 'Try Recall Now',
      actionTone: 'is-gold',
      next: 'Next →',
    },
    ml: {
      step: '1 / 5 · Online Buffer',
      question: 'Why does online learning not generalize from one quick pass?',
      body: 'Each tile maps 1:1 to a <span class="hl-cyan">cyan buffer slot</span> inside. One rollout writes a fast trace plus <span class="hl-crimson">clutter</span>, while the outer <span class="hl-gold">Slow-Weight Backbone</span> stays blank at 0%.',
      mazeTitle: '2D States',
      mazeCaption: '64 states = 64 inner buffer nodes',
      action: 'Test Backbone Eval',
      actionTone: 'is-gold',
      next: 'Next →',
    },
  },
  {
    neuro: {
      step: '2 / 5 · All-Nighter Overload',
      question: 'What happens if you keep cramming without sleeping?',
      body: 'Four crossing routes flood the same <span class="hl-cyan">place cells</span> without sleep, tangling into a dense <span class="hl-crimson">crimson noise web</span>. Old hubs overwrite each other while <span class="hl-gold">Neocortex</span> stays near 0%.',
      mazeTitle: '2D World',
      mazeCaption: '4 crossing routes → hub clash',
      action: 'Replay Cramming',
      actionTone: '',
      next: 'Next →',
    },
    ml: {
      step: '2 / 5 · Catastrophic Forgetting',
      question: 'What happens if you fit new data continuously without consolidation?',
      body: 'Four crossing rollouts saturate the same <span class="hl-cyan">Replay Buffer</span> slots with <span class="hl-crimson">interference</span>. Hub competition erases early traces while the <span class="hl-gold">Backbone</span> learns nothing.',
      mazeTitle: '2D States',
      mazeCaption: '4 crossing rollouts → clash',
      action: 'Replay Overload',
      actionTone: '',
      next: 'Next →',
    },
  },
  {
    neuro: {
      step: '3 / 5 · 10x Sleep Replay (SWR)',
      question: 'How does sleep move a memory from fast RAM to permanent storage?',
      body: 'At 10x speed, <span class="hl-cyan">forward</span> and <span class="hl-magenta">reverse ripples</span> flash across the 2D tiles automatically. Forward waves fire <span class="hl-violet">violet projections</span> outward to wire <span class="hl-gold">Neocortex (SSD)</span>.',
      mazeTitle: '2D World',
      mazeCaption: 'Live 10x replay across tiles',
      action: 'Boost Speed (2x)',
      actionTone: 'is-cyan',
      next: 'Next →',
    },
    ml: {
      step: '3 / 5 · Offline Knowledge Distillation',
      question: 'How does offline replay transfer fast traces into stable weights?',
      body: 'At 10x speed, <span class="hl-cyan">forward</span> and <span class="hl-magenta">reverse TD</span> bursts sweep across the 2D states automatically. Forward waves send <span class="hl-violet">distillation pulses</span> outward to the <span class="hl-gold">Backbone</span>.',
      mazeTitle: '2D States',
      mazeCaption: 'Live 10x batch replay heat',
      action: 'Boost Speed (2x)',
      actionTone: 'is-cyan',
      next: 'Next →',
    },
  },
  {
    neuro: {
      step: '4 / 5 · Synaptic Pruning (SHY)',
      question: "Why doesn't sleep memorize all the random daytime noise too?",
      body: 'Global downscaling weakens every synapse during sleep. Replayed pathways stay bright while unused <span class="hl-crimson">noise links</span> fade below threshold and prune away.',
      mazeTitle: '2D World',
      mazeCaption: 'Noise fades · route stays sharp',
      action: 'Test Fragmented Sleep',
      actionTone: '',
      next: 'Next →',
    },
    ml: {
      step: '4 / 5 · L2 Weight Decay & Pruning',
      question: 'Why does weight decay clean up noise instead of erasing the signal?',
      body: 'Global multiplicative decay shrinks all fast weights every step. Repeatedly distilled trajectories survive while unused <span class="hl-crimson">clutter weights</span> drop out and prune away.',
      mazeTitle: '2D States',
      mazeCaption: 'Clutter decays · trace survives',
      action: 'Test Noisy Distillation',
      actionTone: '',
      next: 'Next →',
    },
  },
  {
    neuro: {
      step: '5 / 5 · Cortex-Only Recall',
      question: 'Did the outer shell actually learn the memory?',
      body: 'The inner <span class="hl-cyan">Hippocampus</span> is now completely silenced. Only the outer <span class="hl-gold">Neocortex</span> start node fires — watch the <span class="hl-gold">dashed golden path</span> prove consolidation.',
      mazeTitle: '2D World',
      mazeCaption: 'Dashed gold = outer shell only',
      action: 'Replay Golden Recall',
      actionTone: 'is-gold',
      next: 'Open Lab Sandbox →',
    },
    ml: {
      step: '5 / 5 · Backbone Evaluation',
      question: 'Can the slow backbone reproduce the trajectory alone?',
      body: 'The <span class="hl-cyan">Replay Buffer</span> is disconnected. Only the outer <span class="hl-gold">Slow-Weight Backbone</span> start node fires — watch the <span class="hl-gold">dashed golden rollout</span> confirm distillation.',
      mazeTitle: '2D States',
      mazeCaption: 'Dashed gold = backbone only',
      action: 'Replay Backbone Eval',
      actionTone: 'is-gold',
      next: 'Open Lab Sandbox →',
    },
  },
];

function bresenhamCells(c0, c1) {
  let x0 = c0 % GRID_DIM;
  let y0 = Math.floor(c0 / GRID_DIM);
  const x1 = c1 % GRID_DIM;
  const y1 = Math.floor(c1 / GRID_DIM);
  const out = [];
  const dx = Math.abs(x1 - x0);
  const dy = -Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1;
  const sy = y0 < y1 ? 1 : -1;
  let err = dx + dy;
  for (;;) {
    out.push(y0 * GRID_DIM + x0);
    if (x0 === x1 && y0 === y1) break;
    const e2 = 2 * err;
    if (e2 >= dy) {
      err += dy;
      x0 += sx;
    }
    if (e2 <= dx) {
      err += dx;
      y0 += sy;
    }
  }
  return out;
}

function showError(msg) {
  const el = document.getElementById('error-banner');
  el.textContent = msg;
  el.hidden = false;
}

async function boot() {
  const stageEl = document.getElementById('stage-container');
  const glCanvas = document.getElementById('webgl-canvas');
  const mazeCanvas = document.getElementById('maze-canvas');
  const storyMazeCanvas = document.getElementById('story-maze-canvas');
  const lfpCanvas = document.getElementById('lfp-canvas');
  const mazeCtx = mazeCanvas.getContext('2d');
  const storyMazeCtx = storyMazeCanvas.getContext('2d');
  const lfpCtx = lfpCanvas.getContext('2d');

  // Cache DOM refs once (zero layout queries or innerHTML inside rAF).
  const ui = {
    phasePill: document.getElementById('phase-pill'),
    appSubtitle: document.getElementById('app-subtitle'),
    btnDomain: document.getElementById('btn-domain-toggle'),
    domainOpts: document.querySelectorAll('.domain-opt'),
    btnShorts: document.getElementById('btn-shorts-toggle'),
    viewStory: document.getElementById('view-story'),
    viewLab: document.getElementById('view-lab'),

    storyMazeTitle: document.getElementById('story-maze-title'),
    storyMazeBadge: document.getElementById('story-maze-badge'),
    storyMazeCaption: document.getElementById('story-maze-caption'),
    storyStepLabel: document.getElementById('story-step-label'),
    storyDots: document.querySelectorAll('.story-dot'),
    storyQuestion: document.getElementById('story-question'),
    storyBody: document.getElementById('story-body'),
    storyStLbl: document.getElementById('story-st-lbl'),
    storyStVal: document.getElementById('story-st-val'),
    storyLtLbl: document.getElementById('story-lt-lbl'),
    storyLtVal: document.getElementById('story-lt-val'),
    storyNoiseLbl: document.getElementById('story-noise-lbl'),
    storyNoiseVal: document.getElementById('story-noise-val'),
    storyPrev: document.getElementById('story-prev'),
    storyAction: document.getElementById('story-action'),
    storyNext: document.getElementById('story-next'),

    mazeTitle: document.getElementById('maze-title'),
    mazeRecallStatus: document.getElementById('maze-recall-status'),
    mazeLegendWake: document.getElementById('maze-legend-wake'),
    mazeLegendRecall: document.getElementById('maze-legend-recall'),
    mazeHint: document.getElementById('maze-hint'),

    telemetryTitle: document.getElementById('telemetry-title'),
    lfpRegime: document.getElementById('lfp-regime'),
    lblShortTerm: document.getElementById('lbl-short-term'),
    valShortTerm: document.getElementById('val-short-term'),
    barShortTerm: document.getElementById('bar-short-term'),
    lblLongTerm: document.getElementById('lbl-long-term'),
    valLongTerm: document.getElementById('val-long-term'),
    barLongTerm: document.getElementById('bar-long-term'),
    lblSynapses: document.getElementById('lbl-synapses'),
    valSynapses: document.getElementById('val-synapses'),
    barNoise: document.getElementById('bar-noise'),
    lblFwdCount: document.getElementById('lbl-fwd-count'),
    valFwdCount: document.getElementById('val-fwd-count'),
    lblRevCount: document.getElementById('lbl-rev-count'),
    valRevCount: document.getElementById('val-rev-count'),
    lblPrunedCount: document.getElementById('lbl-pruned-count'),
    valPrunedCount: document.getElementById('val-pruned-count'),
    legCyan: document.getElementById('leg-cyan'),
    legViolet: document.getElementById('leg-violet'),
    legMagenta: document.getElementById('leg-magenta'),
    legGold: document.getElementById('leg-gold'),
    legCrimson: document.getElementById('leg-crimson'),

    presetsTitle: document.getElementById('presets-title'),
    presetStatus: document.getElementById('preset-status'),
    presetNormal: document.getElementById('preset-normal'),
    presetAllNighter: document.getElementById('preset-allnighter'),
    presetFragmented: document.getElementById('preset-fragmented'),
    presetReset: document.getElementById('preset-reset'),

    modeWake: document.getElementById('mode-wake'),
    modeSleep: document.getElementById('mode-sleep'),
    modeRecall: document.getElementById('mode-recall'),
    toggleNoise: document.getElementById('toggle-noise'),
    lblNoiseToggle: document.getElementById('lbl-noise-toggle'),
    speedSlider: document.getElementById('speed-slider'),
    speedValue: document.getElementById('speed-value'),
    fpsReadout: document.getElementById('fps-readout'),
  };

  let wasmExports;
  let sim;
  let renderer;
  try {
    wasmExports = await init({ module_or_path: './pkg/sleep_snn_bg.wasm?v=1' });
    sim = new SleepSnn();
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    renderer = new WebGLRenderer(glCanvas, { reducedMotion });
  } catch (err) {
    console.error(err);
    showError(`Failed to initialize simulation: ${err.message}`);
    return;
  }

  const wasmMemory = wasmExports.memory;

  // App state.
  let domain = 'neuro'; // 'neuro' | 'ml'
  let currentView = 'story'; // 'story' | 'lab'
  let storyBeat = 0;
  let speedMult = 1.0;
  let primaryPath = [];
  let extraPaths = [];
  let recallOverlay = [];
  let activeWalkCell = -1;
  let isDrawing = false;
  let lastDrawCell = -1;
  let presetTimers = [];

  function cancelPresets() {
    for (const id of presetTimers) clearTimeout(id);
    presetTimers = [];
  }

  function schedule(fn, ms) {
    const id = setTimeout(fn, ms);
    presetTimers.push(id);
  }

  function renderStoryCopy() {
    const beat = STORY_BEATS[storyBeat];
    const copy = beat[domain];
    const d = DOMAIN_LABELS[domain];

    ui.storyMazeTitle.textContent = copy.mazeTitle;
    if (storyBeat === 3 && sim.noise_disruption()) {
      ui.storyMazeCaption.textContent = domain === 'ml'
        ? 'Static shreds batch replay!'
        : 'Crimson static shreds replay!';
    } else if (storyBeat === 0 && sim.mode() === MODE_RECALL) {
      ui.storyMazeCaption.textContent = `Cortex recall stalled: ${sim.recalled_len()}/${primaryPath.length || CLEAN_DEMO_PATH.length}`;
    } else if (storyBeat === 0 && primaryPath.length >= CLEAN_DEMO_PATH.length && activeWalkCell === -1) {
      ui.storyMazeCaption.textContent = 'Drag any route to test!';
    } else {
      ui.storyMazeCaption.textContent = copy.mazeCaption;
    }

    ui.storyStepLabel.textContent = copy.step;
    ui.storyQuestion.textContent = copy.question;
    ui.storyBody.innerHTML = copy.body;
    ui.storyStLbl.textContent = d.shortTerm;
    ui.storyLtLbl.textContent = d.longTerm;
    ui.storyNoiseLbl.textContent = domain === 'ml' ? 'Clutter Weights' : 'Noise Clutter';

    ui.storyDots.forEach((dot, idx) => {
      dot.classList.toggle('active', idx === storyBeat);
    });

    ui.storyPrev.disabled = storyBeat === 0;
    ui.storyNext.textContent = copy.next;

    // Update dynamic contrast action button label for live-toggled beats.
    if (storyBeat === 2) {
      ui.storyAction.textContent = speedMult >= 1.8 ? 'Normal Speed (1x)' : copy.action;
    } else if (storyBeat === 3 && sim.noise_disruption()) {
      ui.storyAction.textContent = domain === 'ml' ? 'Restore Clean Distill' : 'Restore Clean Sleep';
    } else {
      ui.storyAction.textContent = copy.action;
    }
    ui.storyAction.className = copy.actionTone
      ? `story-contrast-btn ${copy.actionTone}`
      : 'story-contrast-btn';
    ui.storyAction.hidden = !copy.action;
  }

  function applyDomainLabels() {
    const d = DOMAIN_LABELS[domain];
    const isMl = domain === 'ml';
    ui.btnDomain.setAttribute('aria-pressed', String(isMl));
    ui.domainOpts.forEach((el) => {
      const isNeuroOpt = el.dataset.domain === 'neuro';
      el.classList.toggle('is-active-neuro', !isMl && isNeuroOpt);
      el.classList.toggle('is-active-ml', isMl && !isNeuroOpt);
    });

    ui.appSubtitle.textContent = d.subtitle;
    ui.mazeTitle.textContent = d.mazeTitle;
    ui.mazeLegendWake.textContent = d.mazeLegendWake;
    ui.mazeLegendRecall.textContent = d.mazeLegendRecall;
    ui.mazeHint.textContent = d.mazeHint;
    ui.telemetryTitle.textContent = d.telemetryTitle;
    ui.lblShortTerm.textContent = d.shortTerm;
    ui.lblLongTerm.textContent = d.longTerm;
    ui.lblSynapses.textContent = d.synapses;
    ui.lblFwdCount.textContent = d.fwdCount;
    ui.lblRevCount.textContent = d.revCount;
    ui.lblPrunedCount.textContent = d.prunedCount;
    ui.legCyan.textContent = d.legCyan;
    ui.legViolet.textContent = d.legViolet;
    ui.legMagenta.textContent = d.legMagenta;
    ui.legGold.textContent = d.legGold;
    ui.legCrimson.textContent = d.legCrimson;
    ui.presetsTitle.textContent = d.presetsTitle;
    ui.presetNormal.textContent = d.presetNormal;
    ui.presetAllNighter.textContent = d.presetAllNighter;
    ui.presetFragmented.textContent = d.presetFragmented;
    ui.presetReset.textContent = d.presetReset;
    ui.modeWake.textContent = d.modeWake;
    ui.modeSleep.textContent = d.modeSleep;
    ui.modeRecall.textContent = d.modeRecall;
    ui.lblNoiseToggle.textContent = d.noiseToggle;
    renderStoryCopy();
    syncModeIndicators();
  }

  function syncModeIndicators() {
    const d = DOMAIN_LABELS[domain];
    const m = sim.mode();
    const noisy = sim.noise_disruption();

    ui.modeWake.classList.toggle('active', m === MODE_WAKE);
    ui.modeSleep.classList.toggle('active', m === MODE_DEEP_SLEEP);
    ui.modeRecall.classList.toggle('active', m === MODE_RECALL);
    ui.modeWake.setAttribute('aria-pressed', String(m === MODE_WAKE));
    ui.modeSleep.setAttribute('aria-pressed', String(m === MODE_DEEP_SLEEP));
    ui.modeRecall.setAttribute('aria-pressed', String(m === MODE_RECALL));
    ui.toggleNoise.setAttribute('aria-pressed', String(noisy));

    if (m === MODE_DEEP_SLEEP && noisy) {
      ui.phasePill.textContent = d.phaseDisrupted;
      ui.phasePill.dataset.mode = 'disrupted';
      ui.lfpRegime.textContent = d.regimeDisrupted;
      ui.lfpRegime.className = 'status-tag status-crimson';
    } else if (m === MODE_DEEP_SLEEP) {
      ui.phasePill.textContent = d.phaseSleep;
      ui.phasePill.dataset.mode = 'sleep';
      ui.lfpRegime.textContent = d.regimeSleep;
      ui.lfpRegime.className = 'status-tag status-violet';
    } else if (m === MODE_RECALL) {
      ui.phasePill.textContent = d.phaseRecall;
      ui.phasePill.dataset.mode = 'recall';
      ui.lfpRegime.textContent = d.regimeRecall;
      ui.lfpRegime.className = 'status-tag status-gold';
    } else {
      ui.phasePill.textContent = d.phaseWake;
      ui.phasePill.dataset.mode = 'wake';
      ui.lfpRegime.textContent = d.regimeWake;
      ui.lfpRegime.className = 'status-tag status-cyan';
    }
  }

  function clearAllPaths() {
    primaryPath = [];
    extraPaths = [];
    recallOverlay = [];
    ui.mazeRecallStatus.textContent = 'Draw path';
    ui.mazeRecallStatus.className = 'status-tag';
  }

  function triggerRecall() {
    cancelPresets();
    const startCell = primaryPath.length > 0 ? primaryPath[0] : 0;
    sim.start_cortex_recall(startCell);
    ui.presetStatus.textContent = 'Cortex-Only Recall';
    syncModeIndicators();
  }

  function hardReset() {
    cancelPresets();
    sim.reset();
    clearAllPaths();
    activeWalkCell = -1;
    ui.presetStatus.textContent = 'Interactive';
    syncModeIndicators();
  }

  // --- Preset Sequences ---
  function runNormalPreset() {
    hardReset();
    ui.presetStatus.textContent = 'Learning path…';
    const path = CLEAN_DEMO_PATH;
    let idx = 0;

    const stepLearn = () => {
      if (idx < path.length) {
        const cell = path[idx++];
        primaryPath.push(cell);
        sim.explore_cell(cell, 3);
        syncModeIndicators();
        schedule(stepLearn, 105);
      } else {
        ui.presetStatus.textContent = '10x Sleep Replay';
        sim.set_noise_disruption(false);
        sim.set_mode(MODE_DEEP_SLEEP);
        syncModeIndicators();
      }
    };
    stepLearn();
  }

  function runAllNighterPreset() {
    hardReset();
    ui.presetStatus.textContent = domain === 'ml' ? 'Catastrophic Forgetting' : 'All-Nighter Overload';
    primaryPath = [];
    extraPaths = [];

    const flatSteps = [];
    OVERLOAD_PATHS.forEach((p, pIdx) => {
      p.forEach((cell) => flatSteps.push({ pIdx, cell }));
    });
    let idx = 0;
    let curGroup = -1;

    const stepOverload = () => {
      if (idx < flatSteps.length) {
        const { pIdx, cell } = flatSteps[idx++];
        if (pIdx === 0) {
          primaryPath.push(cell);
        } else {
          if (pIdx !== curGroup) {
            extraPaths.push([]);
            curGroup = pIdx;
          }
          extraPaths[extraPaths.length - 1].push(cell);
        }
        // Heavy daytime noise + overlapping hubs without sleep consolidation.
        sim.explore_cell(cell, 7);
        syncModeIndicators();
        schedule(stepOverload, 52);
      } else {
        ui.mazeRecallStatus.textContent = 'Overloaded';
        ui.mazeRecallStatus.className = 'status-tag status-crimson';
      }
    };
    stepOverload();
  }

  function runFragmentedPreset() {
    hardReset();
    ui.presetStatus.textContent = 'Learning path…';
    const path = CLEAN_DEMO_PATH;
    let idx = 0;

    const stepLearn = () => {
      if (idx < path.length) {
        const cell = path[idx++];
        primaryPath.push(cell);
        sim.explore_cell(cell, 3);
        syncModeIndicators();
        schedule(stepLearn, 105);
      } else {
        ui.presetStatus.textContent = 'Fragmented Sleep';
        sim.set_noise_disruption(true);
        sim.set_mode(MODE_DEEP_SLEEP);
        syncModeIndicators();
      }
    };
    stepLearn();
  }

  // --- Story | Lab View & 5-Beat Guided Orchestration ---
  function encodeCleanPathSync(noiseBurst = 3) {
    hardReset();
    primaryPath = [...CLEAN_DEMO_PATH];
    for (const cell of primaryPath) {
      sim.explore_cell(cell, noiseBurst);
    }
    syncModeIndicators();
  }

  function animateCleanPathToWake(noiseBurst = 3, onDone = null) {
    hardReset();
    const path = CLEAN_DEMO_PATH;
    let idx = 0;
    const tick = () => {
      if (idx < path.length) {
        const cell = path[idx++];
        activeWalkCell = cell;
        primaryPath.push(cell);
        sim.explore_cell(cell, noiseBurst);
        syncModeIndicators();
        syncHudStats();
        schedule(tick, 240);
      } else {
        activeWalkCell = -1;
        renderStoryCopy();
        syncHudStats();
        if (onDone) onDone();
      }
    };
    tick();
  }

  function setView(view) {
    currentView = view === 'lab' ? 'lab' : 'story';
    const isStory = currentView === 'story';
    document.body.classList.toggle('view-story', isStory);
    document.body.classList.toggle('view-lab', !isStory);

    ui.viewStory.classList.toggle('active', isStory);
    ui.viewLab.classList.toggle('active', !isStory);
    ui.viewStory.setAttribute('aria-selected', String(isStory));
    ui.viewLab.setAttribute('aria-selected', String(!isStory));

    if (isStory && document.body.classList.contains('shorts-mode')) {
      document.body.classList.remove('shorts-mode');
      ui.btnShorts.setAttribute('aria-pressed', 'false');
      ui.btnShorts.textContent = '📱 9:16 Shorts Mode';
    }
    cancelPresets();
    if (isStory) {
      renderStoryCopy();
    }
    requestAnimationFrame(() => renderer.resize());
  }

  function goToBeat(idx) {
    const clamped = Math.max(0, Math.min(STORY_BEATS.length - 1, idx));
    storyBeat = clamped;
    cancelPresets();
    renderStoryCopy();

    if (clamped === 0) {
      // Beat 1: Fast wake trace in Hippocampus; Neocortex untouched.
      speedMult = 1.0;
      ui.speedSlider.value = '1.0';
      ui.speedValue.textContent = '1.0x';
      animateCleanPathToWake(3);
    } else if (clamped === 1) {
      // Beat 2: All-Nighter Overload / Catastrophic Forgetting (4 overlapping paths).
      speedMult = 1.0;
      runAllNighterPreset();
    } else if (clamped === 2) {
      // Beat 3: Clean 10x Sleep Replay (SWR) / Offline Knowledge Distillation.
      speedMult = 1.0;
      ui.speedSlider.value = '1.0';
      ui.speedValue.textContent = '1.0x';
      encodeCleanPathSync(3);
      sim.set_noise_disruption(false);
      sim.set_mode(MODE_DEEP_SLEEP);
      renderStoryCopy();
      syncModeIndicators();
    } else if (clamped === 3) {
      // Beat 4: Synaptic Pruning (SHY) with extra daytime clutter.
      speedMult = 1.0;
      encodeCleanPathSync(5);
      sim.set_noise_disruption(false);
      sim.set_mode(MODE_DEEP_SLEEP);
      renderStoryCopy();
      syncModeIndicators();
    } else if (clamped === 4) {
      // Beat 5: Proof — Cortex-Only Recall after real consolidation.
      speedMult = 1.0;
      const t = new Float32Array(wasmMemory.buffer, sim.telemetry_ptr(), sim.telemetry_len());
      if (primaryPath.length !== CLEAN_DEMO_PATH.length || t[1] < 0.7) {
        encodeCleanPathSync(3);
        sim.set_noise_disruption(false);
        sim.set_mode(MODE_DEEP_SLEEP);
        sim.advance_ms(1800);
      }
      sim.start_cortex_recall(primaryPath[0]);
      renderStoryCopy();
      syncModeIndicators();
    }
    syncHudStats();
    requestAnimationFrame(() => renderer.resize());
  }

  function handleStoryAction() {
    if (storyBeat === 0) {
      // Try Recall immediately before sleep — proves outer shell hasn't learned yet.
      sim.start_cortex_recall(primaryPath.length > 0 ? primaryPath[0] : CLEAN_DEMO_PATH[0]);
      syncModeIndicators();
    } else if (storyBeat === 1) {
      runAllNighterPreset();
    } else if (storyBeat === 2) {
      speedMult = speedMult >= 1.8 ? 1.0 : 2.0;
      ui.speedSlider.value = speedMult.toFixed(1);
      ui.speedValue.textContent = `${speedMult.toFixed(1)}x`;
      renderStoryCopy();
    } else if (storyBeat === 3) {
      const nextNoisy = !sim.noise_disruption();
      encodeCleanPathSync(5);
      sim.set_noise_disruption(nextNoisy);
      sim.set_mode(MODE_DEEP_SLEEP);
      renderStoryCopy();
      syncModeIndicators();
    } else if (storyBeat === 4) {
      sim.start_cortex_recall(primaryPath.length > 0 ? primaryPath[0] : CLEAN_DEMO_PATH[0]);
      syncModeIndicators();
    }
    syncHudStats();
  }

  // --- Wire UI Events ---
  ui.viewStory.addEventListener('click', () => {
    setView('story');
    goToBeat(storyBeat);
  });

  ui.viewLab.addEventListener('click', () => {
    setView('lab');
  });

  ui.storyPrev.addEventListener('click', () => {
    if (storyBeat > 0) goToBeat(storyBeat - 1);
  });

  ui.storyNext.addEventListener('click', () => {
    if (storyBeat < STORY_BEATS.length - 1) {
      goToBeat(storyBeat + 1);
    } else {
      setView('lab');
    }
  });

  ui.storyAction.addEventListener('click', handleStoryAction);

  ui.storyDots.forEach((dot) => {
    dot.addEventListener('click', () => {
      const idx = parseInt(dot.dataset.beat, 10);
      if (!Number.isNaN(idx)) goToBeat(idx);
    });
  });

  window.addEventListener('keydown', (e) => {
    if (currentView !== 'story') return;
    if (e.key === 'ArrowRight' && storyBeat < STORY_BEATS.length - 1) {
      goToBeat(storyBeat + 1);
    } else if (e.key === 'ArrowLeft' && storyBeat > 0) {
      goToBeat(storyBeat - 1);
    }
  });

  ui.btnDomain.addEventListener('click', () => {
    domain = domain === 'neuro' ? 'ml' : 'neuro';
    applyDomainLabels();
  });

  ui.btnShorts.addEventListener('click', () => {
    const active = document.body.classList.toggle('shorts-mode');
    ui.btnShorts.setAttribute('aria-pressed', String(active));
    ui.btnShorts.textContent = active ? '✕ Exit 9:16 Mode' : '📱 9:16 Shorts Mode';
    requestAnimationFrame(() => renderer.resize());
  });

  ui.modeWake.addEventListener('click', () => {
    cancelPresets();
    sim.set_mode(MODE_WAKE);
    ui.presetStatus.textContent = 'Wake';
    syncModeIndicators();
  });

  ui.modeSleep.addEventListener('click', () => {
    cancelPresets();
    sim.set_mode(MODE_DEEP_SLEEP);
    ui.presetStatus.textContent = sim.noise_disruption() ? 'Fragmented Sleep' : 'Deep Sleep';
    syncModeIndicators();
  });

  ui.modeRecall.addEventListener('click', () => {
    triggerRecall();
  });

  ui.toggleNoise.addEventListener('click', () => {
    const next = !sim.noise_disruption();
    sim.set_noise_disruption(next);
    syncModeIndicators();
  });

  ui.speedSlider.addEventListener('input', () => {
    speedMult = parseFloat(ui.speedSlider.value);
    ui.speedValue.textContent = `${speedMult.toFixed(1)}x`;
  });

  ui.presetNormal.addEventListener('click', runNormalPreset);
  ui.presetAllNighter.addEventListener('click', runAllNighterPreset);
  ui.presetFragmented.addEventListener('click', runFragmentedPreset);
  ui.presetReset.addEventListener('click', hardReset);

  // --- 2D Spatial Maze Pointer Drawing (shared by Lab & Story canvases) ---
  function cellFromEvent(canvas, e) {
    const rect = canvas.getBoundingClientRect();
    const x = Math.min(rect.width - 1, Math.max(0, e.clientX - rect.left));
    const y = Math.min(rect.height - 1, Math.max(0, e.clientY - rect.top));
    const col = Math.min(GRID_DIM - 1, Math.floor((x / rect.width) * GRID_DIM));
    const row = Math.min(GRID_DIM - 1, Math.floor((y / rect.height) * GRID_DIM));
    return row * GRID_DIM + col;
  }

  function visitMazeCell(cell) {
    if (cell === lastDrawCell) return;
    if (lastDrawCell >= 0) {
      const interp = bresenhamCells(lastDrawCell, cell);
      for (let i = 1; i < interp.length; i++) {
        const c = interp[i];
        primaryPath.push(c);
        sim.explore_cell(c, 2);
      }
    } else {
      primaryPath.push(cell);
      sim.explore_cell(cell, 2);
    }
    activeWalkCell = cell;
    lastDrawCell = cell;
    syncModeIndicators();
    syncHudStats();
  }

  function bindMazeInteraction(canvas) {
    canvas.addEventListener('pointerdown', (e) => {
      cancelPresets();
      canvas.setPointerCapture(e.pointerId);
      isDrawing = true;
      recallOverlay = [];
      if (sim.mode() !== MODE_WAKE) {
        sim.set_mode(MODE_WAKE);
      }
      lastDrawCell = -1;
      primaryPath = [];
      extraPaths = [];
      visitMazeCell(cellFromEvent(canvas, e));
      ui.presetStatus.textContent = 'Custom path';
    });

    canvas.addEventListener('pointermove', (e) => {
      if (!isDrawing) return;
      visitMazeCell(cellFromEvent(canvas, e));
    });

    const endDraw = () => {
      isDrawing = false;
      lastDrawCell = -1;
      activeWalkCell = -1;
    };
    canvas.addEventListener('pointerup', endDraw);
    canvas.addEventListener('pointercancel', endDraw);
  }

  bindMazeInteraction(mazeCanvas);
  bindMazeInteraction(storyMazeCanvas);

  // Keep canvas crisp with ResizeObserver.
  const resizeObserver = new ResizeObserver(() => {
    renderer.resize();
  });
  resizeObserver.observe(stageEl);

  // --- Draw Helpers (Zero-Copy Views) ---
  function drawMazeTo(ctx, canvas, buffer) {
    const w = canvas.width;
    const h = canvas.height;
    const cellW = w / GRID_DIM;
    const cellH = h / GRID_DIM;

    ctx.fillStyle = '#050811';
    ctx.fillRect(0, 0, w, h);

    // Zero-copy live place-cell flash heatmap from WASM memory.
    const flashes = new Float32Array(buffer, sim.hipp_cell_flash_ptr(), 64);
    const hues = new Float32Array(buffer, sim.hipp_cell_hue_ptr(), 64);

    for (let i = 0; i < 64; i++) {
      const r = Math.floor(i / GRID_DIM);
      const c = i % GRID_DIM;
      const x = c * cellW;
      const y = r * cellH;
      const fl = flashes[i];
      if (fl > 0.03) {
        const hueId = hues[i];
        let rgb = '56,189,248';
        if (hueId > 3.5) rgb = '251,113,133';
        else if (hueId > 2.5) rgb = '251,191,36';
        else if (hueId > 1.5) rgb = '244,114,182';
        else if (hueId > 0.5) rgb = '192,132,252';
        ctx.fillStyle = `rgba(${rgb}, ${(fl * 0.62).toFixed(3)})`;
        ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
      }
      ctx.strokeStyle = 'rgba(255,255,255,0.08)';
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, cellW, cellH);
    }

    const centerOf = (cell) => [
      (cell % GRID_DIM + 0.5) * cellW,
      (Math.floor(cell / GRID_DIM) + 0.5) * cellH,
    ];

    // Overlapping extra paths (All-Nighter Crash).
    for (const p of extraPaths) {
      if (p.length < 2) continue;
      ctx.save();
      ctx.strokeStyle = 'rgba(251, 113, 133, 0.78)';
      ctx.lineWidth = Math.max(2, w * 0.011);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      p.forEach((cell, idx) => {
        const [px, py] = centerOf(cell);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Primary daytime Wake path (solid cyan).
    if (primaryPath.length >= 1) {
      ctx.save();
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = Math.max(2.6, w * 0.015);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (primaryPath.length >= 2) {
        ctx.beginPath();
        primaryPath.forEach((cell, idx) => {
          const [px, py] = centerOf(cell);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
      }
      const [sx, sy] = centerOf(primaryPath[0]);
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(sx, sy, Math.max(4, w * 0.022), 0, Math.PI * 2);
      ctx.fill();
      if (primaryPath.length > 1) {
        const [ex, ey] = centerOf(primaryPath[primaryPath.length - 1]);
        ctx.fillStyle = '#f472b6';
        ctx.beginPath();
        ctx.arc(ex, ey, Math.max(3.6, w * 0.02), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Glowing walker ring highlights the active tile being walked/drawn right now.
    if (activeWalkCell >= 0 && activeWalkCell < 64) {
      const [wx, wy] = centerOf(activeWalkCell);
      ctx.save();
      ctx.strokeStyle = '#e0f2fe';
      ctx.lineWidth = Math.max(2, w * 0.012);
      ctx.beginPath();
      ctx.arc(wx, wy, cellW * 0.36, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    // Cortex-Only Recall overlay (dashed amber gold).
    const rLen = sim.recalled_len();
    if (rLen > 0) {
      const rSeq = new Uint8Array(buffer, sim.recalled_ptr(), rLen);
      recallOverlay = Array.from(rSeq);
      ctx.save();
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = Math.max(2.4, w * 0.013);
      ctx.setLineDash([Math.max(4, w * 0.026), Math.max(3, w * 0.018)]);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (rLen >= 2) {
        ctx.beginPath();
        for (let i = 0; i < rLen; i++) {
          const [px, py] = centerOf(rSeq[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      for (let i = 0; i < rLen; i++) {
        const [px, py] = centerOf(rSeq[i]);
        ctx.fillStyle = '#fbbf24';
        ctx.beginPath();
        ctx.arc(px, py, Math.max(2.6, w * 0.015), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }
  }

  function drawLfp(buffer, mode, noisy) {
    const w = lfpCanvas.width;
    const h = lfpCanvas.height;
    const len = sim.lfp_len();
    const lfp = new Float32Array(buffer, sim.lfp_ptr(), len);

    lfpCtx.fillStyle = '#04070d';
    lfpCtx.fillRect(0, 0, w, h);

    // Subtle center baseline.
    lfpCtx.strokeStyle = 'rgba(255,255,255,0.07)';
    lfpCtx.lineWidth = 1;
    lfpCtx.beginPath();
    lfpCtx.moveTo(0, h * 0.5);
    lfpCtx.lineTo(w, h * 0.5);
    lfpCtx.stroke();

    let stroke = '#38bdf8';
    if (mode === MODE_DEEP_SLEEP && noisy) stroke = '#fb7185';
    else if (mode === MODE_DEEP_SLEEP) stroke = '#c084fc';
    else if (mode === MODE_RECALL) stroke = '#fbbf24';

    lfpCtx.strokeStyle = stroke;
    lfpCtx.lineWidth = 1.8;
    lfpCtx.beginPath();
    for (let i = 0; i < len; i++) {
      const x = (i / (len - 1)) * w;
      const y = h * 0.5 - lfp[i] * (h * 0.41);
      if (i === 0) lfpCtx.moveTo(x, y);
      else lfpCtx.lineTo(x, y);
    }
    lfpCtx.stroke();
  }

  // Expose minimal read-only inspection handle for automated QA checks.
  window.__SLEEP_SANDBOX__ = {
    getState: () => {
      const t = new Float32Array(wasmMemory.buffer, sim.telemetry_ptr(), sim.telemetry_len());
      const rLen = sim.recalled_len();
      const recalled = rLen > 0 ? Array.from(new Uint8Array(wasmMemory.buffer, sim.recalled_ptr(), rLen)) : [];
      return {
        view: currentView,
        storyBeat,
        mode: sim.mode(),
        noiseDisruption: sim.noise_disruption(),
        shortTerm: t[0],
        longTerm: t[1],
        plasticSynapses: t[2],
        noiseSynapses: t[3],
        noisePct: t[4],
        fwdReplays: t[5],
        revReplays: t[6],
        pruned: t[7],
        recalled,
        primaryPath: [...primaryPath],
        floatFbo: renderer.activeFloatFbo,
        fps: smoothedFps,
      };
    },
    advanceMs: (ms) => sim.advance_ms(ms),
    setView: (v) => setView(v),
    goToBeat: (idx) => goToBeat(idx),
  };

  function syncHudStats() {
    const buffer = wasmMemory.buffer;
    const t = new Float32Array(buffer, sim.telemetry_ptr(), sim.telemetry_len());
    const mode = Math.round(t[10]);
    const stPct = Math.round(t[0] * 100);
    const ltPct = Math.round(t[1] * 100);
    const plasticCount = Math.round(t[2]);
    const noisePct = Math.round(t[4]);
    const recalledCount = sim.recalled_len();

    ui.valShortTerm.textContent = `${stPct}%`;
    ui.barShortTerm.style.transform = `scaleX(${t[0].toFixed(3)})`;
    ui.valLongTerm.textContent = `${ltPct}%`;
    ui.barLongTerm.style.transform = `scaleX(${t[1].toFixed(3)})`;
    ui.valSynapses.textContent = `${plasticCount} · ${noisePct}%`;
    ui.barNoise.style.transform = `scaleX(${Math.min(1, t[4] / 100).toFixed(3)})`;

    ui.storyStVal.textContent = `${stPct}%`;
    ui.storyLtVal.textContent = `${ltPct}%`;
    ui.storyNoiseVal.textContent = `${noisePct}%`;

    ui.valFwdCount.textContent = String(Math.round(t[5]));
    ui.valRevCount.textContent = String(Math.round(t[6]));
    ui.valPrunedCount.textContent = String(Math.round(t[7]));

    if (mode === MODE_RECALL) {
      const expectedLen = primaryPath.length || 0;
      if (expectedLen > 0) {
        const ok = recalledCount >= expectedLen;
        const label = `${recalledCount}/${expectedLen} ${ok ? 'Consolidated' : 'Partial'}`;
        const cls = ok ? 'status-tag status-gold' : 'status-tag status-crimson';
        ui.mazeRecallStatus.textContent = label;
        ui.mazeRecallStatus.className = cls;
        ui.storyMazeBadge.textContent = ok ? `${recalledCount}/${expectedLen} Gold` : `${recalledCount}/${expectedLen} Only`;
        ui.storyMazeBadge.className = cls;
      } else {
        ui.mazeRecallStatus.textContent = `${recalledCount} recalled`;
        ui.mazeRecallStatus.className = 'status-tag status-gold';
        ui.storyMazeBadge.textContent = `${recalledCount} recalled`;
        ui.storyMazeBadge.className = 'status-tag status-gold';
      }
      if (storyBeat === 0 && currentView === 'story') {
        ui.storyMazeCaption.textContent = `Cortex recall stalled: ${recalledCount}/${primaryPath.length || CLEAN_DEMO_PATH.length}`;
      }
    } else if (extraPaths.length > 0) {
      ui.mazeRecallStatus.textContent = 'Overloaded';
      ui.mazeRecallStatus.className = 'status-tag status-crimson';
      ui.storyMazeBadge.textContent = 'Overloaded';
      ui.storyMazeBadge.className = 'status-tag status-crimson';
    } else if (mode === MODE_DEEP_SLEEP) {
      if (t[11] > 0.5) {
        ui.storyMazeBadge.textContent = 'Static!';
        ui.storyMazeBadge.className = 'status-tag status-crimson';
      } else {
        ui.storyMazeBadge.textContent = '10x Replay';
        ui.storyMazeBadge.className = 'status-tag status-violet';
      }
    } else if (primaryPath.length > 0) {
      ui.mazeRecallStatus.textContent = `${primaryPath.length} cells`;
      ui.mazeRecallStatus.className = 'status-tag status-cyan';
      ui.storyMazeBadge.textContent = activeWalkCell >= 0
        ? `Step ${primaryPath.length}/${CLEAN_DEMO_PATH.length}`
        : `${primaryPath.length} tiles`;
      ui.storyMazeBadge.className = 'status-tag status-cyan';
    }
  }

  // --- Main Zero-Copy 60 FPS Animation Loop ---
  let lastNow = performance.now();
  let smoothedFps = 60;
  let hudTick = 0;

  applyDomainLabels();

  function frame(now) {
    const dt = Math.min(0.05, Math.max(0.001, (now - lastNow) * 0.001));
    lastNow = now;
    smoothedFps = smoothedFps * 0.9 + (1.0 / dt) * 0.1;

    sim.step(dt, speedMult);
    const buffer = wasmMemory.buffer;

    renderer.render(sim, wasmMemory, dt);
    if (currentView === 'story') {
      drawMazeTo(storyMazeCtx, storyMazeCanvas, buffer);
    } else {
      drawMazeTo(mazeCtx, mazeCanvas, buffer);
    }

    const t = new Float32Array(buffer, sim.telemetry_ptr(), sim.telemetry_len());
    const mode = Math.round(t[10]);
    const noisy = t[11] > 0.5;
    drawLfp(buffer, mode, noisy);

    hudTick++;
    if (hudTick % 4 === 0) {
      syncHudStats();
      if (hudTick % 16 === 0) {
        ui.fpsReadout.textContent = `${Math.round(smoothedFps)} FPS · WASM SoA`;
      }
    }

    requestAnimationFrame(frame);
  }

  // Launch directly into Beat 1 of the guided 3b1b Story mode.
  setView('story');
  goToBeat(0);
  syncHudStats();
  requestAnimationFrame(frame);
}

boot();
