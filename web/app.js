import init, { SleepSnn } from './pkg/sleep_snn.js?v=4';
import { WebGLRenderer } from './webgl_renderer.js?v=12';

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
    mazeHint: 'Drag a new route (resets) → then tap Sleep',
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
    tips: {
      regime: 'Simulated brainwave: 6 Hz Theta in Wake, 150–250 Hz Sharp-Wave Ripples in Sleep',
      shortTerm: 'Fast temporary memory stored in the inner blue Hippocampus core',
      longTerm: 'Slow permanent memory consolidated into the outer gold Neocortex shell',
      synapses: 'Active plastic links vs. % random daytime clutter',
      fwdCount: "Fwd SWR: Fast-forward 10x replay copying today's path into long-term cortex",
      revCount: 'Rev SWR: Backward replay reinforcing the route from goal back to start',
      prunedCount: 'SHY Pruning: Weak un-replayed noise links scaled down and removed during sleep',
    },
  },
  ml: {
    subtitle: 'Experience Replay Buffer → Slow-Weight Backbone',
    mazeTitle: '8×8 State Trajectory',
    mazeLegendWake: 'Rollout trace',
    mazeLegendRecall: 'Backbone rollout',
    mazeHint: 'Drag a new rollout (resets) → then tap Distill',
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
    regimeWake: 'Online Rollout',
    regimeSleep: '10x Batch Replay',
    regimeDisrupted: 'Gradient Static',
    regimeRecall: 'Inference Wave',
    tips: {
      regime: 'Training regime: Live online rollout in Wake, 10x offline mini-batch replay in Sleep',
      shortTerm: 'Recent state transitions stored in the fast external Experience Replay Buffer',
      longTerm: 'Knowledge distilled into the slow 4-layer feed-forward MLP weights',
      synapses: 'Active buffer & model weights vs. % noisy clutter samples',
      fwdCount: 'Fwd Distill: Mini-batch replay passes distilling transitions into the MLP',
      revCount: 'Rev TD: Goal-to-start credit-assignment replay passes',
      prunedCount: 'Weight Decay & Pruning: Low-magnitude clutter weights decayed to zero and dropped',
    },
  },
};

const CLEAN_DEMO_PATH = [8, 9, 10, 18, 26, 34, 42, 43];
const WARMUP_PATH = [10, 18, 26, 34, 42, 43, 44];
const OVERLOAD_PATHS = [
  [0, 1, 2, 10, 18, 26, 34, 42],
  [7, 15, 14, 22, 21, 29, 37, 45],
  [56, 48, 40, 32, 33, 34, 35, 36],
  [59, 51, 43, 35, 27, 19, 11, 3],
];

const STORY_BEATS = [
  {
    bridgeNeuro: '🧠 Brain: Recurrent SNN',
    bridgeMl: '🤖 AI: Buffer → 4-Layer MLP',
    neuro: {
      step: 'Meet the Map',
      question: 'First: how does this 3D brain learn one memory?',
      body: 'Dots are neurons; <span class="hl-cyan">recurrent links</span> wire paths as you walk. Brains split memory into a fast <span class="hl-cyan">blue core</span> and a slow <span class="hl-gold">gold shell</span>.',
      mazeTitle: '2D World',
      mazeCaption: '64 tiles = 64 blue cells',
      action: '',
      actionTone: '',
      next: 'Next →',
    },
    ml: {
      step: 'Meet the Map',
      question: 'First: how does an AI mirror those exact two layers?',
      body: 'Left is a passive <span class="hl-cyan">Replay Buffer</span> (stored states, no lateral links). Right is a feed-forward <span class="hl-gold">4-layer MLP</span> trained left-to-right.',
      mazeTitle: '2D States',
      mazeCaption: '64 states = 64 left buffer nodes',
      action: '',
      actionTone: '',
      next: 'Next →',
    },
  },
  {
    bridgeNeuro: '🧠 Cramming Overwrite',
    bridgeMl: '🤖 Catastrophic Forgetting',
    neuro: {
      step: 'Why Cramming Crashes',
      question: 'Why does pulling an all-nighter erase what you studied earlier?',
      body: 'All memories share the same 64 blue cells. Cramming 4 routes traps <span class="hl-crimson">red noise</span> and overwrites old paths — while slow <span class="hl-gold">gold</span> stays at 0%.',
      mazeTitle: '2D World',
      mazeCaption: '4 crossing routes → hub clash',
      action: 'Test Recall',
      actionTone: 'is-gold',
      next: 'Next →',
    },
    ml: {
      step: 'Why Online Training Crashes',
      question: 'Why do AI models forget old skills when trained on new data?',
      body: 'All tasks share the same 64 nodes. Training straight on 4 rollouts packs <span class="hl-crimson">clutter</span> and wipes earlier skills — while the slow <span class="hl-gold">Base Model</span> learns 0%.',
      mazeTitle: '2D States',
      mazeCaption: '4 crossing rollouts → clash',
      action: 'Test Eval',
      actionTone: 'is-gold',
      next: 'Next →',
    },
  },
  {
    bridgeNeuro: '🧠 10x Sleep Replay (SWR)',
    bridgeMl: '🤖 Experience Replay & Distillation',
    neuro: {
      step: 'Offline Replay',
      question: 'How do you train slow memory without repeating the day?',
      body: 'Go quiet. The inner <span class="hl-cyan">fast core</span> self-replays today\'s path at 10x speed, sending <span class="hl-violet">violet pulses</span> outward so the slow <span class="hl-gold">outer shell</span> learns in dozens of tiny, safe steps.',
      mazeTitle: '2D World',
      mazeCaption: 'Live 10x replay across tiles',
      action: 'Speed 2×',
      actionTone: 'is-cyan',
      next: 'Next →',
    },
    ml: {
      step: 'Offline Replay',
      question: 'How do you train the base model without re-collecting data?',
      body: 'Pause live input. The <span class="hl-cyan">Replay Buffer</span> re-runs old steps at 10x speed, sending <span class="hl-violet">violet pulses</span> outward so the <span class="hl-gold">Base Model</span> learns smoothly without a destructive jump.',
      mazeTitle: '2D States',
      mazeCaption: 'Live 10x batch replay heat',
      action: 'Speed 2×',
      actionTone: 'is-cyan',
      next: 'Next →',
    },
  },
  {
    bridgeNeuro: '🧠 Synaptic Pruning (SHY)',
    bridgeMl: '🤖 Weight Decay & Pruning',
    neuro: {
      step: 'Dropping Noise',
      question: "Why doesn't sleep copy all that red noise into memory too?",
      body: 'During sleep, every fast link fades slightly. Real paths <span class="hl-cyan">replay and stay strong</span>, while random <span class="hl-crimson">noise links</span> never repeat and quietly vanish.',
      mazeTitle: '2D World',
      mazeCaption: 'Noise fades · route stays sharp',
      action: 'Add Noise',
      actionTone: '',
      next: 'Next →',
    },
    ml: {
      step: 'Dropping Noise',
      question: "Why doesn't replay memorize the random clutter too?",
      body: 'Every link shrinks slightly each pass. Real patterns <span class="hl-cyan">replay and stay strong</span>, while random <span class="hl-crimson">clutter weights</span> shrink to zero and drop away.',
      mazeTitle: '2D States',
      mazeCaption: 'Clutter decays · trace survives',
      action: 'Noisy Replay',
      actionTone: '',
      next: 'Next →',
    },
  },
  {
    bridgeNeuro: '🧠 Cortex Recall (core off)',
    bridgeMl: '🤖 Standalone Eval (buffer off)',
    neuro: {
      step: 'The Proof',
      question: 'Did the slow outer shell truly learn it — without the noise?',
      body: 'Switch the inner <span class="hl-cyan">fast core</span> completely off and spark only the first <span class="hl-gold">outer shell</span> node. It walks all 8 tiles alone — the exact trick both brains and AI rely on.',
      mazeTitle: '2D World',
      mazeCaption: 'Dashed gold = outer shell only',
      action: 'Replay Recall',
      actionTone: 'is-gold',
      next: 'Open Lab →',
    },
    ml: {
      step: 'The Proof',
      question: 'Can the base model recall it with the buffer removed?',
      body: 'Disconnect the <span class="hl-cyan">Replay Buffer</span> and trigger only the first <span class="hl-gold">Base Model</span> node. It reproduces all 8 steps cleanly — why AI pairs replay with weight decay.',
      mazeTitle: '2D States',
      mazeCaption: 'Dashed gold = base model only',
      action: 'Replay Eval',
      actionTone: 'is-gold',
      next: 'Open Lab →',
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
    lblShorts: document.getElementById('lbl-shorts-toggle'),
    btnTools: document.getElementById('btn-tools-toggle'),
    toolsPopover: document.getElementById('tools-popover'),
    viewStory: document.getElementById('view-story'),
    viewLab: document.getElementById('view-lab'),
    topbar: document.querySelector('.hud-topbar'),
    upperRow: document.querySelector('.hud-upper-row'),
    bottomRow: document.querySelector('.hud-bottom-row'),
    dockPanel: document.querySelector('.dock-panel'),
    storyCard: document.getElementById('story-card'),

    storyMazeTitle: document.getElementById('story-maze-title'),
    storyMazeBadge: document.getElementById('story-maze-badge'),
    storyMazeCaption: document.getElementById('story-maze-caption'),
    storyStepLabel: document.getElementById('story-step-label'),
    storyDots: document.querySelectorAll('.story-dot'),
    storyQuestion: document.getElementById('story-question'),
    storyBody: document.getElementById('story-body'),
    bridgeNeuro: document.getElementById('bridge-neuro'),
    bridgeMl: document.getElementById('bridge-ml'),
    storyStats: document.querySelector('.story-stats'),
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
    wasmExports = await init({ module_or_path: './pkg/sleep_snn_bg.wasm?v=2' });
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
  let hoveredMazeCell = -1;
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
    } else if (storyBeat === 1 && sim.mode() === MODE_RECALL) {
      ui.storyMazeCaption.textContent = `Cortex recall stalled: ${sim.recalled_len()}/${primaryPath.length || OVERLOAD_PATHS[0].length}`;
    } else {
      ui.storyMazeCaption.textContent = copy.mazeCaption;
    }

    ui.storyStepLabel.textContent = copy.step;
    ui.storyQuestion.textContent = copy.question;
    ui.storyBody.innerHTML = copy.body;
    ui.bridgeNeuro.textContent = beat.bridgeNeuro;
    ui.bridgeMl.textContent = beat.bridgeMl;
    ui.bridgeNeuro.classList.toggle('is-active', domain === 'neuro');
    ui.bridgeMl.classList.toggle('is-active', domain === 'ml');
    ui.bridgeNeuro.setAttribute('aria-pressed', String(domain === 'neuro'));
    ui.bridgeMl.setAttribute('aria-pressed', String(domain === 'ml'));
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
      ui.storyAction.textContent = speedMult >= 1.8 ? 'Speed 0.6×' : copy.action;
    } else if (storyBeat === 3 && sim.noise_disruption()) {
      ui.storyAction.textContent = domain === 'ml' ? 'Clean Distill' : 'Clean Sleep';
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
    if (d.tips) {
      ui.lfpRegime.title = d.tips.regime;
      ui.lblShortTerm.title = d.tips.shortTerm;
      ui.lblLongTerm.title = d.tips.longTerm;
      ui.lblSynapses.title = d.tips.synapses;
      ui.lblFwdCount.title = d.tips.fwdCount;
      ui.lblRevCount.title = d.tips.revCount;
      ui.lblPrunedCount.title = d.tips.prunedCount;
      if (ui.lblFwdCount.parentElement) ui.lblFwdCount.parentElement.title = d.tips.fwdCount;
      if (ui.lblRevCount.parentElement) ui.lblRevCount.parentElement.title = d.tips.revCount;
      if (ui.lblPrunedCount.parentElement) ui.lblPrunedCount.parentElement.title = d.tips.prunedCount;
    }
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
    renderer.setDomain(isMl);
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

  function computeRecallAccuracy(expected, recalled) {
    const total = expected.length;
    if (total === 0) {
      return { matched: 0, total: 0, pct: 0, status: 'Corrupted' };
    }
    let matched = 0;
    for (let i = 0; i < total; i++) {
      if (i < recalled.length && recalled[i] === expected[i]) matched++;
    }
    const pct = Math.round((matched / total) * 100);
    const status = pct >= 85 ? 'Consolidated' : pct >= 40 ? 'Partial' : 'Corrupted';
    return { matched, total, pct, status };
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
    syncHudStats();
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

  function animateWarmupPath() {
    hardReset();
    const path = WARMUP_PATH;
    const pulseWave = (firstPass) => {
      let idx = 0;
      const tick = () => {
        if (idx < path.length) {
          const cell = path[idx++];
          activeWalkCell = cell;
          if (firstPass) {
            primaryPath.push(cell);
          }
          // Zero daytime noise on Beat 1 so cold readers see a calm, clean map first.
          sim.explore_cell(cell, 0);
          syncModeIndicators();
          syncHudStats();
          schedule(tick, 120);
        } else {
          activeWalkCell = -1;
          renderStoryCopy();
          syncHudStats();
          schedule(() => pulseWave(false), 2200);
        }
      };
      tick();
    };
    pulseWave(true);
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

  function setToolsOpen(open) {
    if (!ui.toolsPopover || !ui.btnTools) return;
    ui.toolsPopover.hidden = !open;
    ui.btnTools.setAttribute('aria-expanded', String(open));
  }

  function toggleShortsMode(forceState) {
    const active = document.body.classList.toggle('shorts-mode', forceState);
    ui.btnShorts.setAttribute('aria-pressed', String(active));
    ui.lblShorts.textContent = active ? '✕ Exit 9:16 Mode' : '📱 9:16 Shorts Mode';
    requestAnimationFrame(() => {
      renderer.resize();
      updateSafeInsets();
    });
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

    if (isStory) {
      setToolsOpen(false);
      if (document.body.classList.contains('shorts-mode')) {
        document.body.classList.remove('shorts-mode');
        ui.btnShorts.setAttribute('aria-pressed', 'false');
        ui.lblShorts.textContent = '📱 9:16 Shorts Mode';
      }
    }
    cancelPresets();
    if (isStory) {
      renderStoryCopy();
    }
    requestAnimationFrame(() => {
      renderer.resize();
      updateSafeInsets();
    });
  }

  function goToBeat(idx) {
    const clamped = Math.max(0, Math.min(STORY_BEATS.length - 1, idx));
    storyBeat = clamped;
    cancelPresets();
    renderStoryCopy();

    if (clamped === 0) {
      // Beat 1: Clean, noise-free orientation walk so cold readers learn the map first.
      speedMult = 1.0;
      ui.speedSlider.value = '1.0';
      ui.speedValue.textContent = '1.0x';
      animateWarmupPath();
    } else if (clamped === 1) {
      // Beat 2: All-Nighter Overload / Catastrophic Forgetting (4 overlapping paths).
      speedMult = 1.0;
      runAllNighterPreset();
    } else if (clamped === 2) {
      // Beat 3: Clean 10x Sleep Replay (SWR) / Offline Knowledge Distillation at calm 0.6x
      // so readers watch Neocortex climb smoothly 0% -> 100% as violet bursts arrive.
      speedMult = 0.6;
      ui.speedSlider.value = '0.6';
      ui.speedValue.textContent = '0.6x';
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
    requestAnimationFrame(() => {
      renderer.resize();
      updateSafeInsets();
    });
  }

  function handleStoryAction() {
    if (storyBeat === 0) {
      // Let cold readers immediately morph Brain spheres <-> AI 8x8 tensor stack.
      domain = domain === 'neuro' ? 'ml' : 'neuro';
      applyDomainLabels();
    } else if (storyBeat === 1) {
      // Try Recall immediately after cramming — proves slow gold still stalls without sleep.
      sim.start_cortex_recall(primaryPath.length > 0 ? primaryPath[0] : OVERLOAD_PATHS[0][0]);
      syncModeIndicators();
    } else if (storyBeat === 2) {
      speedMult = speedMult >= 1.8 ? 0.6 : 2.0;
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
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const tag = e.target && e.target.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
    if (e.key === 'Escape' && ui.toolsPopover && !ui.toolsPopover.hidden) {
      setToolsOpen(false);
      return;
    }
    if ((e.key === 's' || e.key === 'S') && currentView === 'lab') {
      e.preventDefault();
      toggleShortsMode();
      return;
    }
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

  ui.bridgeNeuro.addEventListener('click', () => {
    if (domain !== 'neuro') {
      domain = 'neuro';
      applyDomainLabels();
    }
  });

  ui.bridgeMl.addEventListener('click', () => {
    if (domain !== 'ml') {
      domain = 'ml';
      applyDomainLabels();
    }
  });

  if (ui.btnTools) {
    ui.btnTools.addEventListener('click', (e) => {
      e.stopPropagation();
      setToolsOpen(ui.toolsPopover.hidden);
    });
  }

  document.addEventListener('click', (e) => {
    if (ui.toolsPopover && !ui.toolsPopover.hidden && !e.target.closest('.tools-wrap')) {
      setToolsOpen(false);
    }
  });

  ui.btnShorts.addEventListener('click', () => {
    toggleShortsMode();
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
      hardReset();
      canvas.setPointerCapture(e.pointerId);
      isDrawing = true;
      lastDrawCell = -1;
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

  function bindMazeHover(canvas) {
    canvas.addEventListener('pointermove', (e) => {
      const cell = cellFromEvent(canvas, e);
      hoveredMazeCell = cell;
      renderer.setHoveredCell(cell);
    });
    canvas.addEventListener('pointerleave', () => {
      hoveredMazeCell = -1;
      renderer.setHoveredCell(-1);
    });
  }

  bindMazeInteraction(mazeCanvas);
  bindMazeHover(mazeCanvas);
  bindMazeHover(storyMazeCanvas);

  function updateSafeInsets() {
    const stageRect = stageEl.getBoundingClientRect();
    let topPx = 0;
    let bottomPx = 0;
    if (ui.topbar) {
      topPx = Math.max(0, ui.topbar.getBoundingClientRect().bottom - stageRect.top);
    }
    if (currentView === 'story' && ui.storyCard && getComputedStyle(ui.storyCard).display !== 'none') {
      bottomPx = Math.max(0, stageRect.bottom - ui.storyCard.getBoundingClientRect().top);
    } else if (stageRect.width <= 820 || document.body.classList.contains('shorts-mode')) {
      if (ui.upperRow && getComputedStyle(ui.upperRow).display !== 'none') {
        topPx = Math.max(topPx, ui.upperRow.getBoundingClientRect().bottom - stageRect.top);
      }
      if (ui.bottomRow && getComputedStyle(ui.bottomRow).display !== 'none') {
        bottomPx = Math.max(0, stageRect.bottom - ui.bottomRow.getBoundingClientRect().top);
      }
    } else if (ui.dockPanel && getComputedStyle(ui.dockPanel).display !== 'none') {
      bottomPx = Math.max(0, stageRect.bottom - ui.dockPanel.getBoundingClientRect().top);
    }
    renderer.setSafeInsets(topPx + 10, bottomPx + 16);
  }

  // Keep canvas crisp and 3D framing centered in the unobstructed stage gap.
  const resizeObserver = new ResizeObserver(() => {
    renderer.resize();
    updateSafeInsets();
  });
  resizeObserver.observe(stageEl);
  if (ui.topbar) resizeObserver.observe(ui.topbar);
  if (ui.storyCard) resizeObserver.observe(ui.storyCard);
  if (ui.upperRow) resizeObserver.observe(ui.upperRow);
  if (ui.bottomRow) resizeObserver.observe(ui.bottomRow);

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

    let peakCell = -1;
    let peakFl = 0.42;
    let peakHue = 0;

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
        ctx.fillStyle = `rgba(${rgb}, ${Math.min(0.86, fl * 0.85).toFixed(3)})`;
        ctx.fillRect(x + 1, y + 1, cellW - 2, cellH - 2);
        if (fl > 0.28) {
          ctx.strokeStyle = `rgba(${rgb}, ${Math.min(1, fl).toFixed(3)})`;
          ctx.lineWidth = 1.6;
          ctx.strokeRect(x + 1.5, y + 1.5, cellW - 3, cellH - 3);
        }
        if (fl > peakFl) {
          peakFl = fl;
          peakCell = i;
          peakHue = hueId;
        }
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

    // Fast-forwarding SWR replay comet halo tracking the peak firing cell in real time.
    if (peakCell >= 0) {
      const [cx, cy] = centerOf(peakCell);
      let outerRgb = '56,189,248';
      if (peakHue > 3.5) outerRgb = '251,113,133';
      else if (peakHue > 2.5) outerRgb = '251,191,36';
      else if (peakHue > 1.5) outerRgb = '244,114,182';
      else if (peakHue > 0.5) outerRgb = '192,132,252';
      ctx.save();
      ctx.strokeStyle = `rgba(${outerRgb}, ${Math.min(1, peakFl).toFixed(3)})`;
      ctx.lineWidth = Math.max(2.2, w * 0.013);
      ctx.beginPath();
      ctx.arc(cx, cy, cellW * 0.42, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = `rgba(255, 255, 255, ${Math.min(0.95, peakFl * 0.95).toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(cx, cy, Math.max(2.8, cellW * 0.16), 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Hover reticle linking the 2D tile directly to its highlighted 3D cyan + gold neuron pair.
    if (hoveredMazeCell >= 0 && hoveredMazeCell < 64) {
      const hr = Math.floor(hoveredMazeCell / GRID_DIM);
      const hc = hoveredMazeCell % GRID_DIM;
      ctx.save();
      ctx.strokeStyle = '#e0f2fe';
      ctx.lineWidth = 2;
      ctx.strokeRect(hc * cellW + 1.5, hr * cellH + 1.5, cellW - 3, cellH - 3);
      ctx.restore();
    }

    // Cortex-Only Recall overlay: golden lock-in (Consolidated) vs crimson glitch/missed X markers (Corrupted/Partial).
    const modeNow = sim.mode();
    const rLen = sim.recalled_len();
    recallOverlay = rLen > 0 ? Array.from(new Uint8Array(buffer, sim.recalled_ptr(), rLen)) : [];
    const acc = (modeNow === MODE_RECALL && primaryPath.length > 1)
      ? computeRecallAccuracy(primaryPath, recallOverlay)
      : null;

    if (acc && acc.pct >= 85) {
      // Consolidated success: soft golden lock-in fill on every matched tile.
      ctx.save();
      ctx.fillStyle = 'rgba(251, 191, 36, 0.22)';
      for (let i = 0; i < recallOverlay.length; i++) {
        const cell = recallOverlay[i];
        const r = Math.floor(cell / GRID_DIM);
        const c = cell % GRID_DIM;
        ctx.fillRect(c * cellW + 1.5, r * cellH + 1.5, cellW - 3, cellH - 3);
      }
      ctx.restore();
    } else if (acc) {
      // Corrupted / Partial failure: missed path tiles with crimson glitch fill + X markers.
      const frameBucket = Math.floor(performance.now() / 160);
      ctx.save();
      // 3 deterministic flickering crimson false-recall static tiles.
      for (let k = 0; k < 3; k++) {
        const gc = (primaryPath[0] * 13 + frameBucket * 17 + k * 23) & 63;
        const gr = Math.floor(gc / GRID_DIM);
        const gx = gc % GRID_DIM;
        ctx.fillStyle = 'rgba(251, 113, 133, 0.19)';
        ctx.fillRect(gx * cellW + 1.5, gr * cellH + 1.5, cellW - 3, cellH - 3);
        ctx.strokeStyle = 'rgba(251, 113, 133, 0.55)';
        ctx.lineWidth = 1.2;
        ctx.strokeRect(gx * cellW + 2, gr * cellH + 2, cellW - 4, cellH - 4);
      }
      // Missed original path tiles marked with crimson tint + X.
      ctx.lineCap = 'round';
      for (let i = 0; i < primaryPath.length; i++) {
        if (i < recallOverlay.length && recallOverlay[i] === primaryPath[i]) continue;
        const cell = primaryPath[i];
        const r = Math.floor(cell / GRID_DIM);
        const c = cell % GRID_DIM;
        ctx.fillStyle = 'rgba(251, 113, 133, 0.22)';
        ctx.fillRect(c * cellW + 1.5, r * cellH + 1.5, cellW - 3, cellH - 3);
        const [mx, my] = centerOf(cell);
        const arm = cellW * 0.20;
        ctx.strokeStyle = 'rgba(251, 113, 133, 0.90)';
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.moveTo(mx - arm, my - arm);
        ctx.lineTo(mx + arm, my + arm);
        ctx.moveTo(mx + arm, my - arm);
        ctx.lineTo(mx - arm, my + arm);
        ctx.stroke();
      }
      // Broken dashed crimson fragment branching off the stalled node.
      const stallCell = recallOverlay.length > 0 ? recallOverlay[recallOverlay.length - 1] : primaryPath[0];
      const [sx, sy] = centerOf(stallCell);
      const strayCell = (stallCell + 9 + (frameBucket & 3)) & 63;
      const [tx, ty] = centerOf(strayCell);
      ctx.strokeStyle = 'rgba(251, 113, 133, 0.85)';
      ctx.lineWidth = Math.max(1.8, w * 0.011);
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(tx, ty);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = '#fb7185';
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(sx, sy, cellW * 0.34, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    if (recallOverlay.length > 0) {
      const isOk = !acc || acc.pct >= 85;
      ctx.save();
      if (acc && isOk) {
        ctx.shadowColor = 'rgba(251, 191, 36, 0.55)';
        ctx.shadowBlur = 8;
      }
      ctx.strokeStyle = isOk ? '#fbbf24' : '#fb7185';
      ctx.lineWidth = Math.max(2.4, w * 0.013);
      ctx.setLineDash([Math.max(4, w * 0.026), Math.max(3, w * 0.018)]);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      if (recallOverlay.length >= 2) {
        ctx.beginPath();
        for (let i = 0; i < recallOverlay.length; i++) {
          const [px, py] = centerOf(recallOverlay[i]);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      for (let i = 0; i < recallOverlay.length; i++) {
        const [px, py] = centerOf(recallOverlay[i]);
        ctx.fillStyle = isOk ? '#fbbf24' : '#fb7185';
        ctx.beginPath();
        ctx.arc(px, py, Math.max(2.6, w * 0.015), 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.shadowBlur = 0;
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
        recallAccuracy: computeRecallAccuracy(primaryPath, recalled),
        primaryPath: [...primaryPath],
        floatFbo: renderer.activeFloatFbo,
        domainMix: renderer.domainMix,
        fps: smoothedFps,
      };
    },
    advanceMs: (ms) => sim.advance_ms(ms),
    setView: (v) => setView(v),
    goToBeat: (idx) => goToBeat(idx),
    setDomain: (isMl, instant = false) => renderer.setDomain(isMl, instant),
    setHoveredCell: (c) => {
      hoveredMazeCell = (Number.isInteger(c) && c >= 0 && c < 64) ? c : -1;
      renderer.setHoveredCell(hoveredMazeCell);
    },
    getHoveredCell: () => hoveredMazeCell,
    getNeuronScreenBounds: () => {
      const vp = renderer.lastViewProj;
      const nCount = sim.neuron_count();
      const nv = new Float32Array(wasmMemory.buffer, sim.neuron_instance_ptr(), nCount * 8);
      const rect = renderer.canvas.getBoundingClientRect();
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (let i = 0; i < nCount; i++) {
        const x = nv[i * 8], y = nv[i * 8 + 1], z = nv[i * 8 + 2];
        const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12];
        const cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13];
        const cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15] || 1;
        const sx = rect.left + ((cx / cw) * 0.5 + 0.5) * rect.width;
        const sy = rect.top + (0.5 - (cy / cw) * 0.5) * rect.height;
        if (sx < minX) minX = sx;
        if (sx > maxX) maxX = sx;
        if (sy < minY) minY = sy;
        if (sy > maxY) maxY = sy;
      }
      return {
        minX, maxX, minY, maxY,
        safeTop: renderer.safeTopPx,
        safeBottom: renderer.safeBottomPx,
      };
    },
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

    const fwdTotal = Math.round(t[5]);
    const revTotal = Math.round(t[6]);
    const prunedTotal = Math.round(t[7]);
    const expLen = primaryPath.length || CLEAN_DEMO_PATH.length;
    const isMl = domain === 'ml';
    const fastLbl = isMl ? 'Replay Buffer' : 'Fast Core';
    const slowLbl = isMl ? 'Base Model' : 'Slow Shell';
    const noiseLbl = isMl ? 'Clutter' : 'Noise';

    ui.storyStats.classList.toggle('is-key', storyBeat === 0);
    if (storyBeat === 0) {
      // Compact 1-line color key for cold readers before introducing percentages.
      ui.storyStLbl.textContent = 'Blue';
      ui.storyStVal.textContent = isMl ? 'Buffer' : 'Fast Core';
      ui.storyStVal.className = 'story-stat-v color-cyan';
      ui.storyLtLbl.textContent = 'Violet';
      ui.storyLtVal.textContent = 'Transfer';
      ui.storyLtVal.className = 'story-stat-v color-violet';
      ui.storyNoiseLbl.textContent = 'Gold';
      ui.storyNoiseVal.textContent = isMl ? 'Model' : 'Slow Shell';
      ui.storyNoiseVal.className = 'story-stat-v color-gold';
    } else if (storyBeat === 2) {
      ui.storyStLbl.textContent = slowLbl;
      ui.storyStVal.textContent = `${ltPct}%`;
      ui.storyStVal.className = 'story-stat-v num color-gold';
      ui.storyLtLbl.textContent = 'Replay Bursts';
      ui.storyLtVal.textContent = `${fwdTotal + revTotal}`;
      ui.storyLtVal.className = 'story-stat-v num color-violet';
      ui.storyNoiseLbl.textContent = fastLbl;
      ui.storyNoiseVal.textContent = `${stPct}%`;
      ui.storyNoiseVal.className = 'story-stat-v num color-cyan';
    } else if (storyBeat === 3) {
      ui.storyStLbl.textContent = noiseLbl;
      ui.storyStVal.textContent = `${noisePct}%`;
      ui.storyStVal.className = 'story-stat-v num color-crimson';
      ui.storyLtLbl.textContent = isMl ? 'Dropped Links' : 'Noise Dropped';
      ui.storyLtVal.textContent = `${prunedTotal}`;
      ui.storyLtVal.className = 'story-stat-v num color-violet';
      ui.storyNoiseLbl.textContent = slowLbl;
      ui.storyNoiseVal.textContent = `${ltPct}%`;
      ui.storyNoiseVal.className = 'story-stat-v num color-gold';
    } else if (storyBeat === 4) {
      const rSeqNow = recalledCount > 0 ? Array.from(new Uint8Array(buffer, sim.recalled_ptr(), recalledCount)) : [];
      const b4Acc = computeRecallAccuracy(primaryPath.length > 0 ? primaryPath : CLEAN_DEMO_PATH, rSeqNow);
      ui.storyStLbl.textContent = isMl ? 'Eval Acc' : 'Recall Acc';
      ui.storyStVal.textContent = `${b4Acc.pct}%`;
      ui.storyStVal.className = b4Acc.pct >= 85 ? 'story-stat-v num color-gold' : 'story-stat-v num color-crimson';
      ui.storyLtLbl.textContent = slowLbl;
      ui.storyLtVal.textContent = `${ltPct}%`;
      ui.storyLtVal.className = 'story-stat-v num color-gold';
      ui.storyNoiseLbl.textContent = noiseLbl;
      ui.storyNoiseVal.textContent = `${noisePct}%`;
      ui.storyNoiseVal.className = 'story-stat-v num color-crimson';
    } else {
      ui.storyStLbl.textContent = fastLbl;
      ui.storyStVal.textContent = `${stPct}%`;
      ui.storyStVal.className = 'story-stat-v num color-cyan';
      ui.storyLtLbl.textContent = slowLbl;
      ui.storyLtVal.textContent = `${ltPct}%`;
      ui.storyLtVal.className = 'story-stat-v num color-gold';
      ui.storyNoiseLbl.textContent = noiseLbl;
      ui.storyNoiseVal.textContent = `${noisePct}%`;
      ui.storyNoiseVal.className = 'story-stat-v num color-crimson';
    }

    ui.valFwdCount.textContent = String(fwdTotal);
    ui.valRevCount.textContent = String(revTotal);
    ui.valPrunedCount.textContent = String(prunedTotal);

    if (mode === MODE_RECALL) {
      const expectedLen = primaryPath.length || 0;
      if (expectedLen > 0) {
        const rSeqNow = recalledCount > 0 ? Array.from(new Uint8Array(buffer, sim.recalled_ptr(), recalledCount)) : [];
        const acc = computeRecallAccuracy(primaryPath, rSeqNow);
        const ok = acc.pct >= 85;
        const cls = ok ? 'status-tag status-gold' : 'status-tag status-crimson';
        ui.mazeRecallStatus.textContent = `${acc.pct}% · ${acc.status}`;
        ui.mazeRecallStatus.className = cls;
        ui.mazeHint.textContent = ok
          ? `Recall Accuracy: ${acc.pct}% (${acc.matched}/${acc.total} Consolidated)`
          : `Recall Accuracy: ${acc.pct}% (${acc.matched}/${acc.total} ${acc.status} — needs sleep)`;
        ui.storyMazeBadge.textContent = ok ? `${acc.pct}% Lock` : `${acc.pct}% Crash`;
        ui.storyMazeBadge.className = cls;
        if (storyBeat === 1 && currentView === 'story') {
          ui.storyMazeCaption.textContent = `Recall: ${acc.pct}% (${acc.status})`;
        } else if (storyBeat === 4 && currentView === 'story') {
          ui.storyMazeCaption.textContent = `Recall: ${acc.pct}% (${acc.matched}/${acc.total} ${acc.status})`;
        }
      } else {
        ui.mazeRecallStatus.textContent = `${recalledCount} recalled`;
        ui.mazeRecallStatus.className = 'status-tag status-gold';
        ui.storyMazeBadge.textContent = `${recalledCount} recalled`;
        ui.storyMazeBadge.className = 'status-tag status-gold';
      }
    } else if (extraPaths.length > 0) {
      ui.mazeHint.textContent = DOMAIN_LABELS[domain].mazeHint;
      ui.mazeRecallStatus.textContent = 'Overloaded';
      ui.mazeRecallStatus.className = 'status-tag status-crimson';
      ui.storyMazeBadge.textContent = 'Overloaded';
      ui.storyMazeBadge.className = 'status-tag status-crimson';
    } else if (mode === MODE_DEEP_SLEEP) {
      ui.mazeHint.textContent = DOMAIN_LABELS[domain].mazeHint;
      if (t[11] > 0.5) {
        ui.storyMazeBadge.textContent = 'Static!';
        ui.storyMazeBadge.className = 'status-tag status-crimson';
      } else {
        ui.storyMazeBadge.textContent = '10x Replay';
        ui.storyMazeBadge.className = 'status-tag status-violet';
      }
    } else if (primaryPath.length > 0) {
      ui.mazeHint.textContent = DOMAIN_LABELS[domain].mazeHint;
      ui.mazeRecallStatus.textContent = `${primaryPath.length} cells`;
      ui.mazeRecallStatus.className = 'status-tag status-cyan';
      if (storyBeat === 0 && currentView === 'story') {
        ui.storyMazeBadge.textContent = activeWalkCell >= 0
          ? `Step ${primaryPath.length}/${WARMUP_PATH.length}`
          : 'Clean Map';
      } else {
        ui.storyMazeBadge.textContent = activeWalkCell >= 0
          ? `Step ${primaryPath.length}/${CLEAN_DEMO_PATH.length}`
          : `${primaryPath.length} tiles`;
      }
      ui.storyMazeBadge.className = 'status-tag status-cyan';
    } else {
      ui.mazeHint.textContent = DOMAIN_LABELS[domain].mazeHint;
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
  updateSafeInsets();
  requestAnimationFrame(frame);
}

boot();
