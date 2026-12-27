//! Zero-copy Struct-of-Arrays (SoA) spiking neural network (SNN) engine.
//!
//! Models a concentric double-shell Fibonacci sphere:
//! - Inner shell (indices 0..64): Hippocampus / place cells mapped 1:1 to an 8x8 maze.
//! - Outer shell (indices 64..128): Neocortex slow-weight backbone.
//!
//! Exposes raw `*const f32` / `*const u8` pointers directly into WASM linear memory
//! so WebGL2 and HUD sparklines read typed-array views with zero per-frame serialization.

use std::f32::consts::PI;
use wasm_bindgen::prelude::*;

pub const GRID_DIM: usize = 8;
pub const N_HIPP: usize = 64;
pub const N_CTX: usize = 64;
pub const N_TOTAL: usize = N_HIPP + N_CTX;

pub const R_INNER: f32 = 1.15;
pub const R_OUTER: f32 = 2.35;

pub const MAX_SYNAPSES: usize = 2048;
pub const MAX_PULSES: usize = 512;
pub const MAX_EVENTS: usize = 1024;
pub const LFP_LEN: usize = 256;
pub const TELEMETRY_LEN: usize = 16;

// Strides for packed zero-copy GPU instance / line buffers.
pub const NEURON_STRIDE: usize = 8; // [x, y, z, v_norm, flash, layer, hue_id, scale]
pub const SYNAPSE_VERTEX_STRIDE: usize = 7; // [x, y, z, r, g, b, alpha]
pub const SYNAPSE_STRIDE: usize = SYNAPSE_VERTEX_STRIDE * 2;
pub const PULSE_STRIDE: usize = 8; // [x, y, z, r, g, b, size, alpha]

// Simulation modes.
pub const MODE_WAKE: u8 = 0;
pub const MODE_DEEP_SLEEP: u8 = 1;
pub const MODE_RECALL: u8 = 2;

// Synapse classes.
pub const SYN_HIPP_INTRA: u8 = 0;
pub const SYN_CROSS_LAYER: u8 = 1;
pub const SYN_CTX_INTRA: u8 = 2;
pub const SYN_DAYTIME_NOISE: u8 = 3;

// Palette hue IDs (matching WebGL2 shader / HUD constants).
pub const HUE_HIPP_CYAN: u8 = 0; // #38bdf8
pub const HUE_CROSS_VIOLET: u8 = 1; // #c084fc
pub const HUE_REV_MAGENTA: u8 = 2; // #f472b6
pub const HUE_CTX_GOLD: u8 = 3; // #fbbf24
pub const HUE_NOISE_CRIMSON: u8 = 4; // #fb7185

// Palette RGB triplets (normalized sRGB).
const COLOR_CYAN: [f32; 3] = [0.220, 0.741, 0.973];
const COLOR_VIOLET: [f32; 3] = [0.753, 0.518, 0.988];
const COLOR_MAGENTA: [f32; 3] = [0.957, 0.447, 0.714];
const COLOR_GOLD: [f32; 3] = [0.984, 0.749, 0.141];
const COLOR_CRIMSON: [f32; 3] = [0.984, 0.443, 0.522];

// LIF & STDP parameters.
const V_THRESH_WAKE: f32 = 1.00;
const V_THRESH_HIPP_SLEEP: f32 = 0.44;
const V_THRESH_CTX_SLEEP: f32 = 0.62;
const V_THRESH_CTX_RECALL: f32 = 0.48;

const DECAY_HIPP_WAKE: f32 = 0.90;
const DECAY_HIPP_SLEEP: f32 = 0.931; // tau ~ 14 ms
const DECAY_CTX: f32 = 0.946; // tau ~ 18 ms

const REFRACTORY_HIPP_MS: f32 = 22.0;
const REFRACTORY_CTX_MS: f32 = 24.0;
const AXON_DELAY_MS: f32 = 4.0;

const STDP_TAU_HIPP_MS: f32 = 22.0;
const STDP_TAU_CTX_MS: f32 = 26.0;
const STDP_WINDOW_HIPP_MS: f32 = 40.0;
const STDP_WINDOW_CTX_MS: f32 = 36.0;
const STDP_A_PLUS_HIPP: f32 = 1.18;
const STDP_REV_FACTOR: f32 = 0.76;
const STDP_REV_CAP: f32 = 0.54;
const STDP_ETA_CTX: f32 = 0.095;

const CROSS_LAYER_INIT_W: f32 = 0.36;
const CROSS_LAYER_MAX_W: f32 = 0.52;
const CROSS_LAYER_GAIN_WAKE: f32 = 0.45;
const CROSS_LAYER_GAIN_SLEEP_FWD: f32 = 2.00;
const CROSS_LAYER_GAIN_SLEEP_REV: f32 = 0.50;

const SHY_DECAY_HIPP: f32 = 0.9987;
const SHY_TAG_STABILIZE: f32 = 0.14;
const PRUNE_THRESHOLD: f32 = 0.12;

const GOLDEN_ANGLE: f32 = PI * (3.0 - 2.236_068); // pi * (3 - sqrt(5))

#[inline]
fn hue_rgb(hue: u8) -> [f32; 3] {
    match hue {
        HUE_HIPP_CYAN => COLOR_CYAN,
        HUE_CROSS_VIOLET => COLOR_VIOLET,
        HUE_REV_MAGENTA => COLOR_MAGENTA,
        HUE_CTX_GOLD => COLOR_GOLD,
        HUE_NOISE_CRIMSON => COLOR_CRIMSON,
        _ => COLOR_CYAN,
    }
}

/// Pure-Rust deterministic XorShift64* PRNG (avoids `rand`/`getrandom` WASM bloat).
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    fn range_usize(&mut self, max: usize) -> usize {
        if max == 0 {
            0
        } else {
            (self.next_u64() as usize) % max
        }
    }
}

/// Builds 64 exact Fibonacci sphere coordinates mapped coherently to an 8x8 grid
/// by sorting into 8 latitude bands (rows) and azimuth order within each band (cols).
fn build_fibonacci_shell(radius: f32, phase_offset: f32) -> [[f32; 3]; N_HIPP] {
    let mut pts = [[0.0f32; 3]; N_HIPP];
    for (k, pt) in pts.iter_mut().enumerate() {
        let y = 1.0 - 2.0 * (k as f32 + 0.5) / (N_HIPP as f32);
        let r = (1.0 - y * y).max(0.0).sqrt();
        let theta = GOLDEN_ANGLE * (k as f32) + phase_offset;
        pt[0] = r * theta.cos() * radius;
        pt[1] = y * radius;
        pt[2] = r * theta.sin() * radius;
    }

    // Insertion sort descending by latitude y so contiguous chunks of 8 form rings from top to bottom.
    for i in 1..N_HIPP {
        let mut j = i;
        while j > 0 && pts[j - 1][1] < pts[j][1] {
            pts.swap(j - 1, j);
            j -= 1;
        }
    }

    // Within each latitude ring of 8 points, insertion sort ascending by azimuth angle atan2(z, x).
    for row in 0..GRID_DIM {
        let start = row * GRID_DIM;
        let end = start + GRID_DIM;
        for i in (start + 1)..end {
            let mut j = i;
            while j > start && pts[j - 1][2].atan2(pts[j - 1][0]) > pts[j][2].atan2(pts[j][0]) {
                pts.swap(j - 1, j);
                j -= 1;
            }
        }
    }

    pts
}

#[wasm_bindgen]
pub struct SleepSnn {
    // --- Neuron SoA columns (length = N_TOTAL = 128) ---
    pos_x: Vec<f32>,
    pos_y: Vec<f32>,
    pos_z: Vec<f32>,
    v: Vec<f32>,
    refractory: Vec<f32>,
    last_spike: Vec<f32>,
    adapt: Vec<f32>,
    flash: Vec<f32>,
    flash_hue: Vec<f32>,
    layer: Vec<f32>,
    spike_dir: Vec<u8>, // 0 = idle/wake, 1 = forward SWR, 2 = reverse SWR

    // --- Synapse SoA columns (dynamic len <= MAX_SYNAPSES) ---
    syn_pre: Vec<u16>,
    syn_post: Vec<u16>,
    syn_weight: Vec<f32>,
    syn_kind: Vec<u8>,
    syn_flash: Vec<f32>,
    syn_hue: Vec<u8>,

    // --- Axonal spike event queue SoA (swap_remove on delivery/truncation) ---
    evt_pre: Vec<u16>,
    evt_post: Vec<u16>,
    evt_syn_kind: Vec<u8>,
    evt_current: Vec<f32>,
    evt_delay: Vec<f32>,
    evt_hue: Vec<u8>,
    evt_dir: Vec<u8>,

    // --- Visual traveling action-potential pulses SoA ---
    pulse_pre: Vec<u16>,
    pulse_post: Vec<u16>,
    pulse_t: Vec<f32>,
    pulse_speed: Vec<f32>,
    pulse_hue: Vec<u8>,

    // --- Packed zero-copy GPU & HUD readout buffers ---
    neuron_render_buf: Vec<f32>,
    syn_render_buf: Vec<f32>,
    pulse_render_buf: Vec<f32>,
    lfp_buf: Vec<f32>,
    telemetry_buf: [f32; TELEMETRY_LEN],
    hipp_cell_flash: [f32; N_HIPP],
    hipp_cell_hue: [f32; N_HIPP],
    recalled_seq: Vec<u8>,

    // --- Observation-only telemetry tracker (never drives spiking!) ---
    observed_edges: Vec<(u16, u16)>,
    // Track how many cells have been explored via daytime sensory drive.
    last_explored_cell: Option<usize>,

    // --- Simulation runtime state ---
    mode: u8,
    noise_disruption: bool,
    sim_time_ms: f32,
    substep_acc: f32,
    swr_inhib: f32,
    quiet_ms: f32,
    swr_active_ms: f32,
    swr_fwd_hops: u32,
    swr_rev_hops: u32,
    swr_fwd_counted: bool,
    swr_rev_counted: bool,
    swr_power: f32,
    recent_spikes: f32,
    theta_phase: f32,
    ripple_phase: f32,

    // Cumulative counters.
    forward_replay_count: u32,
    reverse_replay_count: u32,
    pruned_synapse_count: u32,

    // Visual topology morph: 0.0 = concentric brain spheres, 1.0 = stacked 8x8 AI tensor planes.
    layout_mix: f32,

    rng: XorShift64,
}

impl Default for SleepSnn {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl SleepSnn {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        let mut sim = Self {
            pos_x: vec![0.0; N_TOTAL],
            pos_y: vec![0.0; N_TOTAL],
            pos_z: vec![0.0; N_TOTAL],
            v: vec![0.0; N_TOTAL],
            refractory: vec![0.0; N_TOTAL],
            last_spike: vec![-1000.0; N_TOTAL],
            adapt: vec![0.0; N_TOTAL],
            flash: vec![0.0; N_TOTAL],
            flash_hue: vec![0.0; N_TOTAL],
            layer: vec![0.0; N_TOTAL],
            spike_dir: vec![0; N_TOTAL],

            syn_pre: Vec::with_capacity(MAX_SYNAPSES),
            syn_post: Vec::with_capacity(MAX_SYNAPSES),
            syn_weight: Vec::with_capacity(MAX_SYNAPSES),
            syn_kind: Vec::with_capacity(MAX_SYNAPSES),
            syn_flash: Vec::with_capacity(MAX_SYNAPSES),
            syn_hue: Vec::with_capacity(MAX_SYNAPSES),

            evt_pre: Vec::with_capacity(MAX_EVENTS),
            evt_post: Vec::with_capacity(MAX_EVENTS),
            evt_syn_kind: Vec::with_capacity(MAX_EVENTS),
            evt_current: Vec::with_capacity(MAX_EVENTS),
            evt_delay: Vec::with_capacity(MAX_EVENTS),
            evt_hue: Vec::with_capacity(MAX_EVENTS),
            evt_dir: Vec::with_capacity(MAX_EVENTS),

            pulse_pre: Vec::with_capacity(MAX_PULSES),
            pulse_post: Vec::with_capacity(MAX_PULSES),
            pulse_t: Vec::with_capacity(MAX_PULSES),
            pulse_speed: Vec::with_capacity(MAX_PULSES),
            pulse_hue: Vec::with_capacity(MAX_PULSES),

            neuron_render_buf: vec![0.0; N_TOTAL * NEURON_STRIDE],
            syn_render_buf: vec![0.0; MAX_SYNAPSES * SYNAPSE_STRIDE],
            pulse_render_buf: vec![0.0; MAX_PULSES * PULSE_STRIDE],
            lfp_buf: vec![0.0; LFP_LEN],
            telemetry_buf: [0.0; TELEMETRY_LEN],
            hipp_cell_flash: [0.0; N_HIPP],
            hipp_cell_hue: [0.0; N_HIPP],
            recalled_seq: Vec::with_capacity(N_HIPP),

            observed_edges: Vec::with_capacity(128),
            last_explored_cell: None,

            mode: MODE_WAKE,
            noise_disruption: false,
            sim_time_ms: 0.0,
            substep_acc: 0.0,
            swr_inhib: 0.0,
            quiet_ms: 0.0,
            swr_active_ms: 0.0,
            swr_fwd_hops: 0,
            swr_rev_hops: 0,
            swr_fwd_counted: false,
            swr_rev_counted: false,
            swr_power: 0.0,
            recent_spikes: 0.0,
            theta_phase: 0.0,
            ripple_phase: 0.0,

            forward_replay_count: 0,
            reverse_replay_count: 0,
            pruned_synapse_count: 0,

            layout_mix: 0.0,
            rng: XorShift64::new(0x51EE_95AA_CAFE_BABE),
        };
        sim.init_topology_and_cross_projections();
        sim.refresh_render_buffers();
        sim.refresh_telemetry();
        sim
    }

    pub fn reset(&mut self) {
        self.v.fill(0.0);
        self.refractory.fill(0.0);
        self.last_spike.fill(-1000.0);
        self.adapt.fill(0.0);
        self.flash.fill(0.0);
        self.flash_hue.fill(0.0);
        self.spike_dir.fill(0);

        self.syn_pre.clear();
        self.syn_post.clear();
        self.syn_weight.clear();
        self.syn_kind.clear();
        self.syn_flash.clear();
        self.syn_hue.clear();

        self.evt_pre.clear();
        self.evt_post.clear();
        self.evt_syn_kind.clear();
        self.evt_current.clear();
        self.evt_delay.clear();
        self.evt_hue.clear();
        self.evt_dir.clear();

        self.pulse_pre.clear();
        self.pulse_post.clear();
        self.pulse_t.clear();
        self.pulse_speed.clear();
        self.pulse_hue.clear();

        self.lfp_buf.fill(0.0);
        self.hipp_cell_flash.fill(0.0);
        self.hipp_cell_hue.fill(0.0);
        self.recalled_seq.clear();
        self.observed_edges.clear();
        self.last_explored_cell = None;

        self.mode = MODE_WAKE;
        self.noise_disruption = false;
        self.sim_time_ms = 0.0;
        self.substep_acc = 0.0;
        self.swr_inhib = 0.0;
        self.quiet_ms = 0.0;
        self.swr_active_ms = 0.0;
        self.swr_fwd_hops = 0;
        self.swr_rev_hops = 0;
        self.swr_fwd_counted = false;
        self.swr_rev_counted = false;
        self.swr_power = 0.0;
        self.recent_spikes = 0.0;
        self.theta_phase = 0.0;
        self.ripple_phase = 0.0;
        self.forward_replay_count = 0;
        self.reverse_replay_count = 0;
        self.pruned_synapse_count = 0;
        self.rng = XorShift64::new(0x51EE_95AA_CAFE_BABE);

        self.init_cross_projections();
        self.refresh_render_buffers();
        self.refresh_telemetry();
    }

    pub fn set_mode(&mut self, mode: u8) {
        let clamped = if mode <= MODE_RECALL { mode } else { MODE_WAKE };
        if clamped == self.mode {
            return;
        }
        self.mode = clamped;
        self.substep_acc = 0.0;
        if clamped == MODE_DEEP_SLEEP {
            // Reset hippocampal transient state cleanly to invite crisp spontaneous SWRs.
            for i in 0..N_TOTAL {
                self.v[i] *= 0.25;
                self.refractory[i] = 0.0;
                self.adapt[i] = 0.0;
                self.spike_dir[i] = 0;
            }
            self.clear_inflight();
            self.swr_inhib = 0.0;
            self.quiet_ms = 26.0;
            self.swr_active_ms = 0.0;
            self.swr_fwd_hops = 0;
            self.swr_rev_hops = 0;
            self.swr_fwd_counted = false;
            self.swr_rev_counted = false;
        } else if clamped == MODE_WAKE {
            self.clear_inflight();
            self.swr_inhib = 0.0;
            self.swr_power = 0.0;
        }
        self.refresh_telemetry();
    }

    pub fn mode(&self) -> u8 {
        self.mode
    }

    pub fn set_noise_disruption(&mut self, enabled: bool) {
        self.noise_disruption = enabled;
        self.refresh_telemetry();
    }

    pub fn noise_disruption(&self) -> bool {
        self.noise_disruption
    }

    /// Daytime place-cell exploration: injects sensory current into `cell_idx` (0..64),
    /// runs 6 ms of Wake dynamics so sequential drags fall cleanly within the STDP window,
    /// and injects `noise_burst` weak random daytime noise synapses.
    pub fn explore_cell(&mut self, cell_idx: usize, noise_burst: usize) {
        if cell_idx >= N_HIPP {
            return;
        }
        if self.mode != MODE_WAKE {
            self.mode = MODE_WAKE;
            self.clear_inflight();
        }
        self.recalled_seq.clear();

        // Allow rapid re-dragging of a place cell without waiting on sleep refractory.
        self.refractory[cell_idx] = 0.0;
        self.v[cell_idx] += 1.35;

        // Advance Wake substeps so causal STDP fires immediately and tracks sequence timing.
        for _ in 0..6 {
            self.step_ms();
        }

        // Inject weak random daytime noise synapses simulating incidental sensory clutter.
        for _ in 0..noise_burst {
            self.inject_random_noise_synapse();
        }

        self.last_explored_cell = Some(cell_idx);
        self.refresh_render_buffers();
        self.refresh_telemetry();
    }

    /// Enters Cortex-Only Recall mode: silences hippocampal internal & cross-layer conduction
    /// and stimulates only neocortical node `64 + start_cell`.
    pub fn start_cortex_recall(&mut self, start_cell: usize) {
        if start_cell >= N_HIPP {
            return;
        }
        self.mode = MODE_RECALL;
        self.recalled_seq.clear();
        self.clear_inflight();
        self.v.fill(0.0);
        self.refractory.fill(0.0);
        self.flash.fill(0.0);
        self.spike_dir.fill(0);
        self.hipp_cell_flash.fill(0.0);
        self.swr_inhib = 0.0;
        self.swr_power = 0.0;

        let ctx_start = N_HIPP + start_cell;
        self.v[ctx_start] = 1.15;
        self.step_ms(); // Ignite start node right away so UI sees immediate golden pulse.
        self.refresh_render_buffers();
        self.refresh_telemetry();
    }

    /// Advances the simulation according to wall-clock `frame_dt_sec` and user `speed_mult`.
    /// Deep Sleep runs 10x faster than Wake to mimic compressed Sharp-Wave Replay.
    pub fn step(&mut self, frame_dt_sec: f32, speed_mult: f32) {
        let dt = frame_dt_sec.clamp(0.001, 0.05);
        let speed = speed_mult.clamp(0.1, 3.0);

        // Scale to 1 ms simulation substeps (relative to ~60 Hz baseline frame = 16.67 ms).
        // Deep Sleep runs exactly 10x faster than Wake (~300 ms/s vs ~30 ms/s) while
        // visual pulses travel in wall-clock time so every wave stays crystal-clear.
        let frame_scale = dt * 60.0;
        let substeps_per_frame = match self.mode {
            MODE_DEEP_SLEEP => 5.0 * speed * frame_scale, // 10x accelerated SWR replay
            MODE_RECALL => 0.85 * speed * frame_scale, // crisp visible outer-shell wave
            _ => 0.5 * speed * frame_scale, // calm daytime theta cadence
        };

        self.substep_acc = (self.substep_acc + substeps_per_frame).min(32.0);
        let steps = self.substep_acc.floor() as usize;
        self.substep_acc -= steps as f32;

        for _ in 0..steps {
            self.step_ms();
        }

        // Advance visual orbs and flash decays in smooth wall-clock time across frames.
        self.advance_visuals(dt, speed);

        self.refresh_render_buffers();
        self.refresh_telemetry();
    }

    /// Synchronous helper for deterministic tests and headless batch advancing.
    pub fn advance_ms(&mut self, ms: usize) {
        for _ in 0..ms {
            self.step_ms();
        }
        self.refresh_render_buffers();
        self.refresh_telemetry();
    }

    /// Sets the visual geometry blend: 0.0 = concentric brain spheres, 1.0 = stacked 8x8 AI tensor planes.
    /// Does not alter spiking physics, synapses, or memory state.
    pub fn set_layout_mix(&mut self, mix: f32) {
        self.layout_mix = mix.clamp(0.0, 1.0);
        self.refresh_render_buffers();
    }

    // --- Counts & Lengths ---
    pub fn neuron_count(&self) -> usize {
        N_TOTAL
    }

    pub fn synapse_count(&self) -> usize {
        self.syn_pre.len()
    }

    pub fn synapse_vertex_count(&self) -> usize {
        self.syn_pre.len() * 2
    }

    pub fn pulse_count(&self) -> usize {
        self.pulse_pre.len()
    }

    pub fn lfp_len(&self) -> usize {
        LFP_LEN
    }

    pub fn telemetry_len(&self) -> usize {
        TELEMETRY_LEN
    }

    pub fn recalled_len(&self) -> usize {
        self.recalled_seq.len()
    }

    // --- Zero-Copy Raw Pointer Exports (packed GPU & HUD buffers) ---
    pub fn neuron_instance_ptr(&self) -> *const f32 {
        self.neuron_render_buf.as_ptr()
    }

    pub fn synapse_line_ptr(&self) -> *const f32 {
        self.syn_render_buf.as_ptr()
    }

    pub fn pulse_instance_ptr(&self) -> *const f32 {
        self.pulse_render_buf.as_ptr()
    }

    pub fn lfp_ptr(&self) -> *const f32 {
        self.lfp_buf.as_ptr()
    }

    pub fn telemetry_ptr(&self) -> *const f32 {
        self.telemetry_buf.as_ptr()
    }

    pub fn hipp_cell_flash_ptr(&self) -> *const f32 {
        self.hipp_cell_flash.as_ptr()
    }

    pub fn hipp_cell_hue_ptr(&self) -> *const f32 {
        self.hipp_cell_hue.as_ptr()
    }

    pub fn recalled_ptr(&self) -> *const u8 {
        self.recalled_seq.as_ptr()
    }

    // --- Raw SoA Column Pointers ---
    pub fn neuron_pos_x_ptr(&self) -> *const f32 {
        self.pos_x.as_ptr()
    }

    pub fn neuron_pos_y_ptr(&self) -> *const f32 {
        self.pos_y.as_ptr()
    }

    pub fn neuron_pos_z_ptr(&self) -> *const f32 {
        self.pos_z.as_ptr()
    }

    pub fn neuron_v_ptr(&self) -> *const f32 {
        self.v.as_ptr()
    }

    pub fn synapse_weight_ptr(&self) -> *const f32 {
        self.syn_weight.as_ptr()
    }
}

impl SleepSnn {
    fn init_topology_and_cross_projections(&mut self) {
        let inner = build_fibonacci_shell(R_INNER, 0.0);
        let outer = build_fibonacci_shell(R_OUTER, 0.16);

        for i in 0..N_HIPP {
            self.pos_x[i] = inner[i][0];
            self.pos_y[i] = inner[i][1];
            self.pos_z[i] = inner[i][2];
            self.layer[i] = 0.0;

            let c = N_HIPP + i;
            self.pos_x[c] = outer[i][0];
            self.pos_y[c] = outer[i][1];
            self.pos_z[c] = outer[i][2];
            self.layer[c] = 1.0;
        }
        self.init_cross_projections();
    }

    fn init_cross_projections(&mut self) {
        for i in 0..N_HIPP {
            self.push_synapse(
                i as u16,
                (N_HIPP + i) as u16,
                CROSS_LAYER_INIT_W,
                SYN_CROSS_LAYER,
                HUE_CROSS_VIOLET,
            );
        }
    }

    fn clear_inflight(&mut self) {
        self.evt_pre.clear();
        self.evt_post.clear();
        self.evt_syn_kind.clear();
        self.evt_current.clear();
        self.evt_delay.clear();
        self.evt_hue.clear();
        self.evt_dir.clear();

        self.pulse_pre.clear();
        self.pulse_post.clear();
        self.pulse_t.clear();
        self.pulse_speed.clear();
        self.pulse_hue.clear();
    }

    fn find_synapse(&self, pre: u16, post: u16) -> Option<usize> {
        for k in 0..self.syn_pre.len() {
            if self.syn_pre[k] == pre && self.syn_post[k] == post {
                return Some(k);
            }
        }
        None
    }

    fn push_synapse(&mut self, pre: u16, post: u16, weight: f32, kind: u8, hue: u8) -> Option<usize> {
        if self.syn_pre.len() >= MAX_SYNAPSES {
            return None;
        }
        let idx = self.syn_pre.len();
        self.syn_pre.push(pre);
        self.syn_post.push(post);
        self.syn_weight.push(weight);
        self.syn_kind.push(kind);
        self.syn_flash.push(0.0);
        self.syn_hue.push(hue);
        Some(idx)
    }

    /// O(1) swap-remove across all parallel synapse SoA columns.
    #[inline]
    fn remove_synapse_swap(&mut self, idx: usize) {
        self.syn_pre.swap_remove(idx);
        self.syn_post.swap_remove(idx);
        self.syn_weight.swap_remove(idx);
        self.syn_kind.swap_remove(idx);
        self.syn_flash.swap_remove(idx);
        self.syn_hue.swap_remove(idx);
    }

    fn upsert_synapse(
        &mut self,
        pre: u16,
        post: u16,
        delta: f32,
        kind: u8,
        hue: u8,
        max_w: f32,
    ) -> usize {
        if let Some(k) = self.find_synapse(pre, post) {
            if self.syn_kind[k] == SYN_DAYTIME_NOISE && kind == SYN_HIPP_INTRA {
                // Convert weak noise link if a genuine causal spike reinforces it.
                self.syn_kind[k] = SYN_HIPP_INTRA;
                self.syn_hue[k] = hue;
            }
            self.syn_weight[k] = (self.syn_weight[k] + delta).min(max_w);
            self.syn_flash[k] = self.syn_flash[k].max(0.85);
            k
        } else {
            let init_w = delta.min(max_w);
            if let Some(k) = self.push_synapse(pre, post, init_w, kind, hue) {
                self.syn_flash[k] = 0.85;
                k
            } else {
                0
            }
        }
    }

    fn inject_random_noise_synapse(&mut self) {
        if self.syn_pre.len() >= MAX_SYNAPSES - 8 {
            return;
        }
        for _ in 0..8 {
            let u = self.rng.range_usize(N_HIPP) as u16;
            let v = self.rng.range_usize(N_HIPP) as u16;
            if u == v {
                continue;
            }
            if let Some(k) = self.find_synapse(u, v) {
                // Never overwrite strong learned causal pathways with noise.
                if self.syn_kind[k] == SYN_HIPP_INTRA && self.syn_weight[k] > 0.35 {
                    continue;
                }
                if self.syn_kind[k] == SYN_DAYTIME_NOISE {
                    self.syn_weight[k] = (self.syn_weight[k] + 0.04).min(0.32);
                    self.syn_flash[k] = 0.7;
                    return;
                }
                continue;
            }
            let w = 0.16 + self.rng.next_f32() * 0.16; // [0.16, 0.32]
            if let Some(k) = self.push_synapse(u, v, w, SYN_DAYTIME_NOISE, HUE_NOISE_CRIMSON) {
                self.syn_flash[k] = 0.9;
            }
            return;
        }
    }

    fn record_observed_edge(&mut self, pre: u16, post: u16) {
        if !self.observed_edges.iter().any(|&(a, b)| a == pre && b == post) {
            self.observed_edges.push((pre, post));
        }
    }

    fn apply_heterosynaptic_competition(&mut self, pre: u16) {
        let mut strong_count = 0usize;
        for k in 0..self.syn_pre.len() {
            if self.syn_pre[k] == pre
                && self.syn_kind[k] == SYN_HIPP_INTRA
                && self.syn_weight[k] > 0.45
            {
                strong_count += 1;
            }
        }
        if strong_count >= 3 {
            for k in 0..self.syn_pre.len() {
                if self.syn_pre[k] == pre && self.syn_kind[k] == SYN_HIPP_INTRA {
                    self.syn_weight[k] *= 0.85;
                }
            }
        }
    }

    fn push_event(
        &mut self,
        pre: u16,
        post: u16,
        syn_kind: u8,
        current: f32,
        delay: f32,
        hue: u8,
        dir: u8,
    ) {
        if self.evt_pre.len() >= MAX_EVENTS {
            return;
        }
        self.evt_pre.push(pre);
        self.evt_post.push(post);
        self.evt_syn_kind.push(syn_kind);
        self.evt_current.push(current);
        self.evt_delay.push(delay);
        self.evt_hue.push(hue);
        self.evt_dir.push(dir);
    }

    fn push_pulse(&mut self, pre: u16, post: u16, _delay_ms: f32, hue: u8) {
        if self.pulse_pre.len() >= MAX_PULSES {
            return;
        }
        // Keep pulses spaced cleanly along each axon rather than stacking into white blobs.
        for p in 0..self.pulse_pre.len() {
            if self.pulse_pre[p] == pre && self.pulse_post[p] == post && self.pulse_t[p] < 0.28 {
                return;
            }
        }
        self.pulse_pre.push(pre);
        self.pulse_post.push(post);
        self.pulse_t.push(0.0);
        // Wall-clock visual speed (fraction of axon length per second):
        // radial violet cross-layer transfer takes ~380 ms; intra-shell hops take ~310 ms.
        let speed = if hue == HUE_CROSS_VIOLET { 2.6 } else { 3.2 };
        self.pulse_speed.push(speed);
        self.pulse_hue.push(hue);
    }

    fn advance_visuals(&mut self, dt_sec: f32, speed: f32) {
        let neuron_decay = (1.0 - dt_sec * 4.2).clamp(0.55, 0.99);
        let syn_decay = (1.0 - dt_sec * 3.0).clamp(0.60, 0.99);
        for i in 0..N_TOTAL {
            self.flash[i] *= neuron_decay;
        }
        for i in 0..N_HIPP {
            self.hipp_cell_flash[i] *= syn_decay;
        }
        for k in 0..self.syn_flash.len() {
            self.syn_flash[k] *= syn_decay;
        }

        let pace = 0.65 + 0.35 * speed;
        let mut p = self.pulse_pre.len();
        while p > 0 {
            p -= 1;
            let next_t = self.pulse_t[p] + self.pulse_speed[p] * dt_sec * pace;
            if next_t >= 1.0 {
                self.pulse_pre.swap_remove(p);
                self.pulse_post.swap_remove(p);
                self.pulse_t.swap_remove(p);
                self.pulse_speed.swap_remove(p);
                self.pulse_hue.swap_remove(p);
            } else {
                self.pulse_t[p] = next_t;
            }
        }
    }

    fn weight_of(&self, pre: u16, post: u16) -> f32 {
        self.find_synapse(pre, post)
            .map(|k| self.syn_weight[k])
            .unwrap_or(0.0)
    }

    fn step_ms(&mut self) {
        self.sim_time_ms += 1.0;

        // Adaptation & refractory updates (visual glows decay in wall-clock time via advance_visuals).
        for i in 0..N_TOTAL {
            self.adapt[i] *= 0.995;
            if self.refractory[i] > 0.0 {
                self.refractory[i] = (self.refractory[i] - 1.0).max(0.0);
            }
        }
        self.swr_inhib *= 0.94;
        self.swr_power *= 0.955;
        self.recent_spikes *= 0.96;

        // Leak membrane potentials.
        let hipp_decay = if self.mode == MODE_DEEP_SLEEP {
            DECAY_HIPP_SLEEP
        } else {
            DECAY_HIPP_WAKE
        };
        for i in 0..N_HIPP {
            self.v[i] *= hipp_decay;
        }
        for i in N_HIPP..N_TOTAL {
            self.v[i] *= DECAY_CTX;
        }

        // Mode-specific background noise & spontaneous SWR ignition.
        let mut static_lfp_spike = 0.0f32;
        if self.mode == MODE_DEEP_SLEEP {
            // Subthreshold background noise across hippocampus.
            for i in 0..N_HIPP {
                let jitter = (self.rng.next_f32() - 0.5) * 0.05;
                self.v[i] = (self.v[i] + jitter).max(-0.2);
            }

            // Noise disruption: erratic crimson static flashes + mid-flight pulse truncation.
            if self.noise_disruption {
                if self.rng.next_f32() < 0.14 {
                    let target = self.rng.range_usize(N_TOTAL);
                    self.flash[target] = 1.0;
                    self.flash_hue[target] = HUE_NOISE_CRIMSON as f32;
                    if target < N_HIPP {
                        self.hipp_cell_flash[target] = 0.95;
                        self.hipp_cell_hue[target] = HUE_NOISE_CRIMSON as f32;
                    }
                    static_lfp_spike = (self.rng.next_f32() - 0.5) * 2.1;
                }
                let mut e = self.evt_pre.len();
                while e > 0 {
                    e -= 1;
                    if self.rng.next_f32() < 0.30 {
                        self.evt_pre.swap_remove(e);
                        self.evt_post.swap_remove(e);
                        self.evt_syn_kind.swap_remove(e);
                        self.evt_current.swap_remove(e);
                        self.evt_delay.swap_remove(e);
                        self.evt_hue.swap_remove(e);
                        self.evt_dir.swap_remove(e);
                    }
                }
                let mut p = self.pulse_pre.len();
                while p > 0 {
                    p -= 1;
                    if self.rng.next_f32() < 0.30 {
                        self.pulse_pre.swap_remove(p);
                        self.pulse_post.swap_remove(p);
                        self.pulse_t.swap_remove(p);
                        self.pulse_speed.swap_remove(p);
                        self.pulse_hue.swap_remove(p);
                    }
                }
            }

            // Spontaneous SWR ignition driven strictly by local synaptic weights & adaptation.
            if self.quiet_ms >= 28.0 && self.swr_inhib < 0.05 && self.evt_pre.is_empty() {
                if let Some(seed_node) = self.pick_swr_trigger_node() {
                    self.v[seed_node] += 0.56;
                    self.adapt[seed_node] += 1.15;
                    // Decide whether seed node initiates toward a strong forward or reverse edge.
                    self.spike_dir[seed_node] = self.infer_node_launch_dir(seed_node);
                    self.swr_active_ms = 0.0;
                    self.swr_fwd_hops = 0;
                    self.swr_rev_hops = 0;
                    self.swr_fwd_counted = false;
                    self.swr_rev_counted = false;
                }
            }

            // Global multiplicative synaptic downscaling (SHY) applies only to fast hippocampal
            // and daytime noise links; consolidated cortical weights stay monotonic & stable.
            for k in 0..self.syn_weight.len() {
                if matches!(self.syn_kind[k], SYN_HIPP_INTRA | SYN_DAYTIME_NOISE) {
                    self.syn_weight[k] *= SHY_DECAY_HIPP;
                }
            }

            // O(1) swap_remove pruning of hippocampal/noise synapses below PRUNE_THRESHOLD.
            let mut k = self.syn_pre.len();
            while k > 0 {
                k -= 1;
                if matches!(self.syn_kind[k], SYN_HIPP_INTRA | SYN_DAYTIME_NOISE)
                    && self.syn_weight[k] < PRUNE_THRESHOLD
                {
                    self.remove_synapse_swap(k);
                    self.pruned_synapse_count += 1;
                }
            }
        }

        // Deliver axonal spike events whose delay has elapsed.
        let mut incoming_dir = [0u8; N_TOTAL];
        let mut e = self.evt_pre.len();
        while e > 0 {
            e -= 1;
            self.evt_delay[e] -= 1.0;
            if self.evt_delay[e] <= 0.0 {
                let post = self.evt_post[e] as usize;
                let current = self.evt_current[e];
                let dir = self.evt_dir[e];
                if self.refractory[post] <= 0.0 {
                    self.v[post] += current;
                    if dir != 0 {
                        incoming_dir[post] = dir;
                    }
                }
                self.evt_pre.swap_remove(e);
                self.evt_post.swap_remove(e);
                self.evt_syn_kind.swap_remove(e);
                self.evt_current.swap_remove(e);
                self.evt_delay.swap_remove(e);
                self.evt_hue.swap_remove(e);
                self.evt_dir.swap_remove(e);
            }
        }

        // Check LIF firing thresholds across Hippocampus and Neocortex.
        let mut spiked_hipp = false;
        let hipp_thresh = match self.mode {
            MODE_DEEP_SLEEP => V_THRESH_HIPP_SLEEP + self.swr_inhib,
            MODE_RECALL => 999.0, // Hippocampus completely silenced in Cortex-Only Recall
            _ => V_THRESH_WAKE,
        };
        let ctx_thresh = match self.mode {
            MODE_DEEP_SLEEP => V_THRESH_CTX_SLEEP,
            MODE_RECALL => V_THRESH_CTX_RECALL,
            _ => V_THRESH_WAKE,
        };

        let mut fired_list = [(0usize, 0u8); N_TOTAL];
        let mut fired_len = 0usize;

        for i in 0..N_HIPP {
            if self.refractory[i] <= 0.0 && self.v[i] >= hipp_thresh {
                let dir = if incoming_dir[i] != 0 {
                    incoming_dir[i]
                } else {
                    self.spike_dir[i]
                };
                self.v[i] = 0.0;
                self.refractory[i] = REFRACTORY_HIPP_MS;
                self.adapt[i] += 0.08;
                spiked_hipp = true;
                fired_list[fired_len] = (i, dir);
                fired_len += 1;
            }
        }

        for i in N_HIPP..N_TOTAL {
            if self.refractory[i] <= 0.0 && self.v[i] >= ctx_thresh {
                self.v[i] = 0.0;
                self.refractory[i] = REFRACTORY_CTX_MS;
                fired_list[fired_len] = (i, 0);
                fired_len += 1;
            }
        }

        if spiked_hipp {
            self.quiet_ms = 0.0;
            self.swr_active_ms = 22.0;
            if self.mode == MODE_DEEP_SLEEP {
                self.swr_power = (self.swr_power + 0.38).min(1.0);
            }
        } else {
            self.quiet_ms += 1.0;
            if self.swr_active_ms > 0.0 {
                self.swr_active_ms = (self.swr_active_ms - 1.0).max(0.0);
            }
        }

        // Process post-spike plasticity, visuals, and outgoing axonal transmission.
        for &(idx, dir) in &fired_list[..fired_len] {
            self.recent_spikes += 1.0;
            if idx < N_HIPP {
                self.on_hipp_spike(idx, dir);
            } else {
                self.on_ctx_spike(idx);
            }
        }

        // Push one simulated LFP brainwave sample per ms.
        self.push_lfp_sample(static_lfp_spike);
    }

    fn infer_node_launch_dir(&self, node: usize) -> u8 {
        let mut best_fwd = 0.0f32;
        let mut best_rev = 0.0f32;
        for k in 0..self.syn_pre.len() {
            if self.syn_pre[k] as usize == node && self.syn_kind[k] == SYN_HIPP_INTRA {
                let post = self.syn_post[k];
                let w = self.syn_weight[k];
                let w_opp = self.weight_of(post, node as u16);
                if w >= w_opp {
                    best_fwd = best_fwd.max(w);
                } else {
                    best_rev = best_rev.max(w);
                }
            }
        }
        if best_fwd >= best_rev {
            1
        } else {
            2
        }
    }

    /// Computes spontaneous SWR initiation strictly from each neuron's actual attached
    /// hippocampal synaptic strength, boundary asymmetry, and slow spike-frequency adaptation.
    fn pick_swr_trigger_node(&mut self) -> Option<usize> {
        let mut sum_out = [0.0f32; N_HIPP];
        let mut sum_in = [0.0f32; N_HIPP];
        let mut has_strong_out = [false; N_HIPP];

        for k in 0..self.syn_pre.len() {
            if self.syn_kind[k] == SYN_HIPP_INTRA && self.syn_weight[k] >= 0.32 {
                let u = self.syn_pre[k] as usize;
                let v = self.syn_post[k] as usize;
                let w = self.syn_weight[k];
                if u < N_HIPP && v < N_HIPP {
                    sum_out[u] += w;
                    sum_in[v] += w;
                    has_strong_out[u] = true;
                }
            }
        }

        let mut scores = [0.0f32; N_HIPP];
        let mut total = 0.0f32;
        for i in 0..N_HIPP {
            if !has_strong_out[i] || self.refractory[i] > 0.0 {
                continue;
            }
            // Boundary nodes of a directional chain have larger |sum_out - sum_in| asymmetry,
            // naturally favoring start/goal initiation without hardcoding any path list.
            let asym = (sum_out[i] - sum_in[i]).abs();
            let base_drive = 0.05 + 0.04 * sum_out[i] + 1.65 * asym;
            let score = (base_drive - self.adapt[i]).max(0.0);
            scores[i] = score;
            total += score;
        }

        if total <= 0.001 {
            return None;
        }

        let mut r = self.rng.next_f32() * total;
        for (i, &s) in scores.iter().enumerate() {
            if s <= 0.0 {
                continue;
            }
            r -= s;
            if r <= 0.0 {
                return Some(i);
            }
        }
        None
    }

    fn on_hipp_spike(&mut self, idx: usize, dir: u8) {
        let prev_spike = self.last_spike[idx];
        self.last_spike[idx] = self.sim_time_ms;

        let hue = match (self.mode, dir) {
            (MODE_DEEP_SLEEP, 2) => HUE_REV_MAGENTA,
            _ => HUE_HIPP_CYAN,
        };
        self.flash[idx] = 1.0;
        self.flash_hue[idx] = hue as f32;
        self.hipp_cell_flash[idx] = 1.0;
        self.hipp_cell_hue[idx] = hue as f32;

        if self.mode == MODE_WAKE {
            // Nearest-neighbor causal STDP across hippocampal place cells.
            let mut best_pre: Option<usize> = None;
            let mut best_dt = f32::MAX;
            for pre in 0..N_HIPP {
                if pre == idx {
                    continue;
                }
                let dt = self.sim_time_ms - self.last_spike[pre];
                if (0.5..=STDP_WINDOW_HIPP_MS).contains(&dt) && dt < best_dt {
                    best_dt = dt;
                    best_pre = Some(pre);
                }
            }
            if let Some(pre) = best_pre {
                let dw_fwd = STDP_A_PLUS_HIPP * (-best_dt / STDP_TAU_HIPP_MS).exp();
                let pre_u = pre as u16;
                let post_u = idx as u16;
                self.upsert_synapse(pre_u, post_u, dw_fwd, SYN_HIPP_INTRA, HUE_HIPP_CYAN, 0.95);
                self.record_observed_edge(pre_u, post_u);

                // Theta-overlap reverse collateral: subthreshold in Wake (< 1.0), active in
                // disinhibited Deep Sleep (> 0.44), enabling emergent Reverse Replay.
                let rev_existing = self.weight_of(post_u, pre_u);
                if rev_existing < STDP_REV_CAP {
                    let dw_rev = (STDP_REV_FACTOR * dw_fwd).min(STDP_REV_CAP - rev_existing);
                    if dw_rev > 0.01 {
                        self.upsert_synapse(
                            post_u,
                            pre_u,
                            dw_rev,
                            SYN_HIPP_INTRA,
                            HUE_REV_MAGENTA,
                            STDP_REV_CAP,
                        );
                    }
                }

                self.apply_heterosynaptic_competition(pre_u);
            }
            // Prevent spurious self-refire while prev_spike was recorded.
            let _ = prev_spike;
        }

        // Propagate outgoing hippocampal & cross-layer axons.
        let syn_count = self.syn_pre.len();
        for k in 0..syn_count {
            if self.syn_pre[k] as usize != idx {
                continue;
            }
            let post = self.syn_post[k];
            let kind = self.syn_kind[k];
            let w = self.syn_weight[k];

            match kind {
                SYN_HIPP_INTRA => {
                    if self.mode == MODE_DEEP_SLEEP {
                        let w_opp = self.weight_of(post, idx as u16);
                        let is_fwd = w >= w_opp;
                        let next_dir = if is_fwd { 1 } else { 2 };
                        let edge_hue = if is_fwd {
                            HUE_HIPP_CYAN
                        } else {
                            HUE_REV_MAGENTA
                        };

                        // Only transmit along matching wave polarity (or initial launch).
                        if dir != 0 && dir != next_dir {
                            continue;
                        }

                        // Stabilize actively replayed hippocampal synapses against SHY decay.
                        let cap = if is_fwd { 0.95 } else { STDP_REV_CAP };
                        let next_w = (w + SHY_TAG_STABILIZE).min(cap);
                        self.syn_weight[k] = next_w;
                        self.syn_flash[k] = 1.0;
                        self.syn_hue[k] = edge_hue;

                        if is_fwd {
                            self.swr_fwd_hops += 1;
                            if self.swr_fwd_hops >= 2 && !self.swr_fwd_counted {
                                self.forward_replay_count += 1;
                                self.swr_fwd_counted = true;
                            }
                        } else {
                            self.swr_rev_hops += 1;
                            if self.swr_rev_hops >= 2 && !self.swr_rev_counted {
                                self.reverse_replay_count += 1;
                                self.swr_rev_counted = true;
                            }
                        }

                        if self.refractory[post as usize] <= 0.0 {
                            let drive = if is_fwd {
                                next_w.max(0.56)
                            } else {
                                next_w.max(0.52)
                            };
                            self.push_event(
                                idx as u16,
                                post,
                                kind,
                                drive,
                                AXON_DELAY_MS,
                                edge_hue,
                                next_dir,
                            );
                            self.push_pulse(idx as u16, post, AXON_DELAY_MS, edge_hue);
                        }
                    } else if self.mode == MODE_WAKE {
                        // Weak subthreshold echo in Wake keeps inner web faintly shimmering.
                        self.syn_flash[k] = self.syn_flash[k].max(0.55);
                        self.push_pulse(idx as u16, post, 5.0, HUE_HIPP_CYAN);
                    }
                }
                SYN_CROSS_LAYER => {
                    if self.mode == MODE_DEEP_SLEEP {
                        let gain = if dir == 2 {
                            CROSS_LAYER_GAIN_SLEEP_REV
                        } else {
                            CROSS_LAYER_GAIN_SLEEP_FWD
                        };
                        let drive = w * gain;
                        if dir != 2 && !self.noise_disruption {
                            // Slowly reinforce active cross-layer projection during clean replay.
                            self.syn_weight[k] = (w + 0.008).min(CROSS_LAYER_MAX_W);
                        }
                        if dir != 2 {
                            self.syn_flash[k] = 1.0;
                            self.push_event(
                                idx as u16,
                                post,
                                kind,
                                drive,
                                AXON_DELAY_MS * 0.75,
                                HUE_CROSS_VIOLET,
                                1,
                            );
                            self.push_pulse(
                                idx as u16,
                                post,
                                AXON_DELAY_MS * 0.75,
                                HUE_CROSS_VIOLET,
                            );
                        } else {
                            // Subthreshold faint feedback during reverse replay.
                            self.syn_flash[k] = self.syn_flash[k].max(0.25);
                            self.push_event(
                                idx as u16,
                                post,
                                kind,
                                drive,
                                AXON_DELAY_MS,
                                HUE_REV_MAGENTA,
                                2,
                            );
                        }
                    } else if self.mode == MODE_WAKE {
                        // Subthreshold sensory projection in Wake (0.36 * 0.45 = 0.16 << 1.0).
                        self.syn_flash[k] = self.syn_flash[k].max(0.35);
                        self.push_event(
                            idx as u16,
                            post,
                            kind,
                            w * CROSS_LAYER_GAIN_WAKE,
                            AXON_DELAY_MS,
                            HUE_CROSS_VIOLET,
                            0,
                        );
                    }
                }
                _ => {}
            }
        }
        self.swr_inhib += 0.032;
        self.spike_dir[idx] = 0;
    }

    fn on_ctx_spike(&mut self, idx: usize) {
        self.last_spike[idx] = self.sim_time_ms;
        self.flash[idx] = 1.0;
        self.flash_hue[idx] = HUE_CTX_GOLD as f32;

        if self.mode == MODE_DEEP_SLEEP {
            // Slow cortical STDP driven by hippocampal forward replay projections.
            let disrupt_scale = if self.noise_disruption { 0.04 } else { 1.0 };
            let eta = STDP_ETA_CTX * disrupt_scale;

            // Only strengthen the nearest causal cortical predecessor to avoid skip shortcuts.
            let mut best_pre: Option<usize> = None;
            let mut best_dt = f32::MAX;
            for pre in N_HIPP..N_TOTAL {
                if pre == idx {
                    continue;
                }
                let dt = self.sim_time_ms - self.last_spike[pre];
                if (0.5..=STDP_WINDOW_CTX_MS).contains(&dt) && dt < best_dt {
                    best_dt = dt;
                    best_pre = Some(pre);
                }
            }
            if let Some(pre) = best_pre {
                let dw = eta * (-best_dt / STDP_TAU_CTX_MS).exp();
                if dw > 0.002 {
                    self.upsert_synapse(
                        pre as u16,
                        idx as u16,
                        dw,
                        SYN_CTX_INTRA,
                        HUE_CTX_GOLD,
                        0.92,
                    );
                }
            }
        } else if self.mode == MODE_RECALL {
            let cell = (idx - N_HIPP) as u8;
            if !self.recalled_seq.contains(&cell) {
                self.recalled_seq.push(cell);
            }

            // Propagate purely along consolidated intra-cortical pathways.
            let syn_count = self.syn_pre.len();
            for k in 0..syn_count {
                if self.syn_pre[k] as usize == idx && self.syn_kind[k] == SYN_CTX_INTRA {
                    let post = self.syn_post[k];
                    let w = self.syn_weight[k];
                    if w >= V_THRESH_CTX_RECALL && self.refractory[post as usize] <= 0.0 {
                        self.syn_flash[k] = 1.0;
                        self.push_event(
                            idx as u16,
                            post,
                            SYN_CTX_INTRA,
                            w,
                            AXON_DELAY_MS,
                            HUE_CTX_GOLD,
                            0,
                        );
                        self.push_pulse(idx as u16, post, AXON_DELAY_MS, HUE_CTX_GOLD);
                    }
                }
            }
        }
    }

    fn push_lfp_sample(&mut self, static_spike: f32) {
        self.theta_phase += 2.0 * PI * 0.006; // 6 Hz theta at 1 ms sample rate
        self.ripple_phase += 2.0 * PI * 0.19; // ~190 Hz sharp-wave ripple carrier

        let sample = match self.mode {
            MODE_WAKE => {
                0.42 * self.theta_phase.sin()
                    + 0.08 * (self.theta_phase * 2.5).sin()
                    + (self.rng.next_f32() - 0.5) * 0.08
                    + (self.recent_spikes * 0.08).min(0.45)
            }
            MODE_DEEP_SLEEP => {
                let slow_wave = 0.22 * (self.theta_phase * 0.35).sin();
                let spindle = self.swr_power * 0.72 * self.ripple_phase.sin();
                let noise = if self.noise_disruption {
                    (self.rng.next_f32() - 0.5) * 0.65 + static_spike
                } else {
                    (self.rng.next_f32() - 0.5) * 0.07
                };
                (slow_wave + spindle + noise).clamp(-1.0, 1.0)
            }
            MODE_RECALL => {
                let beta_gamma =
                    0.35 * (self.theta_phase * 3.8).sin() + 0.18 * (self.theta_phase * 7.2).sin();
                (beta_gamma + (self.recent_spikes * 0.12).min(0.45)).clamp(-1.0, 1.0)
            }
            _ => 0.0,
        };

        // Shift ring in-place so JS reads a linear chronological Float32Array directly.
        self.lfp_buf.copy_within(1..LFP_LEN, 0);
        self.lfp_buf[LFP_LEN - 1] = sample;
    }

    #[inline]
    fn layout_pos(&self, i: usize) -> [f32; 3] {
        let sx = self.pos_x[i];
        let sy = self.pos_y[i];
        let sz = self.pos_z[i];

        // Sculpt Brain silhouette: arched bilateral hippocampus (inner) & two-hemisphere cortex (outer).
        let (bx, by, bz) = if i < N_HIPP {
            let nz = sz / R_INNER;
            (sx * 0.92, sy * 0.72 + 0.18 * (1.0 - nz * nz), sz * 1.12)
        } else {
            let nx = sx / R_OUTER;
            let ny = sy / R_OUTER;
            let ax = nx.abs();
            let fissure = if ax < 0.34 { 0.76 + 0.24 * (ax / 0.34) } else { 1.0 + 0.08 * ax };
            let base_flat = if ny < -0.22 { 0.80 } else { 1.0 };
            (sx * 0.96 * fissure, sy * 0.84 * base_flat * fissure, sz * 1.18)
        };

        let m = self.layout_mix;
        if m <= 0.0001 {
            return [bx, by, bz];
        }

        // AI/ML view: left 8x8 Replay Buffer feeding a 4-layer (4x4 each) deep Base Model on the right.
        let cell = i & 63;
        let (ax, ay, az) = if i < N_HIPP {
            (
                -1.90,
                (3.5 - (cell >> 3) as f32) * 0.32,
                ((cell & 7) as f32 - 3.5) * 0.32,
            )
        } else {
            let layer_idx = (cell >> 4) as f32;
            let local = cell & 15;
            (
                -0.55 + layer_idx * 0.82,
                (1.5 - (local >> 2) as f32) * 0.56,
                ((local & 3) as f32 - 1.5) * 0.56,
            )
        };
        [
            bx + (ax - bx) * m,
            by + (ay - by) * m,
            bz + (az - bz) * m,
        ]
    }

    fn refresh_render_buffers(&mut self) {
        // 1. Pack 128 instanced neurons: [x, y, z, v_norm, flash, layer, hue_id, scale]
        let v_div = match self.mode {
            MODE_DEEP_SLEEP => V_THRESH_HIPP_SLEEP,
            MODE_RECALL => V_THRESH_CTX_RECALL,
            _ => V_THRESH_WAKE,
        };
        for i in 0..N_TOTAL {
            let base = i * NEURON_STRIDE;
            let fl = self.flash[i];
            let layer = self.layer[i];
            let v_norm = (self.v[i] / v_div).clamp(0.0, 1.5);
            let dim_hipp = if self.mode == MODE_RECALL && layer < 0.5 {
                0.45
            } else {
                1.0
            };
            let pos = self.layout_pos(i);
            self.neuron_render_buf[base] = pos[0];
            self.neuron_render_buf[base + 1] = pos[1];
            self.neuron_render_buf[base + 2] = pos[2];
            self.neuron_render_buf[base + 3] = v_norm * dim_hipp;
            self.neuron_render_buf[base + 4] = fl;
            self.neuron_render_buf[base + 5] = layer;
            self.neuron_render_buf[base + 6] = self.flash_hue[i];
            self.neuron_render_buf[base + 7] =
                (if layer < 0.5 { 0.044 } else { 0.050 }) * (1.0 + 1.25 * fl) * (0.78 + 0.22 * dim_hipp);
        }

        // 2. Pack dynamic synapse line buffer: 2 vertices x [x, y, z, r, g, b, alpha]
        let recall_active = self.mode == MODE_RECALL;
        for k in 0..self.syn_pre.len() {
            let pre = self.syn_pre[k] as usize;
            let post = self.syn_post[k] as usize;
            let w = self.syn_weight[k];
            let kind = self.syn_kind[k];
            let fl = self.syn_flash[k];
            let rgb = hue_rgb(self.syn_hue[k]);

            let base_alpha = match kind {
                SYN_CROSS_LAYER => {
                    if recall_active {
                        0.02
                    } else {
                        0.04 + 0.92 * fl
                    }
                }
                SYN_DAYTIME_NOISE => (0.14 + 0.35 * w) * if recall_active { 0.08 } else { 1.0 } + 0.45 * fl,
                SYN_CTX_INTRA => (0.24 + 0.68 * w) + 0.85 * fl,
                _ => {
                    let dim = if recall_active { 0.06 } else { 1.0 };
                    (0.14 + 0.55 * w) * dim + 0.85 * fl
                }
            };
            let alpha = base_alpha.clamp(0.0, 1.0);
            let boost = 1.0 + 1.8 * fl;
            let p0 = self.layout_pos(pre);
            let p1 = self.layout_pos(post);

            let off = k * SYNAPSE_STRIDE;
            // Pre vertex (slightly dimmer tail).
            self.syn_render_buf[off] = p0[0];
            self.syn_render_buf[off + 1] = p0[1];
            self.syn_render_buf[off + 2] = p0[2];
            self.syn_render_buf[off + 3] = rgb[0] * boost * 0.72;
            self.syn_render_buf[off + 4] = rgb[1] * boost * 0.72;
            self.syn_render_buf[off + 5] = rgb[2] * boost * 0.72;
            self.syn_render_buf[off + 6] = alpha * 0.62;

            // Post vertex (brighter arrow head).
            self.syn_render_buf[off + 7] = p1[0];
            self.syn_render_buf[off + 8] = p1[1];
            self.syn_render_buf[off + 9] = p1[2];
            self.syn_render_buf[off + 10] = rgb[0] * boost;
            self.syn_render_buf[off + 11] = rgb[1] * boost;
            self.syn_render_buf[off + 12] = rgb[2] * boost;
            self.syn_render_buf[off + 13] = alpha;
        }

        // 3. Pack instanced pulse billboards: [x, y, z, r, g, b, size, alpha]
        for p in 0..self.pulse_pre.len() {
            let pre = self.pulse_pre[p] as usize;
            let post = self.pulse_post[p] as usize;
            let t = self.pulse_t[p];
            let rgb = hue_rgb(self.pulse_hue[p]);
            let p0 = self.layout_pos(pre);
            let p1 = self.layout_pos(post);

            let x = p0[0] + (p1[0] - p0[0]) * t;
            let y = p0[1] + (p1[1] - p0[1]) * t;
            let z = p0[2] + (p1[2] - p0[2]) * t;
            let fade = (t * PI).sin().max(0.35);

            let off = p * PULSE_STRIDE;
            self.pulse_render_buf[off] = x;
            self.pulse_render_buf[off + 1] = y;
            self.pulse_render_buf[off + 2] = z;
            self.pulse_render_buf[off + 3] = rgb[0] * 1.25;
            self.pulse_render_buf[off + 4] = rgb[1] * 1.25;
            self.pulse_render_buf[off + 5] = rgb[2] * 1.25;
            self.pulse_render_buf[off + 6] = 0.055 + 0.032 * fade;
            self.pulse_render_buf[off + 7] = 0.88 * fade;
        }
    }

    fn refresh_telemetry(&mut self) {
        let mut plastic_count = 0u32;
        let mut noise_count = 0u32;
        for k in 0..self.syn_kind.len() {
            match self.syn_kind[k] {
                SYN_DAYTIME_NOISE => {
                    plastic_count += 1;
                    noise_count += 1;
                }
                SYN_HIPP_INTRA | SYN_CTX_INTRA => {
                    plastic_count += 1;
                }
                _ => {}
            }
        }

        // Compute short-term (hippocampus) and long-term (neocortex) memory strength over
        // the observed daytime transitions strictly as an evaluation readout.
        let (st_strength, lt_strength) = if self.observed_edges.is_empty() {
            (0.0f32, 0.0f32)
        } else {
            let mut hipp_sum = 0.0f32;
            let mut ctx_sum = 0.0f32;
            for &(a, b) in &self.observed_edges {
                let wh = self.weight_of(a, b);
                let wc = self.weight_of(a + N_HIPP as u16, b + N_HIPP as u16);
                hipp_sum += (wh / 0.72).clamp(0.0, 1.0);
                ctx_sum += (wc / 0.60).clamp(0.0, 1.0);
            }
            let denom = self.observed_edges.len() as f32;
            (hipp_sum / denom, ctx_sum / denom)
        };

        let noise_pct = if plastic_count > 0 {
            (noise_count as f32 / plastic_count as f32) * 100.0
        } else {
            0.0
        };

        let pop_rate_hz = (self.recent_spikes / 25.0) * (1000.0 / N_TOTAL as f32);

        self.telemetry_buf[0] = st_strength;
        self.telemetry_buf[1] = lt_strength;
        self.telemetry_buf[2] = plastic_count as f32;
        self.telemetry_buf[3] = noise_count as f32;
        self.telemetry_buf[4] = noise_pct;
        self.telemetry_buf[5] = self.forward_replay_count as f32;
        self.telemetry_buf[6] = self.reverse_replay_count as f32;
        self.telemetry_buf[7] = self.pruned_synapse_count as f32;
        self.telemetry_buf[8] = pop_rate_hz;
        self.telemetry_buf[9] = self.swr_power;
        self.telemetry_buf[10] = self.mode as f32;
        self.telemetry_buf[11] = if self.noise_disruption { 1.0 } else { 0.0 };
        self.telemetry_buf[12] = self.recalled_seq.len() as f32;
        self.telemetry_buf[13] = self.syn_pre.len() as f32;
        self.telemetry_buf[14] = self.pulse_pre.len() as f32;
        self.telemetry_buf[15] = self.sim_time_ms;
    }

    #[cfg(test)]
    fn run_recall_to_completion(&mut self, start_cell: usize) -> Vec<u8> {
        self.start_cortex_recall(start_cell);
        self.advance_ms(120);
        self.recalled_seq.clone()
    }

    #[cfg(test)]
    fn count_kind(&self, kind: u8) -> usize {
        self.syn_kind.iter().filter(|&&k| k == kind).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn explore_path(sim: &mut SleepSnn, path: &[usize], noise_burst: usize) {
        for &cell in path {
            sim.explore_cell(cell, noise_burst);
        }
    }

    #[test]
    fn test_double_shell_topology_and_soa_pointers() {
        let sim = SleepSnn::new();
        assert_eq!(sim.neuron_count(), 128);
        assert_eq!(sim.synapse_count(), 64); // 64 fixed cross-layer projections

        for i in 0..N_HIPP {
            let r = (sim.pos_x[i].powi(2) + sim.pos_y[i].powi(2) + sim.pos_z[i].powi(2)).sqrt();
            assert!((r - R_INNER).abs() < 1e-4, "inner node {} radius {}", i, r);
        }
        for i in N_HIPP..N_TOTAL {
            let r = (sim.pos_x[i].powi(2) + sim.pos_y[i].powi(2) + sim.pos_z[i].powi(2)).sqrt();
            assert!((r - R_OUTER).abs() < 1e-4, "outer node {} radius {}", i, r);
        }

        assert!(!sim.neuron_instance_ptr().is_null());
        assert!(!sim.synapse_line_ptr().is_null());
        assert!(!sim.pulse_instance_ptr().is_null());
        assert!(!sim.lfp_ptr().is_null());
        assert!(!sim.telemetry_ptr().is_null());
        assert!(!sim.neuron_pos_x_ptr().is_null());
        assert!(!sim.neuron_pos_y_ptr().is_null());
        assert!(!sim.neuron_pos_z_ptr().is_null());
        assert!(!sim.neuron_v_ptr().is_null());
        assert!(!sim.synapse_weight_ptr().is_null());
        assert!(!sim.hipp_cell_flash_ptr().is_null());
        assert!(!sim.hipp_cell_hue_ptr().is_null());
        assert!(!sim.recalled_ptr().is_null());
    }

    #[test]
    fn test_daytime_stdp_write_and_pre_sleep_recall_empty() {
        let mut sim = SleepSnn::new();
        let path = [0, 1, 2, 10, 18, 26];
        explore_path(&mut sim, &path, 3);

        assert!(sim.count_kind(SYN_HIPP_INTRA) >= path.len() - 1);
        assert!(sim.count_kind(SYN_DAYTIME_NOISE) > 0);
        assert!(
            sim.telemetry_buf[0] > 0.65,
            "expected short-term memory > 0.65, got {}",
            sim.telemetry_buf[0]
        );
        assert!(
            sim.telemetry_buf[1] < 0.05,
            "cortex should remain unconsolidated before sleep, got {}",
            sim.telemetry_buf[1]
        );

        let pre_recall = sim.run_recall_to_completion(path[0]);
        assert!(
            pre_recall.len() <= 1,
            "pre-sleep cortex recall should stop at start node, got {:?}",
            pre_recall
        );
    }

    #[test]
    fn test_deep_sleep_emergent_replay_and_cortical_consolidation() {
        let mut sim = SleepSnn::new();
        let path = [0, 1, 2, 10, 18, 26];
        explore_path(&mut sim, &path, 3);

        sim.set_mode(MODE_DEEP_SLEEP);
        sim.advance_ms(1800);

        let fwd = sim.forward_replay_count;
        let rev = sim.reverse_replay_count;
        let lt = sim.telemetry_buf[1];

        assert!(fwd > 0, "expected emergent forward SWR replays > 0");
        assert!(rev > 0, "expected emergent reverse SWR replays > 0");
        assert!(
            lt > 0.65,
            "expected long-term cortical consolidation > 0.65, got {} (fwd={}, rev={})",
            lt,
            fwd,
            rev
        );

        let recalled = sim.run_recall_to_completion(path[0]);
        let expected: Vec<u8> = path.iter().map(|&x| x as u8).collect();
        assert_eq!(
            recalled, expected,
            "cortex-only recall should match learned path (fwd={}, rev={}, lt={})",
            fwd, rev, lt
        );
    }

    #[test]
    fn test_shy_synaptic_pruning_removes_noise() {
        let mut sim = SleepSnn::new();
        let path = [0, 1, 2, 10, 18, 26];
        explore_path(&mut sim, &path, 5);

        let noise_before = sim.count_kind(SYN_DAYTIME_NOISE);
        assert!(noise_before >= 15, "expected daytime noise synapses, got {}", noise_before);

        sim.set_mode(MODE_DEEP_SLEEP);
        sim.advance_ms(1800);

        let noise_after = sim.count_kind(SYN_DAYTIME_NOISE);
        assert!(
            sim.pruned_synapse_count > 0,
            "expected SHY pruning to remove synapses"
        );
        assert!(
            (noise_after as f32) < (noise_before as f32) * 0.20,
            "expected noise synapses to drop below 20%: before={}, after={}",
            noise_before,
            noise_after
        );
    }

    #[test]
    fn test_noise_disruption_suppresses_consolidation() {
        let path = [0, 1, 2, 10, 18, 26];

        let mut clean = SleepSnn::new();
        explore_path(&mut clean, &path, 3);
        clean.set_mode(MODE_DEEP_SLEEP);
        clean.advance_ms(1800);
        let clean_lt = clean.telemetry_buf[1];
        let clean_recall = clean.run_recall_to_completion(path[0]);

        let mut disrupted = SleepSnn::new();
        explore_path(&mut disrupted, &path, 3);
        disrupted.set_noise_disruption(true);
        disrupted.set_mode(MODE_DEEP_SLEEP);
        disrupted.advance_ms(1800);
        let disrupted_lt = disrupted.telemetry_buf[1];
        let disrupted_recall = disrupted.run_recall_to_completion(path[0]);

        assert!(
            disrupted_lt + 0.35 < clean_lt,
            "disrupted sleep should suppress consolidation: clean_lt={}, disrupted_lt={}",
            clean_lt,
            disrupted_lt
        );
        assert!(
            disrupted_recall.len() < clean_recall.len(),
            "disrupted recall should be incomplete: clean={:?}, disrupted={:?}",
            clean_recall,
            disrupted_recall
        );
    }
}
