# Architecture

This document describes the memory layout, spiking neural network equations, and zero-dependency WebGL2 rendering pipeline inside **Why AI Needs to Sleep**.

## 1. Zero-Copy Struct-of-Arrays (SoA) WASM Bridge

All simulation state lives in pre-allocated flat `Vec` columns inside Rust (`src/lib.rs`). Rather than serializing JSON objects across the WASM boundary each frame, `SleepSnn` exposes raw pointers (`*const f32` and `*const u8`) directly into WASM linear memory. JavaScript wraps those pointers in lightweight typed-array views (`new Float32Array(wasmMemory.buffer, ptr, len)`) immediately before uploading to GPU buffers or painting the 2D HUD canvases.

```text
Rust / WASM Linear Memory (SleepSnn)           JavaScript / WebGL2
------------------------------------           -------------------
neuron_render_buf  [128 x 8 f32]   --ptr-->    Float32Array view -> gl.bufferSubData (instanced icospheres)
syn_render_buf     [<=2048 x 14]   --ptr-->    Float32Array view -> gl.bufferSubData (gl.LINES)
pulse_render_buf   [<=512 x 8 f32] --ptr-->    Float32Array view -> gl.bufferSubData (instanced billboards)
lfp_buf            [256 f32]       --ptr-->    Float32Array view -> 2D LFP sparkline canvas
telemetry_buf      [16 f32]        --ptr-->    Float32Array view -> cached DOM HUD meters
hipp_cell_flash    [64 f32]        --ptr-->    Float32Array view -> 2D maze cell glow heatmap
hipp_cell_hue      [64 f32]        --ptr-->    Float32Array view -> 2D maze replay polarity tint
recalled_seq       [<=64 u8]       --ptr-->    Uint8Array view   -> 2D maze dashed golden overlay
```

Raw simulation SoA column pointers are also exported (`neuron_pos_x_ptr`, `neuron_pos_y_ptr`, `neuron_pos_z_ptr`, `neuron_v_ptr`, `synapse_weight_ptr`).

### Packed Buffer Layouts

| Buffer | Stride | Fields |
| :--- | :--- | :--- |
| `neuron_render_buf` | `8 f32` | `[x, y, z, v_norm, flash, layer, hue_id, scale]` |
| `syn_render_buf` | `14 f32` (2 verts) | `2 x [x, y, z, r, g, b, alpha]` |
| `pulse_render_buf` | `8 f32` | `[x, y, z, r, g, b, size, alpha]` |
| `telemetry_buf` | `16 f32` | `[st, lt, plastic, noise, noise_pct, fwd, rev, pruned, rate_hz, swr_power, mode, disrupt, recall_len, syn_total, pulse_total, t_ms]` |

Creating a `Float32Array` view over `wasmMemory.buffer` performs zero memory allocation copying while staying safe if WASM linear memory ever grows (views are constructed freshly per frame right after `sim.step()`).

## 2. Concentric Fibonacci Double-Shell Topology

The network contains `N = 128` Leaky Integrate-and-Fire neurons arranged on two concentric Fibonacci spheres:

- **Inner Shell (indices `0..64`, `R = 1.15`)**: Hippocampus / Place Cells mapped 1:1 to an `8x8` spatial maze (`idx = row * 8 + col`).
- **Outer Shell (indices `64..128`, `R = 2.35`)**: Neocortex slow-weight backbone, offset by azimuth phase `0.16 rad`.

To ensure adjacent maze cells remain spatial neighbors on the 3D sphere, the 64 Fibonacci points (`y = 1 - 2(k + 0.5)/64`, `theta = golden_angle * k`) are sorted descending by latitude `y` into 8 bands of 8 nodes, then ascending by azimuth `atan2(z, x)` within each band. Fixed topographic cross-layer projections connect `i -> 64 + i` (`w_init = 0.36`, `SYN_CROSS_LAYER`).

### Brain vs. AI Architecture Mapping

In **AI / ML** mode, the renderer deliberately breaks the concentric cage into a detached `8x8` **Experience Replay Buffer** on the left and a **strictly feed-forward 4-layer MLP** (`L1 -> L2 -> L3 -> L4`) on the right — zero same-layer lateral wires or lateral pulses appear inside the blue buffer.

| Component | Neuroscience View (Brain) | AI / ML View (Modern Stack) | Wiring Rule |
| :--- | :--- | :--- | :--- |
| Fast Memory | Hippocampus (CA3 inner core) | External Replay Buffer (passive `8x8` store) | Recurrent in Brain · No lateral links in AI |
| Slow Memory | Neocortex (outer shell) | 4-Layer Feed-Forward MLP (`L1..L4`) | Sparse recurrent cortex · Strictly `L_k -> L_{k+1}` in AI |
| Sleep Transfer | 10x SWR forward/reverse bursts | Mini-batch replay & distillation (`Buffer -> L1`) | Outward violet projections |
| Standalone Proof | Cortex-only recall (hippocampus off) | Autoregressive eval (buffer off) | Feed-forward rollout `state_t -> state_{t+1}` |

Biological brains are closer to sparse, **recurrent spiking neural networks** (closer to Hopfield associative loops in CA3 plus predictive feedback in cortex) than to pure feed-forward MLPs. AI mirrors the brain's *two-speed* separation (Complementary Learning Systems) rather than its exact lateral wiring.

## 3. Emergent Dynamics Equations

### Leaky Integrate-and-Fire (LIF)

At each `1 ms` simulation substep:

```text
v[i] <- v[i] * decay + I_syn[i] + I_ext[i] + noise[i]
if refractory[i] <= 0 and v[i] >= threshold:
    spike(i)
    v[i] <- 0
    refractory[i] <- T_ref
```

| Population / Mode | Decay per 1 ms | Firing Threshold | Refractory |
| :--- | :--- | :--- | :--- |
| Hippocampus (Wake) | `0.900` | `1.00` | `22 ms` |
| Hippocampus (Deep Sleep) | `0.931` (`tau ~ 14 ms`) | `0.44 + swr_inhib` | `22 ms` |
| Hippocampus (Recall) | `0.900` | Silenced (`999.0`) | `22 ms` |
| Neocortex (Wake) | `0.946` (`tau ~ 18 ms`) | `1.00` | `24 ms` |
| Neocortex (Deep Sleep) | `0.946` | `0.62` | `24 ms` |
| Neocortex (Recall) | `0.946` | `0.48` | `24 ms` |

### Daytime Exploration & Asymmetric STDP

Dragging across the `8x8` maze drives hippocampal place cells sequentially in Wake. When `post` fires, nearest-neighbor causal STDP (`0.5 ms <= dt <= 40 ms`) updates hippocampal synapses:

```text
dw_fwd = 1.18 * exp(-dt / 22.0)                  (clamped to [0.0, 0.95])
dw_rev = min(0.76 * dw_fwd, 0.54 - w_rev)        (theta-overlap collateral)
```

Notice the key threshold separation: `w_rev <= 0.54` stays silent under Wake threshold `1.00`, but becomes excitable under disinhibited Deep Sleep threshold `0.44`, enabling spontaneous **Reverse Replay** without hardcoding any path list.

Simultaneously:
- Random weak daytime clutter (`SYN_DAYTIME_NOISE`, `w in [0.16, 0.32]`) is injected.
- **Heterosynaptic competition** scales outgoing weights from any hub with `>= 3` strong (`w > 0.45`) outgoing hippocampal edges by `0.85`, modeling finite capacity and catastrophic hub interference during all-nighter overload.

### Deep Sleep: 10x SWR Replay, Consolidation & SHY Pruning

In Deep Sleep, `step()` executes `~12 * speed` substeps of `1 ms` per 60 Hz frame (`10x` faster than Wake's `~1.2`).

1. **Spontaneous SWR Ignition**: When `quiet_ms >= 28`, `swr_inhib < 0.05`, and no axonal events are in flight, a non-refractory node is sampled proportionally to:
   ```text
   score[i] = max(0, 0.05 + 0.04 * sum_out[i] + 1.65 * |sum_out[i] - sum_in[i]| - adapt[i])
   ```
   Launcher fatigue (`adapt[seed] += 0.95`) naturally alternates initiation between path starts (**Forward Replay**, cyan `#38bdf8`) and path goals (**Reverse Replay**, magenta `#f472b6`).

2. **Systems Consolidation**: Forward hippocampal replay spikes project outward across `i -> 64 + i` with gain `2.0` (`0.36 * 2.0 = 0.72 > 0.62`, spawning violet `#c084fc` pulses). Reverse spikes project subthreshold (`gain = 0.50`), keeping cortical causal STDP cleanly forward-ordered:
   ```text
   dw_ctx = 0.135 * disrupt_scale * exp(-dt / 26.0)    (clamped to [0.0, 0.92])
   ```
   Under `Noise Disruption`, `disrupt_scale = 0.04`, in-flight axonal events/pulses drop at `30%` per ms, and random crimson static flashes disrupt replay chains.

3. **Synaptic Homeostasis (SHY) Pruning (`O(1) swap_remove`)**:
   ```text
   w_hipp_or_noise <- w * 0.9985    (each 1 ms sleep substep)
   if replayed_in_swr: w <- min(cap, w + 0.095)
   if w < 0.12: swap_remove across all parallel synapse SoA Vecs
   ```
   Un-replayed daytime clutter decays below `0.12` and is removed in constant `O(1)` time via `swap_remove`. Slow-learning `SYN_CTX_INTRA` synapses accumulate gradually across successive SWR bursts and are exempt from early pruning.

### Cortex-Only Recall

Entering Recall silences hippocampal firing and cross-layer conduction, clears transient potentials, and stimulates only cortical start node `64 + start_cell`. Lateral `SYN_CTX_INTRA` weights `>= 0.48` propagate golden (`#fbbf24`) pulses purely across the outer shell and record `recalled_seq`.

## 4. Zero-Dependency WebGL2 Pipeline

`web/webgl_renderer.js` runs directly on WebGL2 (GLSL ES 3.00) with zero framework dependencies:

1. **Offscreen Scene Pass** (`RGBA16F` when `EXT_color_buffer_float` is available and FBO-complete, graceful fallback to `RGBA8`):
   - Concentric geodesic wireframe guides (`R = 1.15`, `R = 2.35`).
   - Dynamic synapse `gl.LINES` buffer (additive blending, depth write off).
   - Instanced subdivision-2 icosphere neurons (`128` instances, Fresnel rim + HDR spike flash).
   - Instanced camera-facing billboard pulses (additive radial Gaussian + hot core).
2. **Half-Resolution Bloom Pass A**: Bright-pass luminance extraction (`smoothstep(0.18, 0.95, lum)`) + 9-tap horizontal Gaussian blur.
3. **Half-Resolution Bloom Pass B**: 9-tap vertical Gaussian blur.
4. **Composite Pass**: Combines `scene + bloom * strength` with ACES filmic tone mapping and subtle vignette over `#07090f`.
