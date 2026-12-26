# Why AI Needs to Sleep: Hippocampus Replay & Synaptic Pruning Sandbox

No hardcoded animations: 10x memory replay and synaptic pruning emerge live from a < 50 KB Rust/WASM spiking neural network in your browser.

> **Live Demo:** `https://<your-username>.github.io/why-ai-needs-to-sleep/` *(enable GitHub Pages on `main` to publish)*

## What You Can Explore

Drag a path across the `8x8` spatial maze to encode a daytime experience into the inner **Hippocampus** shell, then switch to **Deep Sleep**. Watch spontaneous 10x-speed **Sharp-Wave Ripples (SWRs)** sweep forward (cyan) and backward (magenta) across the inner sphere, fire violet cross-layer projections into the outer **Neocortex**, slowly build golden long-term pathways, and prune away crimson daytime noise synapses in real time.

Then tap **Recall** to silence the hippocampus completely and stimulate only the neocortical start node — verifying whether the outer shell truly consolidated the memory.

### Neuroscience vs. Machine Learning Mode

Click the top-right **`🧠 Neuroscience ⇄ 🤖 Machine Learning`** toggle at any moment to swap all labels without resetting the simulation:

| Neuroscience View | Machine Learning View |
| :--- | :--- |
| Hippocampus (RAM) | Experience Replay Buffer |
| Neocortex (SSD) | Slow-Weight Backbone |
| 10x Sleep Replay (SWR) | Offline Knowledge Distillation |
| Synaptic Pruning (SHY) | L2 Weight Decay & Pruning |
| All-Nighter Overload | Catastrophic Forgetting |

### One-Click Experiments

- **Normal Learn -> Sleep**: Draws a clean 8-cell path in Wake, then enters Deep Sleep to demonstrate emergent forward/reverse SWR replay, cortical consolidation, and noise pruning.
- **All-Nighter Crash**: Rapidly draws 4 overlapping paths with heavy daytime clutter and no sleep, illustrating hub interference (`All-Nighter Overload` / `Catastrophic Forgetting`).
- **Fragmented Sleep**: Learns a clean path and sleeps with **Noise Disruption ON**, truncating active pulses mid-flight and suppressing cortical consolidation.
- **9:16 Shorts Mode**: Centers the UI inside a vertical 9:16 safe-zone frame for clean screen recordings and mobile clips.

## Quick Start

### Prerequisites

- Rust stable + `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`)
- `wasm-pack` (`cargo install wasm-pack` or download the prebuilt binary)
- Any local static HTTP server (such as Python 3)

### Build & Run Locally

```bash
git clone https://github.com/<your-username>/why-ai-needs-to-sleep.git
cd why-ai-needs-to-sleep
wasm-pack build --target web --release --out-dir web/pkg
rm -f web/pkg/.gitignore
python3 -m http.server 8080 --directory web
```

Then open `http://localhost:8080` in a WebGL2-capable browser.

### Run Unit Tests

```bash
cargo test
```

The test suite verifies:
1. Double-shell Fibonacci sphere radii and non-null zero-copy SoA pointer exports.
2. Daytime STDP writing of hippocampal pathways + empty pre-sleep cortical recall.
3. Emergent Deep Sleep forward and reverse SWR replay + exact 6-node cortex-only recall after silencing the hippocampus.
4. SHY global downscaling and `O(1)` `swap_remove` pruning of daytime noise synapses.
5. Suppression of cortical consolidation when Noise Disruption is enabled.

## Architecture Summary

- **Simulation Core (`src/lib.rs`)**: Zero-dependency (beyond `wasm-bindgen`) Rust SNN using a **Struct-of-Arrays (SoA)** layout. Exposes raw `*const f32` / `*const u8` pointers into WASM linear memory so JS reads flat `Float32Array` views with zero per-frame JSON serialization or GC pressure.
- **Renderer (`web/webgl_renderer.js`)**: Zero-dependency WebGL2 pipeline with instanced icosphere neurons, dynamic `gl.LINES` synapses, instanced radial-Gaussian pulse billboards, and a two-pass half-resolution additive Bloom shader (`RGBA16F` with `RGBA8` fallback).
- **HUD (`web/index.html`, `web/style.css`, `web/app.js`)**: Glassmorphism UI, interactive `8x8` maze canvas with Bresenham stroke interpolation and live replay heatmap, real-time simulated LFP trace (`6 Hz` Theta in Wake, `150–250 Hz` SWR spindles in Sleep), and responsive mobile / 9:16 layouts.

See [ARCHITECTURE.md](ARCHITECTURE.md) for buffer layouts, LIF/STDP/SHY equations, and shader pipeline details.

## Known Limits

This repository is an **educational computational sandbox**, not a clinical, biophysical, or production ML training framework:

- **Simplified single-compartment neurons**: Uses point Leaky Integrate-and-Fire units without dendritic compartments, ion-channel kinetics, or stochastic synaptic vesicle release.
- **Omitted neuromodulators & sleep stages**: Mode switches abstract away acetylcholine (ACh), norepinephrine (NE), and serotonin (5-HT) dynamics and do not separate NREM stages (N1/N2/N3) from REM sleep.
- **Abstracted two-shell anatomy**: Models 64 inner and 64 outer nodes rather than real hippocampal subfields (DG -> CA3 -> CA1 -> Subiculum), entorhinal loops, thalamus, or cortical laminar columns.
- **Simulated LFP trace**: The waveform sparkline is synthesized from live mode phase oscillators, population spike rate, and active SWR power rather than solving a 3D extracellular Poisson volume-conductor field.
- **Single-threaded browser loop**: Runs on the main thread alongside WebGL2; scaling to tens of thousands of neurons would require Web Workers or WebGPU compute shaders.

## License

Released under the [MIT License](LICENSE).
