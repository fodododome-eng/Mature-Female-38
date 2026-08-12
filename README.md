# Natural Female Formant V2 — MicUp CLAP

V2 is the next DSP prototype for MicUp, based on the previous working package.

## Target
- Mature Female ~38
- Soft / warm character
- Pitch control independent from formant-envelope control
- Spectral-envelope manipulation rather than simple pitch-shift only
- Low-resonance reduction
- Clear speech / conservative processing
- Low latency (1024 FFT / 512 hop)
- CLAP parameters exposed to the host for live control

## Parameters
- **Pitch:** -6 to +6 semitones, default +2.5
- **Formant:** 1.00x to 1.35x, default 1.20x
- **Low Resonance Cut:** 0 to 12 dB, default 3 dB
- **Warmth:** 0–100%, default 55%
- **Presence:** 0–100%, default 15%
- **Mix:** 0–100%, default 100%

The DSP remains a lightweight phase-vocoder/spectral-envelope approximation. It is **not AI voice conversion** and should not be represented as a real neural female voice model.

## Build
The GitHub Actions workflow is unchanged in principle: Android NDK 26.3, arm64-v8a, Release build, then package `natural_female.clap`.

The CLAP parameter extension is implemented so the host can expose and automate the controls.
