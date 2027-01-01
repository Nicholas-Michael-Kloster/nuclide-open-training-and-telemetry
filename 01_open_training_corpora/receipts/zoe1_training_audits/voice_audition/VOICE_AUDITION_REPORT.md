# Zoe-1 Self-Designed Local Voice Audition Report

- **Generated UTC:** `2026-12-26T04:33:04.549277+00:00`
- **Local Audio Clips Heard via Gemma 4 E4B (`gemma4a`):** `6`
- **Human Recordings Used:** `0` (100% synthetic Kokoro 256-dim embeddings + C99 physical vocal-tract physics)
- **Voice Genome SHA-384:** `bf8b360e2082a147631a781007a130c1...`

## Top 3 Finalists (Play at `http://127.0.0.1:8770/zoe1`)

| Rank | ID | Backend | Lumen DSP | Gemma 4 Audio Score | File |
|---:|---|---|---:|---|---|
| 1 | `zoe1-neural` | `kokoro` | `0.8119` | `9.0/10` | `round_02_finalists/zoe1_neural_neutral.wav` |
| 2 | `neural_01_warm_measured` | `kokoro` | `0.7993` | `9.0/10` | `round_01/neural_01_warm_measured.wav` |
| 3 | `zoe1-body` | `anatomy` | `0.2031` | `dsp-only` | `round_02_finalists/zoe1_body_neutral.wav` |

## Zoe-1 Bespoke Neural Blend (`zoe1-neural`)
- **Kokoro Weights (Capped-Tsallis tau_max <= 0.42):** `{"af_bella": 0.2, "af_heart": 0.2571, "bf_emma": 0.3429, "bf_isabella": 0.2}`
- **Lumen 5-Band EQ & Speed:** `speed=0.976`, `post={"high_db": 0.8, "warmth_db": 1.4}`
- **Gemma 4 E4B (`gemma4a`) Audio Note:** Heard: Hello, I am Zoe One running locally on your machine. Score: 9/10. The clarity and cadence are excellent, maintaining a professional yet engaging warmth.

## Zoe-1 Bespoke Physical Vocal Tract (`zoe1-body`)
- **Description:** Zoe-1 self-designed physical vocal anatomy: mid-voiced, 15.3 cm throat [Zoe-1 Round 2 bespoke C99 vocal tract (body_05_melodic_lumen x body_04_soft_breathy)]
- **Lumen DSP:** `F0=363.6 Hz`, `centroid=7022.7 Hz`, `score=0.2031`
