# Korean speech recognition on short clips

[Interactive charts](https://limdoglim.github.io/korean-stt-router/?lang=en) · [한국어](RESULTS.md) · [Aggregate data](results.csv)

## Findings

Cohere with voice activity detection (VAD) processed 100 clips in 9.17 seconds. Selective routing took 16.53 seconds and produced the same primary transcripts. A reviewer could find two extra correct quantities with their units and three extra correct names in the secondary candidates.

Both Whisper and Cohere stopped producing text on the 20 non-speech clips once VAD was enabled. A second model was unnecessary for this improvement.

## 1. Single-model pilot

The first set contained 96 synthetic clips, with 16 each for ordinary speech, short utterances, Korean-English speech, quantities with names, expressive speech and non-speech. Each configuration ran three times without an external VAD. Each column below is a count out of 16. The transliteration column accepts either the English spelling or a specified Korean rendering.

| Model | Short exact | English spelling | With transliteration | Value + unit | Name | Non-speech false positives ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Whisper large-v3-turbo FP16 | 11 | 4 | 13 | 16 | 12 | 16 |
| Cohere Transcribe 2 8-bit | 12 | 3 | 12 | 12 | 9 | 1 |
| TeamUNIVA Korean Qwen3-ASR 4-bit | 12 | 1 | 14 | 15 | 10 | 15 |
| Qwen3-ASR 1.7B base 8-bit | 11 | 1 | 14 | 9 | 7 | 16 |
| Gemma 4 12B direct audio NVFP4 | 0 | 4 | 6 | 1 | 0 | 16 |

In this Gemma setup, 86 of 288 requests reached the output limit. Repeated strings and explanations made this route unsuitable for transcription. This observation is specific to the tested configuration.

## 2. Follow-up on new clips

Four different synthetic voices read new scripts. The 100 clips consisted of 20 each for ordinary speech, short utterances, Korean-English speech, names with quantities, and non-speech. The last group included four examples each of silence, white noise, low-frequency hum, tones and impacts. The total duration was about 196 seconds. Short clips lasted 0.29–0.83 seconds.

All systems received the same mono 16 kHz WAV inputs. The router received boolean flags for expected names, quantities or English on the corresponding groups. Reference text was never sent to the models. This tests routing with known risk categories. It does not measure automatic detection of proper names.

Scores are counts out of 20. Value and unit must both match. Names and English words are checked within each sentence. English scoring ignores case, spaces and hyphens between words. Short clips require a complete match after removing spaces and punctuation. None of the systems returned empty text on a short utterance.

| System | Value + unit | Name | Short exact | English spelling | Non-speech false positives ↓ |
|---|---:|---:|---:|---:|---:|
| Whisper | 10 | 9 | 9 | 3 | 20 |
| Whisper + VAD | 10 | 9 | 9 | 3 | 0 |
| Cohere | 11 | 9 | 11 | 7 | 3 |
| Cohere + VAD | 11 | 9 | 11 | 7 | 0 |
| Selective routing | 11 | 9 | 11 | 7 | 0 |

Selective routing matched the primary output of Cohere + VAD on all 200 runs. For each 100 clips it consulted Whisper 21 times and TeamUNIVA 21 times. No extra English spellings were correct in secondary responses alone. Secondary hits were excluded from the main scores. For names, each of Whisper and selective routing got three clips right that the other missed.

## 3. Time and memory

Each configuration ran twice after five warm-up inputs on Apple Silicon. Accuracy uses the first pass. Timing includes both passes, from reading each WAV through detection, process communication, inference and the routing decision. Model loading and output writes were excluded. Memory is the maximum combined physical footprint of the parent and model processes sampled immediately after requests.

| System | p50 ms | p95 ms | Speech p50 ms | Seconds per 100 | Observed GiB |
|---|---:|---:|---:|---:|---:|
| Whisper | 234.7 | 245.3 | 237.6 | 23.42 | 2.73 |
| Whisper + VAD | 234.7 | 247.2 | 237.8 | 18.91 | 2.73 |
| Cohere | 108.1 | 156.0 | 111.6 | 10.74 | 3.22 |
| Cohere + VAD | 106.4 | 163.0 | 114.0 | 9.17 | 3.21 |
| Selective routing | 121.6 | 388.2 | 197.9 | 16.53 | 7.33 |

Selective routing took about 29% less total time than Whisper alone and 80% more than Cohere + VAD. The second model increased tail latency. Since 20% of clips contained no speech, the speech-only median is useful when comparing systems for other workloads.

## 4. Corrections and limitations

- The initial scorer mistook a Korean grammatical particle for a numeral, rejecting 9 of 20 reference answers. The original quantity scores were 9 for Whisper and 8 for selective routing. We fixed the scorer, rechecked the original outputs, added tests for signs, decimals and units, then ran the same inputs again. The tables use the corrected scores.
- The pilot required no reduction in correct quantities or names, no increase in empty short answers, no execution errors and at most one extra call per clip. It also required at least 20% lower median latency or five fewer non-speech errors than Whisper alone. The corrected results met those criteria. The small, reused sample does not establish statistical non-inferiority.
- English segments were synthesized separately and joined to Korean speech. References are the synthesis scripts. Natural code-switching, long meetings and quiet speech under music remain untested.
- The public CLI includes a refinement to Korean number detection. Timing predates that refinement. Audio and individual transcripts are excluded, so these aggregate data alone cannot reproduce the exact measurements.
