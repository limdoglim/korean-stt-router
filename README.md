# Korean STT Router

**[한국어 실험 결과](https://limdoglim.github.io/korean-stt-router/?lang=ko) · [Interactive results in English](https://limdoglim.github.io/korean-stt-router/?lang=en)**

Compare latency, memory, false transcripts and review-only corrections across five Korean speech recognition setups. Switch languages at the top of the page or read the [full report in English](RESULTS.en.md).

한국어 짧은 음성에서 **언제 두 번째 전사 모델을 부를 가치가 있는지** 실험한 Python CLI입니다. Apple Silicon의 MLX에서 동작하며, 모델을 사용자가 준비한 로컬 폴더에서 읽습니다.

합성 음원 100개에서 **Cohere + VAD**는 비음성 20개를 모두 걸러내고 100개를 평균 9.17초에 처리했습니다. **선택 전사**는 16.53초가 걸렸습니다. 주 출력은 같았지만, 보조 후보에서만 수량과 단위 2건, 이름 3건이 맞았습니다. 검토자가 후보를 비교할 때 얻는 이득과 비용을 [실험 결과](RESULTS.md)에 정리했습니다.

## 동작 방식

1. 음성 활동 감지기(VAD)가 클립 전체를 검사합니다. 통과한 음원은 시작과 끝을 잘라내지 않습니다.
2. Cohere가 먼저 받아씁니다. 빈 결과나 수량·인명 위험에는 Whisper, 영어가 예상되는 구간에는 TeamUNIVA를 추가로 부릅니다. 두 조건이 겹치면 Whisper가 우선입니다.
3. 모델은 최대 두 번 호출합니다. 원래 전사문이 있으면 그대로 두고 다른 후보와 검토 사유를 기록합니다. 첫 응답이 비고 Whisper가 글자를 냈을 때만 검토용 초안을 채웁니다.
4. 숫자 부호, 소수점, 단위가 달라질 수 있어 후보의 원문을 비교합니다. 영문 표기는 사람이 확인하도록 표시합니다.

## 실행

Python 3.12와 MLX를 사용할 수 있는 환경에서 작업하세요. 모델, 오디오, 전사 원문은 배포하지 않습니다. 각 모델의 이용 조건을 확인하고 필요한 파일을 별도로 준비하세요.

| 하위 폴더 | 실험에 사용한 형식 |
|---|---|
| `weights/cohere` | `mlx-community/cohere-transcribe-2.0-8bit` |
| `weights/whisper` | Whisper large-v3-turbo, MLX FP16, `weights.safetensors` |
| `weights/team` | `yeowon/qwen3_asr_1.7b_ko-MLX-4bit`, 그룹 크기 64 |

각 폴더에는 설정과 토크나이저 등 해당 모델을 불러오는 데 필요한 파일도 포함하세요. `cohere_vad` 모드는 Cohere만 필요합니다.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

직접 준비한 16 kHz 모노 WAV를 사용합니다. 클립당 최대 29초입니다. 입력 JSON은 신뢰할 수 있는 로컬 파일만 사용하세요. 상대 경로는 현재 작업 폴더를 기준으로 읽습니다.

```json
[
  {"file": "clips/basic.wav"},
  {"file": "clips/order.wav", "quantity": true, "name": true},
  {"file": "clips/mixed.wav", "mixed": true}
]
```

예시를 `jobs.json`으로 저장하고 파일명을 실제 음원에 맞춥니다.

```sh
python transcribe.py jobs.json --weights weights --mode cohere_vad > fast.jsonl
python transcribe.py jobs.json --weights weights --mode select > review.jsonl
```

모드는 `whisper`, `whisper_vad`, `cohere`, `cohere_vad`, `select`입니다. 라우팅 힌트는 `name`, `quantity`, `mixed` 세 가지 불리언만 허용합니다. 정답 문장을 넣으면 해당 행을 거부합니다. 특히 고유명사나 ‘이번’과 ‘2번’처럼 맥락이 필요한 구간에는 힌트를 지정하세요.

출력은 한 행에 JSON 하나입니다. `text`는 초안, `candidates`는 모델별 결과, `calls`는 호출 순서, `reasons`와 `review`는 호출과 검토 사유입니다. `errors`가 비어 있는지도 확인하세요. 파일 경로 오류나 추론 오류가 발생하면 다음 행을 처리하고 종료 코드 1을 반환합니다. 가중치 누락이나 시작 실패는 실행 전에 중단합니다. 기본 응답 대기는 모델당 12초이며 `--timeout`으로 조절할 수 있습니다.

## 검증과 범위

- 모델 없이 인공 신호로 실행하는 테스트 11개를 포함합니다. NumPy와 SoundFile만으로 테스트할 수 있습니다.
- 공개판은 실험용 구현에서 모델 경로와 실행 환경 의존성을 분리했습니다. 기존 1,000건을 재생해 주 출력, 호출 순서, 검토 여부를 대조했고, 실제 모델로 정상 8건과 의도한 입력 오류 2건을 확인했습니다.
- [집계 CSV](results.csv)는 합성 자료에 대한 탐색 결과입니다. 같은 입력으로 다시 측정하려면 자체 평가 자료가 필요합니다. 실행 중 생긴 음성이나 전사 기록은 저장소에 추가하지 마세요.
