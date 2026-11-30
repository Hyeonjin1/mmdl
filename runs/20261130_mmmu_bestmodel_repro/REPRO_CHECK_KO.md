**배포 명령은 19:54:33 KST에 종료 코드 0으로 완료됐다.** CPU의 563→564→568과 기본 NoWait 체크포인트를 재현했다. GPU 답안 전환의 정답 19개 ID, 전환 29건, 생성 143,648토큰, 최종 587/900이 과거와 일치했다. 답안 전환 보류 1건은 오답 판정으로 바뀌었고, 차단 목록 정제는 정답 ID가 같았지만 1,920토큰 더 생성했다.

# 평가자 검증 기록

## 작업공간과 환경

- 평가 대상 `82057cabadfa1c2b47ce6415fb6e4829ba5962e2`은 `origin/main` `cd93611d0ff05fd4e59ddf2a5046722f14afa506`에 포함된다. 검증 checkout은 배포 커밋에 고정했다. Parser v2 작업트리는 fetch한 `seokmin` `8734934b029a01879207052d34ded8ab9a970c70`을 사용했다. 공식 GPU 진입점은 내부 worktree를 실험 기준 커밋 `1c4d7b32ab254d8444b401b06750dfb6e2bfca9e`으로 만들었다.
- RTX 4090, VRAM 24,564 MiB 중 시작 시 가용 23,635 MiB, 드라이버 595.99.02. 기존 GPU 프로세스는 유지했다. 새 Docker 컨테이너에 기존 가상환경과 모델 캐시를 읽기 전용으로 마운트했다.
- Python 3.12.3, PyTorch 2.9.0 CUDA 빌드 12.8, vLLM 0.11.2, Transformers 4.57.1, qwen-vl-utils 0.0.14, Pillow 13.0.0, GCC 13.2.0, nvcc 12.6. Node.js 22.14.0은 검증 폴더에만 내려받았다. `pip check`는 통과했다.
- Student 리비전 `ebb281ec70b05090aa6165b016eac8ec08e71b17`, Judge 리비전 `b968826d9c46dd6066d109eabc6255188de91218`. 모델 파일의 실제 SHA-256을 저장 설정과 대조했다. 고정 대상 40개 ID와 이미지 순서, PNG 41개를 확인했다. GPU 진입점도 이미지 크기와 RGB 해시를 검사했다. 원본 과거 B0 이미지 바이트는 이 검증의 비교 범위에 없다.
- [환경 로그](environment.log) · [모델·입력 검증 로그](input-verification.log) · [GPU 실행 래퍼](run-reference.sh)

## CPU 절차

| 명령 | 종료 코드 | 확인 결과 |
|---|---:|---|
| `node experiments/nowait/verify_baseline_totals.cjs` | 0 | 563 → 564 → 568, 저장 집계상 576 및 587 |
| `python3 code/MMDL-official-vllm/rescore_mc_rules.py --original-judgments results/validation900_cot8192_guard_full_judge/judgments.jsonl --retries results/validation900_mc_rejudge_v1/retries.jsonl --dry-run` | 0 | 563/900, 미해결 81건 중 35개 추출 |
| 같은 재채점의 `--output-dir output/cpu/mixed-replay` 실행 | 0 | 900개 ID와 JSON 필드 값 전부 일치. 파일 바이트는 다름 |
| `python3 -B -m unittest discover -s tests -p test_*.py -v` | 0 | 테스트 69개 통과 |
| `python3 -B replay.py --limit 0 --output-dir results/mc46_replay` | 0 | 900개 판정 파일이 보관본과 바이트 단위 일치 |
| `node ../nowait/reproduce_b0.cjs` | 0 | 과거 B0와 후속 실험 보관 집계 검산 |
| `python3 experiments/nowait/verify_reference.py` | 0 | 생성 40건, 판정 38건, 정답 8건, 보류 2건, 245,360토큰 |

563 → 564는 `validation_Electronics_2`의 주관식 판정 보완이다. 564 → 568의 변경 ID는 `validation_Basic_Medical_Science_17`, `validation_Biology_3`, `validation_Design_27`, `validation_Psychology_21`이다. Parser v2 결과 SHA-256은 `1accd10e79f2465b9ee37962c9878e0dc2c6b630d332df0de2feb299e5cd5fbd`이다.
기본 NoWait 생성과 판정 SHA-256은 각각 `1f762aa8a31b1c2af739cb804cc42e686a1cb7a67c6fc827cd879e1ee8cfea7f`, `0c1216ed02634fe707a69da929d0d69cc17d6ee215763fecca5c253db69c800c`로, 후속 실험에 고정된 두 값과 일치했다.
실행별 정확한 명령, 로그, 종료 코드는 [CPU 로그 폴더](cpu)에 있다. [직접 문항 대조](cpu/direct-comparisons.log) · [Parser v2 재생성 판정](/home/gpu/projects/mmdl-bestmodel-verify/replay/experiments/parser_v2/results/mc46_replay/judgments.jsonl)

## 배포 GPU 명령

```bash
cd /home/gpu/projects/mmdl-bestmodel-verify/team
export MMDL_INPUT=/home/gpu/projects/mmdl-bestmodel-verify/input
export HF_HUB_CACHE=/home/gpu/projects/mmdl-b0.UjOD9U/hf/hub
export MMDL_RUN=/home/gpu/projects/mmdl-bestmodel-verify/output/deployed
bash experiments/nowait/run_gpu.sh reference
```

[실행 로그](deployed.log) · [진행 및 마지막 저장 ID](deployed-progress.jsonl) · [JSONL 독립 재집계](deployed-recount.json) · [재집계 코드](recount.py)

Accounting 22번 smoke 기록

- `SAVED refined_mask validation_Accounting_22 length tokens=8192 switched=False`
- `SAVED answer_switch validation_Accounting_22 stop tokens=4098 switched=True`

### refined_mask

| 지표 | 과거 기록 | 이번 GPU | 차이 |
|---|---:|---:|---:|
| 생성 | 40 | 40 | +0 |
| 판정 | 38 | 38 | +0 |
| 확인 정답 | 8 | 8 | +0 |
| 생성된 항목 중 미판정 | 2 | 2 | +0 |
| 답안 전환 | 0 | 0 | +0 |
| 생성 토큰 | 244,736 | 246,656 | +1,920 |
| 2단계 생성 토큰 | 0 | 0 | +0 |
| 추가 지시문 입력 토큰 | 0 | 0 | +0 |
| 재요청 전체 입력 토큰 | 0 | 0 | +0 |
| 과거 B0 327,680토큰 대비 감소율 | 25.31% | 24.73% | -0.59%p |
| 900문항 환산 점수 | 576/900 | 576/900 | +0건 |

- 마지막 생성 저장 ID `validation_Physics_18`. 마지막 판정 저장 ID `validation_Physics_18`.
- 새 실행의 보류 ID와 사유 validation_Architecture_and_Engineering_26 (ValueError: Invalid option), validation_Materials_9 (ValueError: Invalid option).
- [생성 JSONL](/home/gpu/projects/mmdl-bestmodel-verify/output/deployed/followup/refined_mask/generations.jsonl) · [판정 JSONL](/home/gpu/projects/mmdl-bestmodel-verify/output/deployed/followup/refined_mask/judgments.jsonl)
- 토큰 수가 달라진 문항 1개. 전환 여부가 달라진 문항 없음. 각 문항의 수치는 독립 재집계 JSON에 있다.
- 새로 맞힘 없음.
- 놓침 없음.
- 새 보류 없음.
- 보류 해소 없음.

### answer_switch

| 지표 | 과거 기록 | 이번 GPU | 차이 |
|---|---:|---:|---:|
| 생성 | 40 | 40 | +0 |
| 판정 | 39 | 40 | +1 |
| 확인 정답 | 19 | 19 | +0 |
| 생성된 항목 중 미판정 | 1 | 0 | -1 |
| 답안 전환 | 29 | 29 | +0 |
| 생성 토큰 | 143,648 | 143,648 | +0 |
| 2단계 생성 토큰 | 65 | 65 | +0 |
| 추가 지시문 입력 토큰 | 1,102 | 1,102 | +0 |
| 재요청 전체 입력 토큰 | 156,034 | 156,034 | +0 |
| 과거 B0 327,680토큰 대비 감소율 | 56.16% | 56.16% | +0.00%p |
| 900문항 환산 점수 | 587/900 | 587/900 | +0건 |

- 마지막 생성 저장 ID `validation_Physics_18`. 마지막 판정 저장 ID `validation_Physics_18`.
- 새 실행의 보류 ID와 사유 없음.
- [생성 JSONL](/home/gpu/projects/mmdl-bestmodel-verify/output/deployed/followup/answer_switch/generations.jsonl) · [판정 JSONL](/home/gpu/projects/mmdl-bestmodel-verify/output/deployed/followup/answer_switch/judgments.jsonl)
- 토큰 수가 달라진 문항 0개. 전환 여부가 달라진 문항 없음. 각 문항의 수치는 독립 재집계 JSON에 있다.
- 새로 맞힘 없음.
- 놓침 없음.
- 새 보류 없음.
- 보류 해소 validation_Energy_and_Power_13.

## 관측된 차이

- 차단 목록 정제의 생성 토큰 차이는 `validation_Accounting_22` 한 문항이다. 과거에는 6,272토큰에서 반복 감지로 종료했고, 이번에는 8,192토큰 한도에 도달했다. 양쪽 모두 정답으로 집계되지 않았다.
- 답안 전환의 `validation_Energy_and_Power_13`은 과거 채점 보류였다. 이번에는 선택지 A가 추출돼 오답으로 판정됐다. 양쪽에서 4,096토큰에 전환했고, 후속 출력 9개를 포함해 4,105토큰을 생성했다.
- 두 조건의 마지막 처리 문항은 `validation_Physics_18`이었다. 배포 코드를 수정하지 않았고, 고정 smoke 판정은 실제 GPU 생성에서 통과했다. 정제 마스크의 Judge 보류 2건은 배포 실행기가 기록하고 계속 처리했다.

## 해석과 출처

새 집계는 조건별 JSONL의 고유 ID와 고정 대상 집합을 검사한 뒤 같은 ID로 연결했다. 전환 항목의 생성 토큰 수는 1차 풀이와 2차 답안의 합이다. 추가 입력은 따로 집계했다. 900문항 환산은 Parser v2의 568건에 새 조건의 확인된 정답 수만 더한다. 기본 NoWait의 8건은 중복 가산하지 않는다.
과거 정답 ID는 팀 Git의 집계 수치를 과거 실습컴에 남은 후속 원본 JSONL과 대조해 계산했다. [과거 로컬 JSONL 해시](historical-followup-sha256.log). 배포본이 배치한 기준 커밋의 스트리밍 어댑터와 과거 복원 어댑터의 소스 차이는 [diff](historical-streaming-guard.diff)에 기록했다. 차이가 생성 결과에 미친 영향은 분리 시험하지 않았다.

Git에는 보고서, 독립 재집계, 실행 로그, 코드와 해시를 보존했다. 원본 GPU JSONL은 보고서에 기록된 실습컴 경로에 있다.
