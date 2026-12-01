**전체 실행 완료. 이번 실측 Best Model은 586/900 (65.11%)이다.**

# MMMU Best Model 900문항 처음부터 실행

## 입력과 환경

- 팀 배포 커밋 `82057cabadfa1c2b47ce6415fb6e4829ba5962e2`, Parser v2 커밋 `8734934b029a01879207052d34ded8ab9a970c70`.
- GPU `NVIDIA GeForce RTX 4090, 595.99.02, 24564 MiB, 23635 MiB`. Python 3.12.3, PyTorch CUDA 빌드 12.8. 패키지 {"torch": "2.9.0", "vllm": "0.11.2", "transformers": "4.57.1", "qwen-vl-utils": "0.0.14", "Pillow": "13.0.0"}.
- Student `ebb281ec70b05090aa6165b016eac8ec08e71b17`, Judge `b968826d9c46dd6066d109eabc6255188de91218`.
- B0는 팀 eager 진입점, 요청 seed 3407, temperature 0.7, top-p 0.8, top-k 20, presence 1.5, repetition 1.0, 생성 8,192·컨텍스트 49,152, 기존 CoT 및 반복 감지. 노출된 이미지 픽셀 설정은 1,003,520~4,014,080이다.
- 입력은 고정 MMMU validation 900문항과 RGB PNG 982개. 고정 리비전의 이미지와 아카이브의 문항 메타데이터를 대조했고, Finance 5·6·9의 텍스트 차이를 과거 명세로 복원했다.
- 새 매니페스트 `eed2e5d5327debaa7602eb67dbcd12cf7e68358c62f464a170bd196bcf420697`, 과거 `eed2e5d5327debaa7602eb67dbcd12cf7e68358c62f464a170bd196bcf420697`, 일치 `True`.
- 과거 B0와 Pillow 버전(12.3.0 → 13.0.0), 실행 경로와 일부 패키지 빌드가 다르다. Student·Judge 리비전과 주요 생성·채점 파라미터를 유지했다.

## 실행과 재개

- [GPU B0 실행 스크립트](/home/gpu/projects/mmdl-full900/run-b0.sh) · [후속 단계 실행 스크립트](/home/gpu/projects/mmdl-full900/run-rest.sh) · [실제 명령](/home/gpu/projects/mmdl-full900/output/commands.log) · [사전 점검](/home/gpu/projects/mmdl-full900/output/preflight.json)
- [B0 로그](/home/gpu/projects/mmdl-full900/output/b0.log) · [B0 생성 JSONL](/home/gpu/projects/mmdl-full900/output/b0/predictions.jsonl) · [Judge 판정](/home/gpu/projects/mmdl-full900/output/b0-judge/judgments.jsonl) · [혼합 채점](/home/gpu/projects/mmdl-full900/output/mixed/judgments.jsonl)
- [주관식 보완](/home/gpu/projects/mmdl-full900/output/parser-v2/open_judgments.jsonl) · [Parser v2](/home/gpu/projects/mmdl-full900/output/parser-v2/judgments.jsonl) · [신규 대상](/home/gpu/projects/mmdl-full900/output/parser-v2/targets.json)
- [답안 전환 생성](/home/gpu/projects/mmdl-full900/output/followup/answer_switch/generations.jsonl) · [답안 전환 판정](/home/gpu/projects/mmdl-full900/output/followup/answer_switch/judgments.jsonl) · [최종 900문항](/home/gpu/projects/mmdl-full900/output/final_judgments.jsonl)
- B0 상태 `0 2026-12-01T01:23:07+09:00`; 후속 상태 `0 done 2026-12-01T02:12:18+09:00`. B0 저장 900/900.
- B0는 기존 자체 재개 기능을 사용한다. Judge와 중간 MC retry는 별도 변형에서 입력 계약과 저장 ID 접두사를 검증하며 이어 쓴다. 혼합 채점 단계는 새 Judge와 새 retry를 읽어 기존 terminal rules를 적용한다. retry의 정오 자체는 혼합 점수에 사용하지 않는다.
- 배포 Parser v2의 추출·채점 로직을 재사용했고 고정 81/46 조건 대신 새 판정표의 미추출 수를 전달했다. 주관식 수치 보완의 기존 실행 코드는 고정 Git에 없어, 기록된 최종 답의 수식 계산과 기준 소수 자릿수 ROUND_HALF_UP을 보수적으로 재구성했다. 과거 검증 사례에서는 563→564→568과 동일한 변화 ID를 얻었다. 보완은 새 응답에만 적용한다.
- [재개 Judge diff](/home/gpu/projects/mmdl-full900/output/run_resumable_judge.diff) · [MC retry diff](/home/gpu/projects/mmdl-full900/output/rejudge_resumable.diff) · [답안 전환 어댑터 diff](/home/gpu/projects/mmdl-full900/output/followup_new_targets.diff)

## 전체 900문항 결과

| 단계 | 과거 | 이번 | 정답 차이 |
|---|---:|---:|---:|
| B0 혼합 채점 | 563/900 (62.56%) | 563/900 (62.56%) | +0건 |
| 주관식 보완 | 564/900 (62.67%) | 564/900 (62.67%) | +0건 |
| Parser v2 | 568/900 (63.11%) | 568/900 (63.11%) | +0건 |
| 답안 전환 후 | 587/900 (65.22%) | 586/900 (65.11%) | -1건 |

- 주관식 보완 ID validation_Electronics_2.
- Parser v2 정오 변경 ID validation_Basic_Medical_Science_17 · validation_Biology_3 · validation_Design_27 · validation_Psychology_21.
- 답안 전환에서 확인한 새 정답 ID validation_Architecture_and_Engineering_9 · validation_Architecture_and_Engineering_26 · validation_Electronics_7 · validation_Electronics_14 · validation_Energy_and_Power_8 · validation_Energy_and_Power_9 · validation_Energy_and_Power_12 · validation_Energy_and_Power_13 · validation_Energy_and_Power_17 · validation_Energy_and_Power_22 · validation_Marketing_23 · validation_Materials_5 · validation_Materials_9 · validation_Materials_20 · validation_Materials_22 · validation_Math_16 · validation_Music_25 · validation_Physics_18.
- 답안 전환 채점 보류 ID validation_Architecture_and_Engineering_22.

## 신규 미해결 문항과 토큰

새 B0에서 8,192토큰으로 길이 종료한 객관식 중 Parser v2 뒤에도 미추출인 문항이 대상이다. NoWait 918개 마스크에서 4,096토큰에 도달한 경우만 답안 요청을 추가하며, 추가 생성 상한은 128이다. 새 목록의 첫 두 문항을 smoke에 쓰고, 특정 문항의 전환을 강제하지 않는다.
- N = 40 (과거 40). 새로 대상에 든 ID 없음. 과거에만 대상이었던 ID 없음.
- 대응 생성 40/40. B0 327,680 → 답안 전환 145,512, 감소율 55.59%.
- 발동 32건, 첫 요청 생성 145,317, 답안 생성 195, 재요청 입력 172,072토큰.

최종 점수는 Parser v2 판정표에서 대상 N개만 새 판정으로 교체하고, 전체 900문항을 다시 계산한다. 보류는 정답 분자에 들어가지 않는다.
