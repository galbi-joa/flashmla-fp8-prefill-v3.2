# Lachesis로 v8 FP8 sparse-prefill 커널 점검 결과

대상: `csrc/sm100/prefill/sparse/fwd_v32_kernelv8.cu` (CUDA 13.0, `sm_103a`로 PTX 컴파일)

## 현재 상황 요약

- **Lachesis로 커널 전체를 증명하지 못했습니다.** 커널이 쓰는 명령어 중 두 가지를 Lachesis가 이름으로 거부합니다.
  - `tile::gather4` TMA (48곳)
  - `tcgen05.mma.ws` (34곳)
  - Lachesis는 거부한 명령어가 있는 프로그램을 아예 읽지 않으므로 "안전하다"는 판정도 나오지 않습니다.
- `evtchk` 빌드를 마치고(20,702단계) 실행까지 했습니다. 결과는 아래 "evtchk 실행 결과" 절에 있습니다.
- 커널 전체에 대한 증명은 여전히 없습니다. 아래 문제 목록은 PTX를 직접 검토한 결과이고, 그중 일부 패턴을 litmus 테스트로 떼어 내 `evtchk`로 확인했습니다.
- PTX 메모리 모델 기준으로 **경쟁 상태(race) 3건**과 **누락된 펜스 1쌍**을 찾았습니다. 모두 하드웨어에서 실제 오류로 관찰된 적은 없습니다.

## 고쳐야 할 것

### 1. 디퀀트 워프(WG1/2)가 MMA가 읽은 타일을 프록시 펜스 없이 덮어씀 (866–871행 → 940행)

`bar_sv_done`을 기다린 뒤 `tcgen05_after_thread_sync()`만 하고 바로 `k_nope`에 `st.weak.shared`를 씁니다. PTX에서는 MMA(비동기 프록시)가 읽은 메모리를 일반 store로 덮어쓰려면 그 사이에 `fence.proxy.async`가 있어야 하고, 없으면 데이터 레이스입니다. Lachesis에는 실제 Triton 버그(#12339)에서 가져온 똑같은 패턴의 테스트가 있고, 결과는 "bad"입니다. k=0에서 `tcgen05.cp`가 읽은 `q_nope`를 덮어쓰는 부분도 같은 문제입니다.

- 수정: 871행 `tcgen05_after_thread_sync()` 바로 뒤에 `fence_view_async_shared();` 추가

### 2. WG0에도 같은 레이스가 두 군데

- S 버퍼 쓰기(691행 → 697행): `sv_done` 대기 뒤 펜스 없이 씀. k=0에서는 S 버퍼가 `tcgen05.cp`가 읽은 `q_rope`와 겹침.
- 에필로그 `sO` 쓰기(745행 이후): `k_rope`, `raw_nope`와 겹침. 기존 `fence_view_async_shared`는 쓰기 **뒤에** 있어서 이 경우를 막지 못함.
- 수정: 각 대기 직후에 `fence_view_async_shared();` 추가

### 3. RoPE 링을 이전 채움을 다시 확인하지 않고 재충전 (1207–1214행)

`k_rope`는 TMA로 채워지고, MMA만 읽고, `tcgen05.commit`으로 비워집니다. Lachesis가 FlashAttention-4에서 찾은 것과 같은 구조입니다(수정 이름 "E-reacquire"). commit은 MMA의 읽기만 해제할 뿐 이전 TMA 채움을 보장하지 않으므로, 다음 채움이 이전 채움과 경쟁합니다.

- 수정: k ≥ 1일 때 RoPE 워프의 모든 lane이 재충전 전에 `bar_k_rope_ready`를 parity `(k-1)&1`로 기다리도록
- 같은 논리로, WG0와 디퀀트 워프가 Q TMA 버퍼를 (채워진 것을 직접 확인하지 않고) 덮어쓰는 부분도 해당될 수 있습니다. 이건 제 추론이라 확실성은 낮습니다.

### 4. 에필로그 TMEM 해제 주변 tcgen05 펜스 누락 (785–828행)

마지막 `tcgen05.ld`와 대기 후, 배리어 전에 `tcgen05_before_thread_sync()`가 없고, `free` 전에 `tcgen05_after_thread_sync()`가 없습니다. Lachesis가 FlashAttention-4에 똑같이 추가한 펜스입니다. 하드웨어에서 실패한 적은 없고, 이 펜스들은 컴파일하면 사실상 비용이 없습니다.

**비용 주의:** tcgen05 펜스는 무료지만 `fence.proxy.async`는 무료가 아니고, 1번 수정은 타일마다 실행되므로 속도 영향을 측정해 보세요.

## 우선순위 낮음 (버그 아님)

- 출력 TMA store가 블록 종료 전에 commit/wait를 하지 않음. Lachesis의 B300 하드웨어 기록상 이런 store도 정상 완료됨.
- TMEM 할당(596행) 후 `__syncthreads` 전에 `tcgen05.fence::before_thread_sync` 없음.
- 나머지는 Lachesis 모델이 요구하는 형식상 차이일 뿐: `bra.uni`, 반올림 모드가 명시되지 않은 float 연산, `.maxnreg`.

## 확인했고 문제 없는 것

- 모든 mbarrier의 init 카운트, arrive 카운트, phase parity
- named barrier: 좌표 링 96 스레드, CUTLASS 오프셋 적용 후 ID 8–12 (배리어 0과 충돌 없음)
- max 교환용 `p_exchange_buf` 재사용: 각 lane은 자기가 이미 읽은 float4 안의 word만 덮어씀
- 레지스터 예산: 208·128 + 112·256 + 72·128 = 64,512 ≤ 65,536, 각 워프그룹이 한 지점에서 레지스터 변경
- TMA 바이트 카운트(32,768, 8,192), scale 로드 16바이트 정렬(656 = 16·41)

## 수치 오차에 대해

오차 상한을 계산하거나 증명하지는 않았습니다. Lachesis는 완전히 증명한 커널에 대해서만 오차 상한을 냅니다. 현재 테스트는 고정 허용치(상대 3/128, 절대 8e-4)로 레퍼런스와 비교하므로, 테스트 입력에서 일치한다는 것을 보여줄 뿐 상한은 아닙니다. 참고로 디퀀트는 fp8 × fp32 scale을 bf16으로 반올림하므로, scale이 2의 거듭제곱이 아니면(테스트가 그런 scale을 씀) 원소마다 상대 오차가 최대 2⁻⁹ 생길 수 있습니다.

## 파일

- `v8_prod_sm103a.ptx`: 추출한 프로덕션 엔트리 PTX
- `litmus/`: 위 패턴을 옮긴 litmus 테스트 7개 (1·3·4번 문제의 원본/수정본 쌍 + 좌표 링 대조군)

## evtchk 실행 결과

### 커널 PTX 디코드 (`evtchk`에 .ptx를 주면 디코드만 함)

| 입력 | 결과 |
|---|---|
| 원본 커널 PTX | REFUSED: 첫 거부는 `.L2::cache_hint` (FA4도 같은 수정으로 제거, 정확성과 무관) |
| 캐시 힌트 제거, `bra.uni`→`bra`, float 연산 `.rn` 표시 (FA4와 같은 수정) | REFUSED: `tile::gather4` |
| 위 + gather4를 일반 2D tile 로드로 바꿈 (확인용) | REFUSED: `tcgen05.mma.ws` ("tcgen05 unmodeled subfeature") |
| 위 + `.ws`를 일반 `tcgen05.mma`로 바꿈 (확인용) | **DECODED** |

즉 막는 것은 `gather4`와 `.ws` 두 가지뿐입니다. 바꾼 버전은 실제 커널과 다른 계산을 하므로 증명 대상이 아닙니다.

### litmus 테스트 (시간 제한 900초)

| 테스트 | 기대 | 결과 | 해석 |
|---|---|---|---|
| 1번 디퀀트 덮어쓰기 (원본) | bad | **PASS: race** (12초) | 레이스 판정 |
| 1번 디퀀트 덮어쓰기 (수정본) | clean | UNDECIDED: 900초 동안 결함 없음 | 수정과 일치하나 증명은 아님 |
| 3번 RoPE 링 (원본) | bad | **PASS: race** (15초) | 레이스 판정 |
| 3번 RoPE 링 (수정본) | clean | UNDECIDED: 긴 탐색 끝에 race 발견 | **결론 못 냄.** 수정이 부족하거나, 테스트의 다른 부분 때문일 수 있음 |
| 4번 에필로그 dealloc (원본) | unseen | bad [race, invalid] | |
| 4번 에필로그 dealloc (수정본) | clean | UNDECIDED: 원본과 같은 판정 | **이 테스트는 둘을 구분하지 못함 → 결론 없음** |
| 좌표 링 대조군 | clean | **PASS: clean** (전수 탐색 144회) | 이 부분은 깨끗함이 확인됨 |

주의할 점:
- race 판정은 모두 "unchecked"입니다. 탐색기가 찾은 실행을 Lean으로 증명된 검사기가 다시 확인해야 "checked"가 되는데, TMEM alloc/free가 들어간 테스트는 검사기가 확인하지 못합니다.
- 비교 기준으로 Lachesis 자체의 참조 테스트 쌍(Triton 버그)도 돌렸습니다. 결과가 위와 똑같은 양상이었습니다: 버그 버전은 11초 만에 race(unchecked), 수정 버전은 시간 제한에서 UNDECIDED. 따라서 1번은 Lachesis가 자기 참조 버그를 판정하는 것과 같은 수준의 근거입니다.
- 1번의 가장 강한 근거는 여전히 PTX 매뉴얼의 규칙(S:41415–41421)과, 같은 패턴을 "bad"로 기록한 Lachesis 테스트입니다.
