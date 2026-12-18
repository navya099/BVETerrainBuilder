# CLAUDE.md — BVE 지형 빌더 작업 메모

이 파일은 세션이 끊기거나 요약돼도 유지해야 할 사항을 적어 둡니다. 사용자에게는 **한국어로** 답합니다.

## 관련 저장소

| 저장소 | 용도 |
| --- | --- |
| `navya099/BVETerrainBuilder` (이 저장소) | OpenBVE 노선용 지형·노반·사면·구조물(교량·갱문·라이닝) 객체 생성 |
| `navya099/bveparser` (BVEParser) | OpenBVE `route.csv` 파서. 이 빌더의 입력 `bve_alignment.txt`, `rail_info.txt` 등을 만듦 |
| `navya099/MyAlignment` | 코리더·사면 계산 라이브러리 (`requirements.txt`에 커밋 고정) |
| `navya099/myopenbveroutes` (**비공개**) | 테스트 노선 모음. 저장소 루트에 노선 폴더가 있음 (예: `호남고속철도`, `수도권고속철도`, `경부고속철도`, `가상노선/충남선` …) |

- 세션에 없으면 `add_repo`로 붙여 clone 합니다.
- **myopenbveroutes의 노선 데이터와 그로부터 만든 산출물(좌표, rail_info, 구조물표, DEM, 출력 결과)은 이 저장소에 절대 커밋하지 않습니다.** 스크래치패드에만 두고, 사용자의 myopenbveroutes 복사본은 수정하지 않습니다.

### BVEParser로 테스트 입력 만들기

```bash
mkdir -p $SCRATCH/bveparser_run && cd $SCRATCH/bveparser_run
echo "/path/to/myopenbveroutes/호남고속철도/route.csv" | python /path/to/bveparser/main_cui.py
```

- 필요 패키지: `chardet`, `tqdm`. 노선이 길면 수십 분 걸립니다.
- 출력은 Windows 경로를 그대로 써서 리눅스에서는 현재 폴더에 `c:\temp\bve_alignment.txt`, `c:\temp\rail_info.txt` 같은 **이름의 파일**로 생깁니다.
- 방향 비교·승강장 저장 크래시와 Form 출력 버그는 bveparser PR #4로 main에 반영됨.
- 구조물표(엑셀 `교량`/`터널` 시트)는 노선 폴더의 `교량.txt`/`터널.txt` 블록 주석(`,;이름`)과 측점으로 뽑아 `StructureWriter`로 저장합니다.

### 검증에 쓰는 노선과 좌표 기준점 (EPSG:5186, 방위각 = 동쪽 0 반시계)

| 노선 | 시점 X | 시점 Y | Z | 방위각 | 비고 |
| --- | --- | --- | --- | --- | --- |
| 호남고속철도 | 229266.2832 | 446967.3307 | 146.08 | 312.2875 | 주 검증 노선. 복선-하선, 중심간격 4.8 m, 트랙 폭 8, 시공기면 경사 -3, 제외 선로 110,200,201 (사면·터널 운반용 레일) |
| 수도권고속철도 | 209190.7259 | 542976.6425 | 105.17 | 297.5641 | 대심도 지하 고속선 (지형 검증에는 부적합) |
| 용문홍천 | (route.csv `.PositionX/Y`) | | 19.55 | | **일반철도 검증 노선**. 청량리~용문 복선(상선 = 선로1, +4.3 m, 0–59.4 km), 용문~홍천 단선(59–92.65 km). BVEParser 출력이 이미 EPSG:5186 좌표(GEO 변환 불필요), 표고 보정 0 |

- 용문홍천 준비: `$Include(폴더\파일)` 백슬래시 경로를 리눅스 BVEParser가 못 찾으므로 노선 폴더를 스크래치에 복사해 `\`→`/`로 바꿔 파싱. 정렬 파일이 노선 끝(92.65 km) 뒤 151 km까지 직선으로 이어져 DEM 타일 검사에 걸리니 92650 이하로 자름. 구조물표: 청량리~덕소·덕소~용문은 `교량/터널.txt`의 `.wall 0`~`.wallend 0` 짝, 용문~홍천은 `구조물.xlsx` + 59057.455. 선로 2–79는 **정거장 선로라 유지**(사용자 확인), 제외는 200·201(사면 운반용)만.
- 횡단 확인 그림은 로컬 좌표가 아니라 **좌표 변환된 geo 정렬 파일**로 그려야 맞습니다.
- DEM: SRTM 1arc 타일 (n36_e126, n36_e127, n37_e127 등).

## 개발 환경 / 규칙

- 테스트: `xvfb-run -a python -m pytest -q tests -p no:cacheprovider` (GUI 테스트에 tkinter 필요). 정적 검사: `pyflakes`.
- 한글 폰트가 없는 환경이면 matplotlib 그림 라벨은 영어로.
- 작업 브랜치에서 커밋·푸시. **PR 생성·병합은 사용자가 요청할 때만** (squash 병합 후 작업 브랜치를 main으로 리셋).
- 커밋·PR에 모델 이름을 쓰지 않습니다. 사용자 개인 정보(이메일 등)를 외부로 보내지 않습니다.

## 좌표·구조 결정 사항

- OpenBVE CSV 객체 좌표: x 오른쪽, y 위, z 진행 방향. 노반 = 레일면 − 0.68 m (`RAIL_TO_FORMATION_M`).
- **복선 구조 = "2번 구조"**: 좌표 파일 = 선로 중심선, 선로0 = 본선(하선), 상대선(상선)은 진행 방향 오른쪽(+). 선로마다 독립 객체.
  - "복선-하선"/"복선-상선"은 rail_info에 상대선이 없는 구간만 가상 상대선을 만듦. 실제 상대선이 같은 쪽으로 벌어지는 구간은 상대선이 있는 것으로 봄(`_covered_by_rail_info`, 수도권 평택 분기에서 가상 선로가 짝을 가로채던 문제).
- **노반 묶음** (`corridor/track_group.py`, PR #18): 옆 선로가 같은 높이(±2 m)이고 간격 ≤ 트랙 폭 + 4 m(`TRACK_GROUP_GAP_M`)이면 선로0 노반을 넓혀 공용 노반 하나로 만들고 사면은 바깥에만. 간격은 측점마다 선로0 법선과 옆 선로의 교점으로 잼(벌어지는 구간 대응). 묶음 밖 구간은 그 선로가 자기 노반·사면을 만듦. 간격·높이 차는 바로 안쪽에 묶인 선로 기준(사슬), 노반 면은 묶인 선로 높이를 지남. 따로 노반을 가진 선로가 100 m 미만으로만 묶이면 묶지 않음(`_MIN_GROUP_RUN_M`, 용문홍천 팔당역: 본선 옆 −2 m 유치선군은 실제로 따로 노반 + 사이 사면 — 사용자 스크린샷 확인). **구내 노반 묶음**(옵션 측점 범위 `yard_ranges`, 비우면 끔, 사용자 요청): 범위 안에서 바로 안쪽 선로와 높이 차 ≤ 0.3 m면 간격 30 m까지 묶음 — 청량리역처럼 승강장으로 간격 12–13 m인 평탄 구내용 (용문홍천 검증 `YARD=0-1500`).
- **구조물 위치 판별** (`structure/placement.py`): xlsx 그대로 / xlsx 보정(기본) / 자동. 기준 기본값: 교량 성토고 10 m, 터널 절토고 20 m, 최대 이동 200 m. 결과는 `structure_adjust.xlsx` / `structure_auto.xlsx`로 내보냄.
- 사면·지형: 사면끼리 겹치면 정리(옆 트랙까지 수평 연결은 서로 마주 보면 번호 작은 트랙만, 엇갈리는 사면·두 갱문 둘레 사면은 만나는 선에서 자름 `trim_slopes_against_slopes`), DEM nodata는 보간, 표고 보정(+100 등)은 옵션.

## 구조물 템플릿

템플릿은 사용자가 OpenBVE에서 쓰던 CSV 객체를 올려 주면 `assets/` 아래에 넣습니다. 고속철도용을 먼저, **일반철도용은 사용자가 요청하면 제공**.

- 템플릿 안의 **지형(사면) 메쉬는 제거** (폭 > 15 m 텍스처 부재 → 로그 "지형(사면) 메쉬 제거"). 사면은 빌더가 만듦.
- **그림자(SHADOWED) 텍스처는 쓰지 않음**: OpenBVE 자체 그림자 지원. 필요하면 모든 부재를 기본 콘크리트 `Polished Concrete New.jpg`로 덮어씀(`csv_object.retexture`, 면 법선 주축 투영).

### 교량 (`structure/bridge.py`)
- 단선 템플릿(`psc_girder_single.csv`) 또는 "고속철도 복선"(`assets/bridge/hsr`, PR #18):
  - 복선교 `hsr_double.csv`(원점 = 왼쪽 선로, 오른쪽 +4.8 m) — 단선교 L·R이 겹치는 간격(< 5.42 m)에서 사용. 간격이 4.8 m와 다르면 x > 2.4 부분을 이동, 선로0이 오른쪽 선로면 반전.
  - 그 밖은 선로마다 단선교 L(`hsr_single_left.csv`)/R(`hsr_single_right.csv`), 상대 선로 없으면 L.
  - 교대: 묶음이면 묶음 폭, 아니면 선로마다(상대 선로도 토공을 교대 뒤 꼭대기 선에서 끝내고 원추형 사면, `partner_tracks`·`abutment_crests(track)`). 상대 선로 탐색은 `make_pairing`(교량·터널 공용).
- "일반철도 복선"(`kind="gen"`): 복선교 `assets/bridge/psc_girder_double.csv`(원점 = 왼쪽 선로, +4.3 m, 텍스처 원본 유지 + `프로젝트 교량배치2.png`), 단선교 L = `psc_girder_single.csv`, R = L 반전. 형식 세트는 `BridgeSpec.variant_paths`/`load_variants`, 간격은 `track_spacing`.

### 터널 (`structure/portal.py`, `structure/tunnel_lining.py`)
- "기본 템플릿": `assets/tunnel/portal_start.csv`/`portal_end.csv`(= start 반전), 내부는 갱문 단면을 늘려 만듦. **이것이 일반철도 단선 갱문·터널**(충남선 테스트에서 쓰던 것, 사용자 확인). 상·하선이 벌어진 터널은 같은 템플릿으로 선로마다 단선(`single_bore` 복사본, 상대 선로 왼쪽이면 반전).
- **터널 세트** (`TUNNEL_SETS`, 옵션 "터널 형식", PR #19): 갱문 1개 + 25 m 라이닝 블록 1개. 종점 갱문 = 시점 갱문 반전. 종류가 여러 개 올 예정이라 세트 목록에 추가하는 방식으로 확장.
  - `hsr_d5` — 경부고속 복선 D=5.0 (`assets/tunnel/hsr_d5`: `portal.csv` 경사형 23.25 m, `lining.csv` NATM). 원점 = 왼쪽 선로, 오른쪽 +5.0 m. 상대 선로가 왼쪽이면 반전, 간격이 다르면 상대 선로 쪽 절반 이동. 라이닝 블록은 끝 단면·땅속 바깥 면 제거.
  - `hsr_d48` — 호남고속 복선 D=4.8 (`assets/tunnel/hsr_d48/lining.csv`). 사용자 판단: 형상이 경부와 거의 같아 **갱문은 경부 것을 재사용**하되, 세트의 `fit`으로 호남 라이닝 안쪽 단면(벽 -4.23/9.03, 아치 8.75, D=4.8)에 맞춰 줄임. 세트 경로는 `"../hsr_d5/…"`처럼 다른 세트 파일을 가리킬 수 있음.
  - `hsr_single` — 고속철도 단선 L/R (`assets/tunnel/hsr_single/lining.csv` = 받은 L. R은 L의 정확한 반전이라 코드로 반전). 갱문이 없어 사용자 제안대로 **라이닝 블록을 1:n(갱구부 사면 기울기) 경사면으로 잘라 갱문을 만듦**(`bevel_portal`, 아치 꼭대기 1 m 돌출, `portal_bevel`). 일반철도 갱문 변형(`fit`)은 단면이 안 맞아 버림. 상대 선로 왼쪽 → R, 그 밖 → L, 넓힘 없음(`single_bore`).
- **상·하선이 벌어진 터널** (`PortalGroup`, `_split_tunnels`): 터널 양 끝에서 같은 상대 선로가 단선 단면 폭보다 멀면(두 단선이 겹치지 않으면) 선로마다 단선 터널. 복선 세트는 `single` 짝 세트(hsr_d5·hsr_d48 → hsr_single) 사용. 상대 선로 빌더는 `track=k`, 역방향 pairing으로 L/R 선택, 그 선로 코리더는 `track_structure_lists`로 힌지·갱문 구간 반영. 라이닝 조각은 끝에 빌더 번호를 붙임. 호남 0–80 km에는 벌어진 터널이 없어 합성 노선 테스트와 수도권고속철도 평택단선(57450–58725, 세그먼트 29·30)으로 검증.
  - 맞붙은 터널 끝(`joined_ends`, 5 m 이내)은 갱문 없이 이어짐 (통복 복선 → 평택단선 단선 두 개). 그 측점에 전이 벽체(`PortalGroup.transition_walls`: 앞·뒤 라이닝 안쪽 단면 차집합을 연직 벽으로, 제약 들로네 삼각분할).
  - `gen_d43` — 일반철도 복선 D=4.3 (`assets/tunnel/gen_d43`: 갱문 10 m + 라이닝, 원점 = 왼쪽 선로). 갱문의 grass 사면 제거, 원본 텍스처(`..._dark.bmp`, `Blacktop Old 02.jpg`)는 받지 않아 기본 콘크리트로 덮어씀. `single` 짝 = `gen_single`.
  - `gen_single` — 일반철도 단선 = 기본 템플릿 갱문을 단선 세트로 (lining·texture 빈 값 → 단면 늘림·원본 텍스처, `single_bore`로 상대 선로 왼쪽이면 갱문·단면 반전).
- `fit` 형식: `(x 원본점, ((변형 후 높이, x 대상점), ...), y 배율)` — `PortalTemplate.fitted`.
- 갱구부 사면: 토피 1 m, 1:1.5, 되메우기 이격 1 m (옵션).

## 남은 일 / 보류

- **지하↔지상 진출입 U-TYPE 구조물** (사용자 요청, 추후): 수도권고속철도 평택 분기 57.45–58.73 km는 실제로 U-TYPE 구조. 지금은 단선 터널+갱문으로 생성됨.
- 일반철도용 교량·터널 템플릿 (요청 시 제공받음).
- 복선→단선 **계단식 확폭** (보류, 사용자에게 선로 개수별 확폭 단면 템플릿 있음): 블록마다 일정 단면 + 경계 단차 벽(`transition_walls` 재사용). 난이도 중하.
- OSM 건물 (사용자가 .osm/.pbf 제공 필요).
- DXF 지형 (보류).
- 측구-수로 연결 (README "보류 사항" 참고).
