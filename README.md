# BVE Terrain Builder

철도 선형 좌표와 SRTM 30m DEM으로 구간(세그먼트)별 지형·트랙·사면 메쉬를 만들고
BVE용 CSV/OBJ, Shapefile, freeobj 스크립트를 출력하는 도구입니다.

## 실행

Python 3.11 이상과 Git이 필요합니다. 코리더 계산 라이브러리 [MyAlignment](https://github.com/navya099/MyAlignment)를 GitHub에서 설치합니다.

```bash
pip install -r requirements.txt
python main.py
```

GUI에서 다음 파일을 지정합니다.

| 항목 | 형식 |
|---|---|
| 좌표 파일 (필수) | BVEParser `bve_alignment.txt` (권장), 또는 한 줄에 `x,y,z` / `sta,x,y,z` (EPSG:5186, 25m 간격) |
| 구조물 파일 (필수) | 엑셀, `교량`/`터널` 시트에 `이름, 시작측점, 끝측점, 연장` (헤더 없음) |
| 선로 정보 (선택) | BVEParser `rail_info.txt` |

`rail_info.txt`(`측점, 선로번호, x, y, z, visible, drawn`)는 선로 좌표가 이미 계산되어 있어 그대로 사용합니다.
- 선로번호별로, 그려지는(visible=1, drawn=1) 연속 블록과 그 끝점을 하나의 트랙(`선로37`, 끊겼다 이어지면 `선로2-1`, `선로2-2`)으로 만듭니다.
- 전 구간이 자선이나 다른 선로와 0.5 m 이내로 겹치는 선로(통신·장식용 레일 등)는 노반을 만들지 않습니다.
- OpenBVE 배선 스크립트(`,;` 블록, `.rail` 명령)는 읽지 않습니다. OpenBVE와 같이 선로는 번호로만 구분합니다.

세그먼트 번호를 비우면 전체 구간을 처리합니다.

## 경로 설정

경로는 `config.py`에 모여 있으며 환경변수로 바꿀 수 있습니다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `BVE_OUTPUT_DIR` | `C:/temp` | 결과 루트 (`obj/`, `csv/`, `DEM/`, `shp/`, 로그) |
| `BVE_DEM_DIR` | `D:\도면\DEM\stm30m` | SRTM 타일(`n37_e127_1arc_v3.tif` 형식) 폴더 |

텍스처(`Grass2.bmp`, `Polished.jpg`, `segment_N.png`)는 `obj/` 폴더에 둡니다.
출력 폴더는 없으면 만들고, 기존 파일은 지우지 않습니다.

## 처리 규칙과 설정값

| 설정 (`config.py`) | 기본값 | 설명 |
|---|---|---|
| `DEFAULT_ELEVATION_OFFSET` | 100 | DEM 표고에 더하는 값(m). 옵션 창의 "지형 표고 보정"으로 바꿀 수 있습니다. 토공 구간의 선로와 지반 높이 차이가 이 값과 30 m 넘게 다르면 경고합니다. |
| `MAX_TRACK_STATION_GAP_M` | 100 | 한 세그먼트 안에서 측점 간격이 이보다 크면 트랙을 끊어 `이름 #1`, `이름 #2`로 따로 만듭니다(노선이 세그먼트 밖으로 나갔다 들어오는 경우). |
| `CORRIDOR_TIN_RADIUS_M` | 200 | 사면 계산 때 측점마다 넘기는 지형 TIN 반경(m). 가장 넓은 사면보다 커야 합니다. |
| `SLOPE_TRACK_LEVEL_TOL_M` | 2 | 사면이 높이 차이가 이 값 이하인 옆 트랙 위로 지나가면, 옆 트랙 가장자리까지만 수평으로 이어 줍니다. |

- 트랙과 사면은 MyAlignment 코리더로 만듭니다. 선로마다 선형(25 m 점)과 종단을 만들고, 구조물 목록으로 토공·교량·터널 구간을 나눕니다.
  - 토공: 노반 + 지형 TIN과 만나는 점까지의 사면(`ParametricSlope`). 교량·터널: 노반만.
  - 구간 경계는 구조물 측점에 정확히 맞춰지므로, 구조물 사이의 짧은 토공(예: 25 m)에도 사면이 생깁니다.
  - 사면 끝이 지형 메쉬 밖이면 가장 가까운 정상 사면의 오프셋을 씁니다.
- 필요한 SRTM 타일이 없으면 빠진 파일 이름을 알려줍니다. 타일의 빈 값(-32767)은 주변 값으로 보간합니다.
- 시각화(PyVista)를 켜면 세그먼트마다 창이 열립니다. 창은 GUI 메인 스레드에서 열리며, 작업은 그동안 계속 진행됩니다.

## 테스트

```bash
pip install pytest
python -m pytest tests
```

- `tests/test_pipeline_smoke.py`: 임의로 만든 DEM·좌표·구조물·rail_info 파일로 전체 파이프라인을 실행합니다.
- `tests/test_gui_smoke.py`: 실제 GUI를 띄워 버튼, 옵션 창, km 표시, 작업 스레드, 로그 창을 확인합니다.
  Windows에서는 그대로 실행됩니다. 화면이 없는 리눅스(CI 등)에서는 tkinter(`python3-tk`)를 설치하고
  가상 디스플레이로 실행합니다. 디스플레이나 tkinter가 없으면 GUI 테스트는 자동으로 건너뜁니다.

  ```bash
  xvfb-run -a python -m pytest tests
  ```
