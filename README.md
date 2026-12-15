# BVE Terrain Builder

철도 선형 좌표와 SRTM 30m DEM으로 구간(세그먼트)별 지형·트랙·사면 메쉬를 만들고
BVE용 CSV/OBJ, Shapefile, freeobj 스크립트를 출력하는 도구입니다.

## 실행

```bash
pip install -r requirements.txt
python main.py
```

GUI에서 다음 파일을 지정합니다.

| 항목 | 형식 |
|---|---|
| 좌표 파일 (필수) | 한 줄에 `x,y,z` 또는 `sta,x,y,z` (EPSG:5186, 25m 간격) |
| 구조물 파일 (필수) | 엑셀, `교량`/`터널` 시트에 `이름, 시작측점, 끝측점, 연장` (헤더 없음) |
| 선로 정보 (선택) | BVE 배선 스크립트 (`,;선로명` 블록 + `.rail` 명령) |

세그먼트 번호를 비우면 전체 구간을 처리합니다.

## 경로 설정

경로는 `config.py`에 모여 있으며 환경변수로 바꿀 수 있습니다.

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `BVE_OUTPUT_DIR` | `C:/temp` | 결과 루트 (`obj/`, `csv/`, `DEM/`, `shp/`, 로그) |
| `BVE_DEM_DIR` | `D:\도면\DEM\stm30m` | SRTM 타일(`n37_e127_1arc_v3.tif` 형식) 폴더 |

텍스처(`Grass2.bmp`, `Polished.jpg`, `segment_N.png`)는 `obj/` 폴더에 둡니다.
출력 폴더는 없으면 만들고, 기존 파일은 지우지 않습니다.

## 테스트

```bash
pip install pytest
python -m pytest tests
```

- `tests/test_pipeline_smoke.py`: 임의로 만든 DEM·좌표·구조물·배선 파일로 전체 파이프라인을 실행합니다.
- `tests/test_gui_smoke.py`: 실제 GUI를 띄워 버튼, 옵션 창, km 표시, 작업 스레드, 로그 창을 확인합니다.
  Windows에서는 그대로 실행됩니다. 화면이 없는 리눅스(CI 등)에서는 tkinter(`python3-tk`)를 설치하고
  가상 디스플레이로 실행합니다. 디스플레이나 tkinter가 없으면 GUI 테스트는 자동으로 건너뜁니다.

  ```bash
  xvfb-run -a python -m pytest tests
  ```
