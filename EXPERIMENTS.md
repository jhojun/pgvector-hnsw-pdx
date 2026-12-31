# 실험 재현

## 준비

- Linux x86-64, AVX-512 VNNI, Python 3.10~3.12, GCC/G++ 12, GNU Make, Bison, Flex, curl, tar, gzip, bzip2가 필요합니다. Ubuntu에서는 `build-essential gcc-12 g++-12 bison flex curl bzip2 python3-venv`를 설치하고 README의 가상 환경을 준비합니다.
- 일반 계정으로 공백 없는 경로에서 실행합니다. 첫 실행에 [PostgreSQL 17.12](https://ftp.postgresql.org/pub/source/v17.12/)와 [pgvector 1.0.0](https://github.com/pgvector/pgvector/tree/v1.0.0)을 받아 SHA-256 검증 후 빌드합니다. 실험용 정적 인덱스를 대상으로 하며 시스템 PostgreSQL에는 설치하지 않습니다.
- 다운로드는 `.cache/`, 빌드 결과는 `.build/`, 실행별 측정값은 `runs/`에 남습니다. 각 실행은 `/tmp`에 전용 DB를 만들고 로컬 소켓만 사용합니다. 정상 종료 시 임시 DB를 정리합니다. 원본 세션과 실험 세션은 동일한 그래프를 읽습니다.
- 원래 환경은 Xeon Gold 6330, PostgreSQL 17.12, pgvector 1.0.0입니다. 매번 HNSW를 새로 만들므로 그래프와 QPS는 달라질 수 있습니다. 기존 수치는 저장한 구간별 시간으로 다시 계산할 수 있습니다.

## 명령

| 명령 | 실행 내용 |
|---|---|
| `python3 scripts/verify.py` | 저장한 측정값에서 PPT 수치 재계산 |
| `bash run.sh smoke` | 합성 벡터 4,096개, 질의 200개로 단일 HNSW의 다섯 변경 방식과 원본 비교 |
| `bash run.sh shards` | SIFT1M, GloVe-100, Fashion-MNIST를 각각 4샤드에 나눠 행 배치와 PDX 비교 |
| `bash run.sh worker 1` | 한 워커에서 동적 전환 30조건 측정. 두 번째와 세 번째 워커에는 각각 2, 3을 전달 |
| `bash run.sh big` | BIGANN 1천만 벡터의 단일 HNSW 비교 |
| `bash run.sh single` | BIGANN과 나머지 5종의 단일 HNSW 비교 및 Top-10 검증 |

공개 데이터는 [ANN-Benchmarks](https://ann-benchmarks.com/)와 [Big ANN Benchmarks](https://big-ann-benchmarks.com/)에서 필요한 입력만 받습니다. BIGANN은 첫 1천만 건을 범위 요청으로 가져옵니다. 다운로드 경로와 체크섬은 [datasets.py](scripts/datasets.py)에 있습니다.

작은 환경에서는 `PDX_DATASET=fashion PDX_BUFFERS=1GB PDX_BUILD_WORKERS=0 bash run.sh single`로 한 데이터셋만 테스트합니다. 5종의 이름은 `sift glove fashion news mnist`입니다. `PDX_BUILD_WORKERS=0`은 병렬 인덱스 빌드에 필요한 공유 메모리가 부족할 때 사용합니다. `big`과 전체 `single`은 행·PDX 복제본을 동시에 준비하므로 RAM 160 GiB 이상과 임시 디스크 여유 40 GiB 이상을 권장합니다. 4샤드 전체 비교에는 64 GiB RAM을 권장합니다.

## 2쪽 · 배치와 동적 전환

[4샤드 비교](scripts/shards.py)는 각 데이터셋을 K-means로 분할하고 질의마다 가까운 두 샤드만 검색합니다. 샤드별로 M=16인 HNSW를 사용합니다. 1,400개 질의에서 이웃 수와 결과 일치를 확인하고 별도 5,600개를 14개 구간으로 나눕니다. 각 구간에서 방식 순서를 바꿔 두 번 실행한 뒤 네 샤드의 서버 실행 시간 합으로 속도 변화를 구합니다. 분산 네트워크 시간은 포함하지 않습니다.

[동적 전환](scripts/workers.py)은 각 데이터셋에서 24,000개를 고정 시드로 뽑습니다. 훈련 질의 0~1,999번을 사용해 방문 빈도 상위 5% 정점에 이웃 블록을 저장합니다. 고정 방식은 저장된 블록에서 항상 PDX를 사용합니다. 동적 방식은 미방문 이웃이 M개 이상이면 PDX를 사용하고 나머지는 행 단위로 처리합니다.

원래 측정은 독립적인 Kubernetes 워커 3개에서 각 12 CPU, 16 GiB RAM으로 진행했습니다. 세 번의 실행은 서로 통신하지 않으므로 각 호스트에서 같은 코드를 실행할 수 있습니다. 조건은 워커 3개 × 데이터 5종 × M 3개(8·16·32) × 연결 2개(1·8)입니다. 아래 명령은 한 호스트에서 세 실행을 순차 검증하는 예입니다. 워커별 결과는 실행 후 표시되는 디렉터리의 `paired.csv`입니다.

```bash
bash scripts/three-workers.sh
# 별도 호스트에서 실행한 경우에만 아래처럼 워커별 paired.csv 세 파일의 실제 경로를 지정합니다.
python3 scripts/verify.py worker1/paired.csv worker2/paired.csv worker3/paired.csv
```

조건마다 256건씩 6구간을 양방향으로 실행합니다. 각 구간의 변화율은 100 × (고정 방식 시간 합 ÷ 동적 방식 시간 합 − 1)입니다. 구간별 변화율의 중앙값으로 개선 여부를 판정합니다.

## 3쪽 · 단일 HNSW

[단일 그래프](scripts/single.py)는 M=16, ef_construction=128, L2 Top-10을 사용합니다. 원본 벡터를 유지하며 레벨 0에서만 8비트 보조 벡터로 보수적인 거리 하한을 계산합니다. 현재 상한을 넘는 후보를 제외한 뒤 기존 검색 순서로 원본 거리를 확인합니다.

| 코드 | 보조 구조 |
|---|---|
| stock | 원본 pgvector |
| one | 벡터당 8비트 사본 1개와 이웃 위치 변환표 |
| direct | one에 이웃별 4바이트 행 번호 추가 |
| direct16 | 새 이웃이 16개 이상인 경우에만 행 번호 사용 |
| row | 정점마다 이웃의 8비트 사본을 행으로 복제 |
| pdx | 같은 이웃을 4차원씩 묶어 이웃 방향으로 복제 |

row와 pdx는 모든 정점에 저장하며 새 이웃이 16개 미만이면 one을 사용합니다. 원본을 포함한 6개 방식은 같은 코어를 번갈아 씁니다. 포트폴리오와 같은 요청 구간과 반복 횟수를 사용합니다. 이 실행기는 데이터셋을 순차 측정하며 원래 작은 데이터셋 5종을 함께 측정한 때와 호스트 부하가 달라질 수 있습니다.

- 처리량은 ef_search=100에서 질의 1,400개를 두 번 요청해 계산합니다. BIGANN의 별도 5,600개는 one과 direct만 비교합니다. 각 측정은 준비된 SQL 송신부터 Top-10 결과 해석까지 포함합니다.
- 정확도는 ef_search=100에서 7,000개, 40·200에서 각각 1,400개를 검증합니다. NYTimes의 영벡터를 제외하고 원본과 ID·순위·거리를 대조합니다. 한 질의를 한 변경 방식으로 비교한 결과가 한 건입니다.
- 보조 메모리는 각 방식을 독립적으로 사용할 때 필요한 주요 배열의 합입니다. 원본 DB, HNSW 인덱스, 서버 프로세스 전체 메모리는 제외합니다. GB는 10억 바이트입니다.
