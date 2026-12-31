# pgvector HNSW × PDX

HNSW 이웃의 8비트 저장 배치, 미방문 이웃 수에 따른 SIMD 전환, 행 번호 직접 참조를 비교합니다.

- `python3 scripts/verify.py`로 포트폴리오 수치를 재계산합니다. Python 표준 라이브러리만 사용합니다.
- 새 실험은 AVX-512 VNNI를 지원하는 Linux x86-64에서 일반 계정으로 실행합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash run.sh smoke
```

[실험별 실행 방법과 환경](EXPERIMENTS.md) · [pgvector 변경 코드](kernels/) · [측정 기록](results/)
