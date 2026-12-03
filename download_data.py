"""Download the UCI Concrete Compressive Strength dataset.

The official UCI archive is tried first. A CSV mirror is used only as a fallback.
The dataset is saved locally under data/.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "Concrete_Data.csv"
XLS_PATH = DATA_DIR / "Concrete_Data.xls"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
CSV_MIRROR_URL = (
    "https://raw.githubusercontent.com/HansenHan/ML_UCI_Concrete_Compressive_Strength/"
    "main/Concrete_Data.csv"
)


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; StudentMLProject/1.0)"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_dataset() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if CSV_PATH.exists() or XLS_PATH.exists():
        existing = CSV_PATH if CSV_PATH.exists() else XLS_PATH
        print(f"[안내] 이미 데이터 파일이 있습니다: {existing.relative_to(ROOT)}")
        return existing

    errors: list[str] = []

    # 1) Official UCI archive
    try:
        print("[1/2] 공식 UCI 데이터셋 다운로드 시도...")
        content = _download_bytes(UCI_ZIP_URL)
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            xls_name = next(
                (name for name in archive.namelist() if name.lower().endswith("concrete_data.xls")),
                None,
            )
            if xls_name is None:
                raise FileNotFoundError("압축파일 안에서 Concrete_Data.xls를 찾지 못했습니다.")
            XLS_PATH.write_bytes(archive.read(xls_name))
        print(f"[완료] 공식 UCI 파일 저장: {XLS_PATH.relative_to(ROOT)}")
        return XLS_PATH
    except Exception as exc:  # network / archive errors: try mirror
        errors.append(f"공식 UCI 다운로드 실패: {exc}")

    # 2) CSV mirror fallback (same public UCI dataset)
    try:
        print("[2/2] 공개 CSV 미러 다운로드 시도...")
        content = _download_bytes(CSV_MIRROR_URL)
        CSV_PATH.write_bytes(content)
        # Validate the download before returning it.
        frame = pd.read_csv(CSV_PATH)
        if len(frame) != 1030 or frame.shape[1] != 9:
            CSV_PATH.unlink(missing_ok=True)
            raise ValueError(
                f"예상한 데이터 크기(1030행, 9열)와 다릅니다: {frame.shape}"
            )
        print(f"[완료] CSV 파일 저장: {CSV_PATH.relative_to(ROOT)}")
        return CSV_PATH
    except Exception as exc:
        errors.append(f"CSV 미러 다운로드 실패: {exc}")

    detail = "\n".join(f"- {item}" for item in errors)
    raise RuntimeError(
        "데이터셋을 자동으로 다운로드하지 못했습니다.\n"
        "인터넷 연결을 확인하거나 README.md의 수동 다운로드 방법을 따라 주세요.\n"
        f"{detail}"
    )


if __name__ == "__main__":
    path = download_dataset()
    print(f"사용할 파일: {path}")
