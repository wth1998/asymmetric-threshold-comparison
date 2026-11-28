"""Download and check the two public benchmark CSVs used in the analysis."""

import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen


DATASETS = (
    (
        "pavansubhasht/ibm-hr-analytics-attrition-dataset",
        "WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659",
    ),
    (
        "kmldas/hr-attrition-indian-dataset",
        "HR_Attrition_Indian_Dataset.csv",
        "b42e828e6b3f0f850a64cdac27c82c321ace44276d12c6780fefd6a01c3861e8",
    ),
)


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for dataset, name, digest in DATASETS:
        path = directory / name
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for existing input {path}")
        else:
            url = f"https://www.kaggle.com/api/v1/datasets/download/{dataset}?datasetVersionNumber=1"
            request = Request(url, headers={"User-Agent": "asymmetric-threshold-comparison/1.0"})
            with urlopen(request, timeout=90) as response:
                with zipfile.ZipFile(io.BytesIO(response.read())) as archive:
                    content = archive.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected SHA-256 for downloaded input {name}")
            path.write_bytes(content)
        print(f"Verified {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data"
    )
    download(parser.parse_args().data_dir)
