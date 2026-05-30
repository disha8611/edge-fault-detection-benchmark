"""
Download all 3 real datasets for Paper 2.
Run this in your terminal: python3 download_datasets.py
"""

import urllib.request
import zipfile
import os
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

def download_file(url, dest):
    if os.path.exists(dest):
        print(f"  [SKIP] {dest} already exists")
        return
    print(f"  Downloading {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"  [OK] Saved to {dest}")

def download_secom():
    print("\n=== SECOM Dataset ===")
    d = os.path.join(DATA_DIR, "secom")
    os.makedirs(d, exist_ok=True)
    download_file(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom.data",
        os.path.join(d, "secom.data")
    )
    download_file(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/secom/secom_labels.data",
        os.path.join(d, "secom_labels.data")
    )

def download_uci_pm():
    print("\n=== UCI Predictive Maintenance (AI4I 2020) ===")
    d = os.path.join(DATA_DIR, "uci_pm")
    os.makedirs(d, exist_ok=True)
    download_file(
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv",
        os.path.join(d, "ai4i2020.csv")
    )

def download_cmapss():
    print("\n=== NASA C-MAPSS ===")
    d = os.path.join(DATA_DIR, "cmapss")
    os.makedirs(d, exist_ok=True)

    zip_path = os.path.join(d, "CMAPSSData.zip")
    if not os.path.exists(os.path.join(d, "train_FD001.txt")):
        download_file(
            "https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip",
            zip_path
        )
        print("  Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            for member in zf.namelist():
                filename = os.path.basename(member)
                if filename and filename.endswith('.txt'):
                    with zf.open(member) as src, open(os.path.join(d, filename), 'wb') as dst:
                        dst.write(src.read())
                        print(f"    Extracted: {filename}")
        os.remove(zip_path)
    else:
        print("  [SKIP] C-MAPSS files already exist")

if __name__ == "__main__":
    print("=" * 50)
    print("Downloading datasets for Paper 2")
    print("=" * 50)

    try:
        download_secom()
    except Exception as e:
        print(f"  [ERROR] SECOM: {e}")
        print("  Manual download: https://archive.ics.uci.edu/dataset/179/secom")

    try:
        download_uci_pm()
    except Exception as e:
        print(f"  [ERROR] UCI PM: {e}")
        print("  Manual download: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset")

    try:
        download_cmapss()
    except Exception as e:
        print(f"  [ERROR] C-MAPSS: {e}")
        print("  Manual: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository")
        print("  Or Kaggle: search 'C-MAPSS' on kaggle.com/datasets")

    print("\n" + "=" * 50)
    print("Checking what we have:")
    for root, dirs, files in os.walk(DATA_DIR):
        for f in sorted(files):
            fp = os.path.join(root, f)
            size_mb = os.path.getsize(fp) / (1024 * 1024)
            print(f"  {os.path.relpath(fp, DATA_DIR):40s} {size_mb:.1f} MB")
    print("=" * 50)
