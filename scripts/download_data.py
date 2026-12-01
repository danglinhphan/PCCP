"""Download open-licensed FLORES-200 (CC-BY-SA 4.0) directly from Meta public mirror for 6 languages."""
import json
import tarfile
import urllib.request
from pathlib import Path

FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
LANG_MAP = {
    "eng_Latn": "eng_Latn",
    "swe_Latn": "swe_Latn",
    "deu_Latn": "deu_Latn",
    "rus_Cyrl": "rus_Cyrl",
    "tur_Latn": "tur_Latn",
    "cmn_Hans": "zho_Hans",
}


def download_flores(out_dir: str = "data/raw/flores_plus", split: str = "devtest") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tar_path = out_path / "flores200_dataset.tar.gz"
    if not tar_path.exists():
        print(f"Downloading {FLORES_URL}...")
        urllib.request.urlretrieve(FLORES_URL, tar_path)

    with tarfile.open(tar_path, "r:gz") as tar:
        for out_lang, src_lang in LANG_MAP.items():
            member_name = f"./flores200_dataset/{split}/{src_lang}.{split}"
            target = out_path / f"{out_lang}_{split}.jsonl"
            if target.exists():
                print(f"[SKIP] {target} already exists.")
                continue
            member = tar.getmember(member_name)
            f_in = tar.extractfile(member)
            lines = f_in.read().decode("utf-8").splitlines()
            with target.open("w", encoding="utf-8") as f_out:
                for idx, text in enumerate(lines):
                    f_out.write(json.dumps({"id": idx, "text": text.strip()}, ensure_ascii=False) + "\n")
            print(f"[OK] Extracted {len(lines)} sentences -> {target}")


if __name__ == "__main__":
    download_flores()
