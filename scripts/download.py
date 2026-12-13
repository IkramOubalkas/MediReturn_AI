"""Fetch once. Verify all bytes before publishing any CSV."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import json

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
LOCK = ROOT / "configs/uci296.json"
URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
FILES = {"diabetic_data.csv", "IDS_mapping.csv"}


def download(raw=RAW):
    raw.mkdir(parents=True, exist_ok=True)
    archive = raw / "uci296.zip"
    if archive.exists():
        data = archive.read_bytes()
    else:
        with urlopen(URL, timeout=90) as response:
            data = response.read()
    with ZipFile(io.BytesIO(data)) as z:
        entries = [i for i in z.infolist() if not i.is_dir()]
        if len(entries) != 2 or {Path(i.filename).name for i in entries} != FILES or z.testzip():
            raise ValueError("Archive UCI invalide")
        contents = {Path(i.filename).name: z.read(i) for i in entries}
    contents[archive.name] = data
    hashes = {k: sha256(v).hexdigest() for k, v in contents.items()}
    if LOCK.exists():
        if hashes != json.loads(LOCK.read_text()):
            raise ValueError("SHA256 différent de la référence")
    else:
        LOCK.write_text(json.dumps(hashes, indent=2, sort_keys=True))
    for name, payload in contents.items():
        path = raw / name
        if path.exists():
            if path.read_bytes() != payload:
                raise ValueError(f"Fichier différent conservé : {name}")
        else:
            with path.open("xb") as f:
                f.write(payload)
    return hashes


if __name__ == "__main__":
    print(download())

