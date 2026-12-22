"""Загрузка фиксированных публичных ресурсов с проверкой SHA-256."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]

@dataclass(frozen=True)
class Asset:
    path: Path
    url: str
    digest: str
    size_limit: int

MODEL = Asset(
    ROOT / "models/bee.tflite",
    "https://raw.githubusercontent.com/Gratheon/entrance-observer/9a2f8dbf1a1bef1326df8f989f88a79330d623ba/best_float32.tflite",
    "730f9731526442bf9259c9f30c6cfefd44db91ae620e1055cde4a2a03c730a8e",
    20_000_000,
)
DEMO = Asset(
    ROOT / "data/demo.mp4",
    "https://gratheon.com/assets/research/img/videos-at-entrance-example.mp4",
    "d5d1f0ddc1b14e933aabe795b562a83894cdaba4f34ff7c1f05d00667eec3e55",
    30_000_000,
)

def checksum(path: Path) -> str:
    """Хешируем поток, не загружая весь файл в память."""
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def ensure_asset(asset: Asset) -> Path:
    """Загружаем только известный ресурс; повреждённые файлы не используем."""
    if asset.path.is_file():
        if checksum(asset.path) != asset.digest:
            raise ValueError(f"Контрольная сумма {asset.path.name} не совпадает. Удалите файл и загрузите заново.")
        return asset.path
    asset.path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        req = Request(asset.url, headers={"User-Agent": "BeeWatch-Educational/1.0"})
        with urlopen(req, timeout=30) as response, NamedTemporaryFile(
            dir=asset.path.parent, delete=False
        ) as out:
            temporary = Path(out.name)
            size = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > asset.size_limit:
                    raise ValueError("Размер загружаемого ресурса превышает лимит.")
                out.write(chunk)
        if checksum(temporary) != asset.digest:
            raise ValueError("SHA-256 скачанного ресурса не совпадает.")
        temporary.replace(asset.path)
        return asset.path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

if __name__ == "__main__":
    for asset in (MODEL, DEMO):
        print(ensure_asset(asset))
