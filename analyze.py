"""CLI: воспроизводимый анализ без графического интерфейса."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
from beewatch.assets import MODEL, DEMO, ensure_asset
from beewatch.detector import BeeDetector
from beewatch.media import load_image, video_samples, analyze_samples
from beewatch.analytics import activity_report

def main():
    parser = argparse.ArgumentParser(description="Анализ фото или видео BeeWatch.")
    parser.add_argument("--input", type=Path, help="Путь к фото/видео. Без параметра — Gratheon demo.")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--confidence", type=float, default=.35)
    parser.add_argument("--period", type=float, default=1.)
    args = parser.parse_args()
    source = args.input if args.input else ensure_asset(DEMO)
    detector = BeeDetector(ensure_asset(MODEL))
    image = source.suffix.lower() in {".jpg", ".jpeg", ".png"}
    samples = [(0., load_image(source.read_bytes()))] if image else video_samples(source, args.period)
    start = perf_counter()
    records, previews = analyze_samples(samples, detector, args.confidence)
    df = activity_report(records)
    elapsed = perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output / "activity.csv", index=False)
    for i, (_, frame) in enumerate(previews, 1):
        cv2.imwrite(str(args.output / f"preview_{i}.jpg"), frame)
    print(f"Кадров: {len(df)}, среднее: {df.bee_count.mean():.2f}, "
          f"мин/макс: {df.bee_count.min()}/{df.bee_count.max()}, "
          f"сигналов: {df.low_activity.sum()}, время: {elapsed:.2f} с")
    print(f"Результаты: {args.output.resolve()}")

if __name__ == "__main__":
    main()
