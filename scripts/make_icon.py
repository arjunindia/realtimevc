"""Build portable/ErinaRTChat.ico from the idle orb in docs/screenshots/01-idle.png."""
import pathlib

from PIL import Image

SRC = pathlib.Path("docs/screenshots/01-idle.png")
DST = pathlib.Path("portable/ErinaRTChat.ico")


def main() -> None:
    img = Image.open(SRC).convert("RGB")
    w, h = img.size
    cx, cy = int(w * 0.5), int(h * 0.445)  # orb center in the idle screenshot
    box = int(w * 0.17)
    crop = img.crop((cx - box // 2, cy - box // 2, cx + box // 2, cy + box // 2))
    crop = crop.resize((256, 256), Image.LANCZOS)
    DST.parent.mkdir(parents=True, exist_ok=True)
    crop.save(DST, format="ICO", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print(f"wrote {DST} from {SRC} ({w}x{h}, crop {box}px)")


if __name__ == "__main__":
    main()
