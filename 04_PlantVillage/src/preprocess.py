from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {RAW_DIR}")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        path
        for path in RAW_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_paths:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh trong {RAW_DIR}. "
            "Hãy kiểm tra ảnh đã được đặt trong các thư mục lớp chưa."
        )

    records = []
    invalid_images = []

    for path in image_paths:
        # Tên thư mục chứa ảnh được dùng làm nhãn lớp.
        class_name = path.parent.name

        try:
            # Kiểm tra ảnh có mở được và ghi lại thông tin ảnh.
            with Image.open(path) as image:
                image.verify()

            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode

            records.append({
                "image_path": path.relative_to(PROJECT_DIR).as_posix(),
                "class_name": class_name,
                "width": width,
                "height": height,
                "mode": mode,
            })

        except Exception as error:
            invalid_images.append((path, str(error)))

    if invalid_images:
        print(f"Có {len(invalid_images)} ảnh không đọc được:")
        for path, error in invalid_images[:10]:
            print(f"- {path}: {error}")
        raise ValueError(
            "Dừng chia tập để bạn kiểm tra các ảnh lỗi được liệt kê ở trên."
        )

    df = pd.DataFrame(records)

    class_counts = df["class_name"].value_counts().sort_index()
    number_of_classes = df["class_name"].nunique()

    print(f"Tổng số ảnh đọc được: {len(df):,}")
    print(f"Số lớp: {number_of_classes}")
    print("\nSố ảnh theo lớp:")
    print(class_counts)

    # Chia train và phần còn lại, có phân tầng theo lớp.
    train_df, remaining_df = train_test_split(
        df,
        test_size=TEST_SIZE + VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["class_name"],
    )

    # Tách validation và test từ phần còn lại để đạt gần 70/15/15.
    test_fraction_of_remaining = TEST_SIZE / (TEST_SIZE + VALIDATION_SIZE)

    validation_df, test_df = train_test_split(
        remaining_df,
        test_size=test_fraction_of_remaining,
        random_state=RANDOM_STATE,
        stratify=remaining_df["class_name"],
    )

    train_df = train_df.assign(split="train")
    validation_df = validation_df.assign(split="validation")
    test_df = test_df.assign(split="test")

    manifest = pd.concat(
        [train_df, validation_df, test_df],
        ignore_index=True,
    )

    # Kiểm tra mỗi ảnh chỉ thuộc một split.
    if manifest["image_path"].duplicated().any():
        raise RuntimeError("Có đường dẫn ảnh bị lặp trong manifest.")

    manifest.to_csv(
        PROCESSED_DIR / "image_manifest.csv",
        index=False,
    )
    manifest.to_csv(
        OUTPUT_DIR / "split.csv",
        index=False,
    )

    print("\nSố ảnh theo split:")
    print(manifest["split"].value_counts())

    print("\nSố ảnh theo lớp và split:")
    print(pd.crosstab(manifest["class_name"], manifest["split"]))

    print("\nKích thước ảnh:")
    print(df.groupby(["width", "height"]).size().sort_values(ascending=False))

    print("\nĐịnh dạng màu:")
    print(df["mode"].value_counts())

    print(f"\nManifest đã lưu tại: {PROCESSED_DIR / 'image_manifest.csv'}")
    print(f"Thông tin split đã lưu tại: {OUTPUT_DIR / 'split.csv'}")


if __name__ == "__main__":
    main()