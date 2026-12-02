from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = {"sentence", "sentiment", "topic"}


def load_split(split_name):
    split_dir = RAW_DIR / split_name
    parquet_files = sorted(split_dir.rglob("*.parquet"))

    if not parquet_files:
        raise FileNotFoundError(
            f"Không tìm thấy file Parquet trong {split_dir}"
        )

    frames = []
    for path in parquet_files:
        part = pd.read_parquet(path)

        missing_columns = REQUIRED_COLUMNS - set(part.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name} thiếu các cột: {sorted(missing_columns)}"
            )

        part = part[["sentence", "sentiment", "topic"]].copy()
        part["source_file"] = path.name
        part["source_row"] = range(len(part))
        frames.append(part)

    return pd.concat(frames, ignore_index=True)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest_parts = []
    results = {}

    for split_name in SPLITS:
        df = load_split(split_name)

        if df[["sentence", "sentiment", "topic"]].isna().any().any():
            missing = df[["sentence", "sentiment", "topic"]].isna().sum()
            raise ValueError(
                f"Split {split_name} có giá trị thiếu:\n{missing[missing > 0]}"
            )

        # Chỉ chuẩn hóa khoảng trắng; không xóa dấu hoặc từ trong câu.
        df["sentence"] = (
            df["sentence"]
            .astype(str)
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        blank_count = df["sentence"].eq("").sum()
        if blank_count:
            raise ValueError(
                f"Split {split_name} có {blank_count} câu rỗng sau khi làm sạch."
            )

        # Giữ mã nhãn gốc, chỉ chuyển sang số nguyên để dễ dùng khi huấn luyện.
        for label_column in ("sentiment", "topic"):
            df[label_column] = pd.to_numeric(
                df[label_column], errors="raise"
            ).astype("int64")

        # Tách câu và hai nhãn. Không xóa các câu trùng.
        X = df[["sentence"]].copy()
        y = df[["sentiment", "topic"]].copy()

        X.to_csv(PROCESSED_DIR / f"X_{split_name}.csv", index=False)
        y.to_csv(PROCESSED_DIR / f"y_{split_name}.csv", index=False)

        df["split"] = split_name
        manifest_parts.append(
            df[["split", "source_file", "source_row", "sentiment", "topic"]]
        )
        results[split_name] = df

        # Đếm câu trùng có nhiều nhãn cảm xúc để kiểm tra, không tự sửa nhãn.
        sentiment_labels_per_sentence = (
            df.groupby("sentence")["sentiment"].nunique()
        )
        conflict_count = (sentiment_labels_per_sentence > 1).sum()

        print(
            f"{split_name}: {len(df):,} dòng | "
            f"câu rỗng: {blank_count} | "
            f"câu trùng có nhiều nhãn cảm xúc: {conflict_count}"
        )
        print("  Mã sentiment:", sorted(df["sentiment"].unique()))
        print("  Mã topic:", sorted(df["topic"].unique()))

    manifest = pd.concat(manifest_parts, ignore_index=True)
    manifest.to_csv(OUTPUT_DIR / "split.csv", index=False)

    print("\nSố dòng theo split:")
    print(manifest["split"].value_counts().reindex(SPLITS))

    print("\nPhân bố sentiment theo split:")
    print(pd.crosstab(manifest["split"], manifest["sentiment"]).reindex(SPLITS))

    print("\nPhân bố topic theo split:")
    print(pd.crosstab(manifest["split"], manifest["topic"]).reindex(SPLITS))

    print(f"\nDữ liệu đã lưu tại: {PROCESSED_DIR}")
    print(f"Manifest split đã lưu tại: {OUTPUT_DIR / 'split.csv'}")


if __name__ == "__main__":
    main()