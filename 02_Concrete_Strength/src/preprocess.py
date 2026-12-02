from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15


def find_dataset():
    """Tìm file dữ liệu trong data/raw, kể cả khi file nằm trong thư mục con."""
    supported_extensions = {".csv", ".xlsx", ".xls"}
    files = [
        path
        for path in RAW_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
    ]

    if not files:
        raise FileNotFoundError(
            f"Không tìm thấy CSV/Excel trong {RAW_DIR}. "
            "Hãy đặt bộ Concrete Strength vào thư mục data/raw."
        )

    if len(files) > 1:
        names = "\n".join(f"- {path}" for path in files)
        raise ValueError(
            "Tìm thấy nhiều file dữ liệu. Hãy chỉ để một file dataset trong "
            f"data/raw hoặc chỉnh hàm find_dataset():\n{names}"
        )

    return files[0]


def read_dataset(path):
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)

    raise ValueError(f"Định dạng file chưa hỗ trợ: {suffix}")


def find_target_column(columns):
    """Nhận diện cột cường độ chịu nén từ tên cột của bộ Concrete Strength."""
    matches = [
        column
        for column in columns
        if "compressive strength" in str(column).lower()
    ]

    if len(matches) != 1:
        raise ValueError(
            "Không xác định duy nhất được cột target. "
            f"Các cột hiện có: {list(columns)}"
        )

    return matches[0]


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data_path = find_dataset()
    df = read_dataset(data_path)
    df.columns = [str(column).strip() for column in df.columns]

    target_column = find_target_column(df.columns)
    feature_columns = [column for column in df.columns if column != target_column]

    if len(feature_columns) != 8:
        raise ValueError(
            f"Mong đợi 8 biến đầu vào, nhưng tìm thấy {len(feature_columns)}: "
            f"{feature_columns}"
        )

    # Chuyển dữ liệu sang dạng số; lỗi chuyển đổi sẽ được báo rõ.
    for column in feature_columns + [target_column]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[feature_columns + [target_column]].isna().any().any():
        missing = df[feature_columns + [target_column]].isna().sum()
        raise ValueError(
            "Có giá trị thiếu hoặc ô không chuyển được sang số:\n"
            f"{missing[missing > 0]}"
        )

    if not np.isfinite(df[feature_columns + [target_column]].to_numpy()).all():
        raise ValueError("Dữ liệu có giá trị vô hạn; cần kiểm tra dataset.")

    X = df[feature_columns].reset_index(drop=True)
    y = df[target_column].reset_index(drop=True)

    # Các hàng có cùng 8 đầu vào được xem là một nhóm.
    # Chúng sẽ luôn nằm trong cùng một split, kể cả khi target khác nhau.
    groups = pd.MultiIndex.from_frame(X).factorize()[0]

    # Tách test trước; tỉ lệ xấp xỉ 15%.
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_val_idx, test_idx = next(
        first_split.split(X, y, groups=groups)
    )

    # Tách validation từ phần còn lại để đạt xấp xỉ 70/15/15 toàn bộ dữ liệu.
    validation_fraction_of_remaining = VALIDATION_SIZE / (1 - TEST_SIZE)
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction_of_remaining,
        random_state=RANDOM_STATE,
    )
    train_relative_idx, validation_relative_idx = next(
        second_split.split(
            X.iloc[train_val_idx],
            y.iloc[train_val_idx],
            groups=groups[train_val_idx],
        )
    )

    train_idx = train_val_idx[train_relative_idx]
    validation_idx = train_val_idx[validation_relative_idx]

    split_indices = {
        "train": train_idx,
        "validation": validation_idx,
        "test": test_idx,
    }

    # Chuẩn hóa chỉ dành cho các mô hình nhạy với thang đo.
    # Scaler chỉ được fit trên train.
    scaler = StandardScaler()
    scaler.fit(X.iloc[train_idx])

    manifest_parts = []

    for split_name, indices in split_indices.items():
        X_split = X.iloc[indices].reset_index(drop=True)
        y_split = y.iloc[indices].reset_index(drop=True)

        # Lưu dữ liệu chưa chuẩn hóa để dùng với mô hình cây và dễ diễn giải.
        X_split.to_csv(
            PROCESSED_DIR / f"X_{split_name}.csv",
            index=False,
        )
        y_split.to_frame(name=target_column).to_csv(
            PROCESSED_DIR / f"y_{split_name}.csv",
            index=False,
        )

        # Lưu thêm phiên bản chuẩn hóa cho Linear Regression, SVR, KNN...
        X_scaled = scaler.transform(X.iloc[indices])
        pd.DataFrame(X_scaled, columns=feature_columns).to_csv(
            PROCESSED_DIR / f"X_{split_name}_scaled.csv",
            index=False,
        )

        manifest_parts.append(
            pd.DataFrame({
                "row_index": indices,
                "feature_group": groups[indices],
                "split": split_name,
            })
        )

    joblib.dump(scaler, PROCESSED_DIR / "scaler.joblib")

    manifest = pd.concat(manifest_parts, ignore_index=True)
    manifest.to_csv(OUTPUT_DIR / "split.csv", index=False)

    # Kiểm tra tự động: một nhóm đầu vào không được xuất hiện ở nhiều split.
    group_split_counts = manifest.groupby("feature_group")["split"].nunique()
    if (group_split_counts > 1).any():
        raise RuntimeError("Phát hiện nhóm đầu vào bị chia qua nhiều split.")

    print(f"Dataset: {data_path.name}")
    print(f"Kích thước: {df.shape}")
    print(f"Target: {target_column}")
    print(f"Số biến đầu vào: {len(feature_columns)}")
    print(f"Số nhóm đầu vào khác nhau: {len(np.unique(groups))}")
    print(f"Số dòng trùng hoàn toàn: {df.duplicated().sum()}")
    print("\nSố hồ sơ theo tập:")
    print(manifest["split"].value_counts())

    print("\nThống kê target theo tập:")
    for split_name, indices in split_indices.items():
        print(
            f"{split_name}: "
            f"mean={y.iloc[indices].mean():.2f}, "
            f"median={y.iloc[indices].median():.2f}, "
            f"min={y.iloc[indices].min():.2f}, "
            f"max={y.iloc[indices].max():.2f}"
        )

    print(f"\nDữ liệu đã lưu tại: {PROCESSED_DIR}")
    print(f"Manifest chia tập đã lưu tại: {OUTPUT_DIR / 'split.csv'}")


if __name__ == "__main__":
    main()