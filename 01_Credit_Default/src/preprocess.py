from pathlib import Path
import re

import joblib
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler


# preprocess.py nằm trong <project>/src/
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Đổi tên file tại đây nếu tên file trong data/raw khác.
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "default of credit card clients.xls"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

TARGET = "default_payment_next_month"
ID_COL = "id"

CATEGORICAL_COLS = [
    "sex",
    "education",
    "marriage",
    "pay_0",
    "pay_2",
    "pay_3",
    "pay_4",
    "pay_5",
    "pay_6",
]


def normalize_column_name(name: str) -> str:
    """Chuẩn hóa tên cột về chữ thường và dấu gạch dưới."""
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def to_dataframe(matrix, index, columns):
    """Đổi đầu ra của transformer thành DataFrame để lưu CSV."""
    if sparse.issparse(matrix):
        return pd.DataFrame.sparse.from_spmatrix(
            matrix,
            index=index,
            columns=columns,
        )

    return pd.DataFrame(matrix, index=index, columns=columns)


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu tại:\n{DATA_PATH}\n"
            "Hãy sửa DATA_PATH cho đúng tên file trong data/raw/."
        )

    # header=1 khớp với cách đọc đã dùng trong EDA của project.
    df = pd.read_excel(DATA_PATH, header=1)
    df.columns = [normalize_column_name(col) for col in df.columns]

    required_cols = {ID_COL, TARGET, *CATEGORICAL_COLS}
    missing_cols = required_cols - set(df.columns)

    if missing_cols:
        raise ValueError(
            f"Thiếu các cột bắt buộc: {sorted(missing_cols)}\n"
            f"Các cột đang đọc được: {df.columns.tolist()}\n"
            "Kiểm tra tên file hoặc dòng tiêu đề Excel."
        )

    # Dừng để rà soát nếu file đầu vào khác với kết quả EDA đã xác nhận.
    missing_cells = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    duplicate_ids = int(df[ID_COL].duplicated().sum())

    if missing_cells:
        raise ValueError(
            f"Phát hiện {missing_cells} ô thiếu. "
            "Rà soát dữ liệu trước khi tiếp tục."
        )

    if duplicate_rows:
        raise ValueError(
            f"Phát hiện {duplicate_rows} dòng trùng hoàn toàn. "
            "Rà soát trước khi chia tập; không tự động xóa."
        )

    if duplicate_ids:
        raise ValueError(
            f"Phát hiện {duplicate_ids} ID trùng. "
            "Rà soát trước khi chia tập."
        )

    target_values = set(df[TARGET].unique())
    if not target_values.issubset({0, 1}):
        raise ValueError(
            f"Target cần có nhãn 0/1, hiện có: {sorted(target_values)}"
        )

    # ID chỉ dùng để truy vết, không đưa vào đặc trưng.
    feature_cols = [
        col for col in df.columns
        if col not in {ID_COL, TARGET}
    ]

    missing_categories = set(CATEGORICAL_COLS) - set(feature_cols)
    if missing_categories:
        raise ValueError(
            f"Không tìm thấy biến phân loại: {sorted(missing_categories)}"
        )

    numeric_cols = [
        col for col in feature_cols
        if col not in CATEGORICAL_COLS
    ]

    X = df[feature_cols]
    y = df[TARGET]

    # Chia phân tầng 70/15/15 để giữ tỷ lệ target giữa các tập.
    train_df, temporary_df = train_test_split(
        df,
        test_size=0.30,
        random_state=42,
        stratify=y,
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=0.50,
        random_state=42,
        stratify=temporary_df[TARGET],
    )

    X_train = train_df[feature_cols]
    y_train = train_df[TARGET]

    X_validation = validation_df[feature_cols]
    y_validation = validation_df[TARGET]

    X_test = test_df[feature_cols]
    y_test = test_df[TARGET]

    # Biến mã được one-hot encode.
    # Biến số dùng RobustScaler để giảm ảnh hưởng của các giá trị rất lớn;
    # giá trị gốc không bị xóa hoặc cắt bỏ.
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", RobustScaler(), numeric_cols),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )

    # Chỉ fit transformer trên train; validation/test chỉ được transform.
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_validation_transformed = preprocessor.transform(X_validation)
    X_test_transformed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    X_train_out = to_dataframe(
        X_train_transformed, train_df.index, feature_names
    )
    X_validation_out = to_dataframe(
        X_validation_transformed, validation_df.index, feature_names
    )
    X_test_out = to_dataframe(
        X_test_transformed, test_df.index, feature_names
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Lưu đặc trưng đã xử lý và target thành các file riêng.
    X_train_out.to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    X_validation_out.to_csv(PROCESSED_DIR / "X_validation.csv", index=False)
    X_test_out.to_csv(PROCESSED_DIR / "X_test.csv", index=False)

    y_train.to_frame(TARGET).to_csv(
        PROCESSED_DIR / "y_train.csv", index=False
    )
    y_validation.to_frame(TARGET).to_csv(
        PROCESSED_DIR / "y_validation.csv", index=False
    )
    y_test.to_frame(TARGET).to_csv(
        PROCESSED_DIR / "y_test.csv", index=False
    )

    # Lưu transformer để train.py dùng lại đúng encoder/scaler đã fit trên train.
    joblib.dump(preprocessor, PROCESSED_DIR / "preprocessor.joblib")

    # Manifest giữ ID để truy vết; ID không nằm trong đặc trưng mô hình.
    split_by_index = pd.Series(index=df.index, dtype="object")
    split_by_index.loc[train_df.index] = "train"
    split_by_index.loc[validation_df.index] = "validation"
    split_by_index.loc[test_df.index] = "test"

    split_manifest = pd.DataFrame({
        "row_index": df.index,
        ID_COL: df[ID_COL],
        TARGET: df[TARGET],
        "split": split_by_index,
    })

    split_manifest.to_csv(OUTPUTS_DIR / "split.csv", index=False)

    print("Tiền xử lý hoàn tất.")
    print(f"Số biến số: {len(numeric_cols)}")
    print(f"Số biến phân loại: {len(CATEGORICAL_COLS)}")
    print(f"Số đặc trưng sau mã hóa: {len(feature_names)}")

    print("\nSố hồ sơ theo tập:")
    print(split_manifest["split"].value_counts())

    print("\nPhân bố target theo tập:")
    print(pd.crosstab(split_manifest["split"], split_manifest[TARGET]))

    print(f"\nDữ liệu xử lý được lưu tại: {PROCESSED_DIR}")
    print(f"Manifest split được lưu tại: {OUTPUTS_DIR / 'split.csv'}")


if __name__ == "__main__":
    main()