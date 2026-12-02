from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_DIR = PROJECT_DIR / "outputs"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


def find_csv(filename):
    matches = list(RAW_DIR.rglob(filename))

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Mong đợi đúng một file {filename} trong {RAW_DIR}, "
            f"nhưng tìm thấy {len(matches)}."
        )

    return matches[0]


def load_bike_data(filename):
    path = find_csv(filename)
    df = pd.read_csv(path)
    df.columns = [column.strip().lower() for column in df.columns]

    required = {"dteday", "cnt"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{filename} thiếu cột bắt buộc: {sorted(missing)}")

    df["dteday"] = pd.to_datetime(df["dteday"], errors="raise")
    df["source_file"] = filename
    df["source_row"] = np.arange(len(df))

    if "hr" in df.columns:
        df["timestamp"] = (
            df["dteday"] + pd.to_timedelta(df["hr"], unit="h")
        )
        df = df.sort_values("timestamp").reset_index(drop=True)

        if df["timestamp"].duplicated().any():
            raise ValueError(f"{filename} có timestamp bị trùng.")
    else:
        df = df.sort_values("dteday").reset_index(drop=True)

        if df["dteday"].duplicated().any():
            raise ValueError(f"{filename} có ngày bị trùng.")

    return df


def assign_split_dates(dates):
    """Tạo mốc chia theo ngày để day.csv và hour.csv dùng chung."""
    unique_dates = pd.DatetimeIndex(sorted(pd.Series(dates).unique()))
    n_dates = len(unique_dates)

    n_train = int(np.floor(n_dates * TRAIN_RATIO))
    n_train_validation = int(
        np.floor(n_dates * (TRAIN_RATIO + VALIDATION_RATIO))
    )

    train_end = unique_dates[n_train - 1]
    validation_end = unique_dates[n_train_validation - 1]

    return train_end, validation_end


def add_calendar_features(df):
    result = df.copy()
    result["calendar_year"] = result["dteday"].dt.year
    result["calendar_month"] = result["dteday"].dt.month
    result["day_of_week"] = result["dteday"].dt.dayofweek
    result["day_of_year"] = result["dteday"].dt.dayofyear

    if "hr" in result.columns:
        result["hour"] = result["hr"]

    return result


def process_table(df, dataset_name, train_end, validation_end):
    result = add_calendar_features(df)

    result["split"] = np.select(
        [
            result["dteday"] <= train_end,
            result["dteday"] <= validation_end,
        ],
        ["train", "validation"],
        default="test",
    )

    if result["cnt"].isna().any():
        raise ValueError(f"{dataset_name} có target cnt bị thiếu.")

    # Loại các cột không được dùng làm đầu vào.
    # casual + registered = cnt nên giữ chúng sẽ làm lộ target.
    excluded = {
        "cnt",
        "casual",
        "registered",
        "instant",
        "dteday",
        "timestamp",
        "source_file",
        "source_row",
        "split",
    }
    feature_columns = [
        column for column in result.columns if column not in excluded
    ]

    if result[feature_columns].isna().any().any():
        missing_counts = result[feature_columns].isna().sum()
        raise ValueError(
            f"{dataset_name} có giá trị thiếu ở các biến đầu vào:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    manifest_rows = []

    for split_name in ("train", "validation", "test"):
        subset = result[result["split"] == split_name].copy()

        X = subset[feature_columns]
        y = subset[["cnt"]]

        X.to_csv(
            PROCESSED_DIR / f"X_{dataset_name}_{split_name}.csv",
            index=False,
        )
        y.to_csv(
            PROCESSED_DIR / f"y_{dataset_name}_{split_name}.csv",
            index=False,
        )

        manifest_columns = [
            "source_file",
            "source_row",
            "dteday",
            "split",
        ]
        if "timestamp" in subset.columns:
            manifest_columns.insert(2, "timestamp")

        manifest_rows.append(subset[manifest_columns])

    manifest = pd.concat(manifest_rows, ignore_index=True)
    return manifest, feature_columns


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    day_df = load_bike_data("day.csv")
    hour_df = load_bike_data("hour.csv")

    # Dùng lịch ngày của day.csv làm chuẩn để hai bảng chia cùng mốc.
    train_end, validation_end = assign_split_dates(day_df["dteday"])

    print(f"Mốc cuối train: {train_end.date()}")
    print(f"Mốc cuối validation: {validation_end.date()}")

    day_manifest, day_features = process_table(
        day_df, "day", train_end, validation_end
    )
    hour_manifest, hour_features = process_table(
        hour_df, "hour", train_end, validation_end
    )

    manifest = pd.concat(
        [day_manifest, hour_manifest],
        ignore_index=True,
    )
    manifest.to_csv(OUTPUT_DIR / "split.csv", index=False)

    # Tạo danh sách timestamp thiếu trong khoảng thời gian quan sát.
    expected_hours = pd.date_range(
        start=hour_df["timestamp"].min(),
        end=hour_df["timestamp"].max(),
        freq="h",
    )
    observed_hours = pd.DatetimeIndex(hour_df["timestamp"])
    missing_hours = expected_hours.difference(observed_hours)

    pd.DataFrame({"missing_timestamp": missing_hours}).to_csv(
        OUTPUT_DIR / "missing_hourly_timestamps.csv",
        index=False,
    )

    print("\nSố dòng day.csv theo split:")
    print(day_manifest["split"].value_counts().reindex(
        ["train", "validation", "test"], fill_value=0
    ))

    print("\nSố dòng hour.csv theo split:")
    print(hour_manifest["split"].value_counts().reindex(
        ["train", "validation", "test"], fill_value=0
    ))

    print(f"\nSố mốc giờ bị thiếu: {len(missing_hours)}")
    print(f"Số đặc trưng day: {len(day_features)}")
    print(f"Số đặc trưng hour: {len(hour_features)}")
    print(f"\nDữ liệu đã lưu tại: {PROCESSED_DIR}")
    print(f"Manifest split: {OUTPUT_DIR / 'split.csv'}")
    print(
        "Danh sách mốc giờ thiếu: "
        f"{OUTPUT_DIR / 'missing_hourly_timestamps.csv'}"
    )


if __name__ == "__main__":
    main()