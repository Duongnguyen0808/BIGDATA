import os
from typing import Dict, List, Tuple

from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, slice


def build_spark_session() -> SparkSession:
    spark = (
        SparkSession.builder.appName("CheckPipelineOutputs")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def print_schema_compact(df: DataFrame) -> None:
    for field in df.schema.fields:
        dtype = field.dataType.simpleString()
        print(f"  - {field.name}: {dtype} (nullable={field.nullable})")


def build_preview_df(df: DataFrame) -> DataFrame:
    if "features" not in df.columns:
        return df

    cols = [c for c in df.columns if c != "features"]
    preview_df = df.withColumn(
        "features_preview",
        slice(vector_to_array(col("features")), 1, 8)
    )
    return preview_df.select(*cols, "features_preview")


def print_dataset_info(df: DataFrame, dataset_path: str) -> int:
    print("\n" + "=" * 90)
    print(f"Dataset path: {dataset_path}")
    print("- Schema:")
    print_schema_compact(df)
    row_count = df.count()
    print(f"- Row count: {row_count:,}")
    print("- Top 5 rows (readable preview):")
    preview_df = build_preview_df(df)
    preview_df.show(5, truncate=60, vertical=True)
    return row_count


def check_required_columns(df: DataFrame, required_cols: List[str]) -> Tuple[bool, List[str]]:
    existing = set(df.columns)
    missing = [c for c in required_cols if c not in existing]
    return len(missing) == 0, missing


def find_gold_parquet_dirs(gold_dir: str) -> List[str]:
    if not os.path.isdir(gold_dir):
        return []

    parquet_dirs: List[str] = []
    for name in sorted(os.listdir(gold_dir)):
        full_path = os.path.join(gold_dir, name)
        if os.path.isdir(full_path) and name.endswith(".parquet"):
            parquet_dirs.append(full_path)
    return parquet_dirs


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))

    silver_accepted_path = os.path.join(base_dir, "Data", "silver", "accepted_loans.parquet")
    silver_marketing_path = os.path.join(base_dir, "Data", "silver", "bank_marketing.parquet")
    gold_dir = os.path.join(base_dir, "Data", "gold")
    model_rf_path = os.path.join(base_dir, "Data", "models", "random_forest_model")

    datasets_status: Dict[str, str] = {}
    datasets_rows: Dict[str, int] = {}

    spark = build_spark_session()

    try:
        silver_checks = [
            ("silver_accepted", silver_accepted_path),
            ("silver_marketing", silver_marketing_path),
        ]

        for key, path in silver_checks:
            if not os.path.exists(path):
                print("\n" + "=" * 90)
                print(f"Dataset path: {path}")
                print("- Status: MISSING")
                datasets_status[key] = "missing_path"
                continue

            try:
                df = spark.read.parquet(path)
                row_count = print_dataset_info(df, path)
                datasets_rows[key] = row_count

                has_label, missing_cols = check_required_columns(df, ["label"])
                if has_label:
                    print("- Important columns check: PASS (label found)")
                    datasets_status[key] = "valid"
                else:
                    print(f"- Important columns check: FAIL (missing: {missing_cols})")
                    datasets_status[key] = "missing_label"
            except Exception as ex:
                print("\n" + "=" * 90)
                print(f"Dataset path: {path}")
                print(f"- Status: READ_FAILED ({ex})")
                datasets_status[key] = "read_failed"

        gold_paths = find_gold_parquet_dirs(gold_dir)
        if not os.path.isdir(gold_dir):
            print("\n" + "=" * 90)
            print(f"Gold directory not found: {gold_dir}")
            datasets_status["gold_dir"] = "missing_path"
        elif not gold_paths:
            print("\n" + "=" * 90)
            print(f"Gold directory exists but no parquet datasets found: {gold_dir}")
            datasets_status["gold_dir"] = "empty"
        else:
            for idx, gpath in enumerate(gold_paths, start=1):
                key = f"gold_{idx}"
                try:
                    df = spark.read.parquet(gpath)
                    row_count = print_dataset_info(df, gpath)
                    datasets_rows[key] = row_count

                    has_required, missing_cols = check_required_columns(df, ["features", "label"])
                    if has_required:
                        print("- Important columns check: PASS (features, label found)")
                        datasets_status[key] = "valid"
                    else:
                        print(f"- Important columns check: FAIL (missing: {missing_cols})")
                        datasets_status[key] = "missing_features_or_label"
                except Exception as ex:
                    print("\n" + "=" * 90)
                    print(f"Dataset path: {gpath}")
                    print(f"- Status: READ_FAILED ({ex})")
                    datasets_status[key] = "read_failed"

        print("\n" + "=" * 90)
        print(f"RandomForest model path: {model_rf_path}")
        if os.path.exists(model_rf_path):
            print("- Model check: FOUND")
            datasets_status["rf_model"] = "found"
        else:
            print("- Model check: MISSING")
            datasets_status["rf_model"] = "missing"

        print("\n" + "=" * 90)
        print("KET LUAN NGAN GON")
        print("- Tong hop trang thai:")
        for k in sorted(datasets_status.keys()):
            rc = datasets_rows.get(k)
            rc_text = f", rows={rc:,}" if rc is not None else ""
            print(f"  * {k}: {datasets_status[k]}{rc_text}")

        print("- Hop le:")
        valid_items = [k for k, v in datasets_status.items() if v in ("valid", "found")]
        if valid_items:
            for item in valid_items:
                print(f"  * {item}: {datasets_status[item]}")
        else:
            print("  * Khong co dataset/model nao hop le.")

        print("- Thieu/loi:")
        invalid_items = [k for k, v in datasets_status.items() if v not in ("valid", "found")]
        if invalid_items:
            for item in invalid_items:
                print(f"  * {item}: {datasets_status[item]}")
        else:
            print("  * Khong co dataset/model bi thieu hoac loi.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
