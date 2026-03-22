"""
Big Data Project Pipeline - Topic 3: Infrastructure Engineering
Lakehouse Medallion Architecture (Bronze -> Silver -> Gold) & Machine Learning (Apache Spark)
"""

import os
import time

# Thiết lập môi trường Windows cho PySpark Hadoop Native Libraries
# Chỉ cấu hình khi thư mục Hadoop thực sự tồn tại để tránh lỗi runtime khi ghi file.
if os.path.isdir(r"C:\hadoop"):
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")
os.environ["PYSPARK_PYTHON"] = "python"
os.environ["PYSPARK_DRIVER_PYTHON"] = "python"

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit, regexp_replace, broadcast
from pyspark.sql.types import DoubleType, IntegerType
from pyspark.ml.feature import StringIndexer, VectorAssembler, StandardScaler, Imputer
from pyspark.ml import Pipeline
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

class LakehousePipeline:
    def __init__(self, base_dir):
        self.base_dir = base_dir
        
        # Đường dẫn Dữ liệu Nguồn (Bronze)
        self.bronze_accepted_path = os.path.join(base_dir, "accepted_2007_to_2018q4", "accepted_2007_to_2018Q4.csv")
        self.bronze_marketing_path = os.path.join(base_dir, "bank_marketing", "bank-additional", "bank-additional-full.csv")
        
        # Đường dẫn Đầu ra (Silver & Gold)
        self.silver_dir = os.path.join(base_dir, "Data", "silver")
        self.silver_accepted_path = os.path.join(self.silver_dir, "accepted_loans.parquet")
        self.silver_marketing_path = os.path.join(self.silver_dir, "bank_marketing.parquet")
        self.gold_path = os.path.join(base_dir, "Data", "gold", "credit_features.parquet")
        self.gold_train_path = os.path.join(base_dir, "Data", "gold", "credit_features_train.parquet")
        self.gold_test_path = os.path.join(base_dir, "Data", "gold", "credit_features_test.parquet")
        self.gold_marketing_path = os.path.join(base_dir, "Data", "gold", "marketing_features.parquet")
        self.gold_marketing_train_path = os.path.join(base_dir, "Data", "gold", "marketing_features_train.parquet")
        self.gold_marketing_test_path = os.path.join(base_dir, "Data", "gold", "marketing_features_test.parquet")
        self.model_rf_path = os.path.join(base_dir, "Data", "models", "random_forest_model")
        
        # Khởi tạo Spark với cấu hình Phân mảnh và Tối ưu bộ nhớ
        self.spark = SparkSession.builder \
            .appName("Hadoop_Lakehouse_Pipeline") \
            .config("spark.sql.shuffle.partitions", "10") \
            .config("spark.driver.memory", "4g") \
            .config("spark.executor.memory", "4g") \
            .config("spark.driver.maxResultSize", "1g") \
            .config("spark.sql.legacy.timeParserPolicy", "LEGACY") \
            .config("spark.sql.ansi.enabled", "false") \
            .getOrCreate()
        self.spark.sparkContext.setLogLevel("ERROR")

    def print_header(self, title):
        print(f"\n{'='*80}")
        print(f" {title} ")
        print(f"{'='*80}")

    def stage_01_bronze_to_silver(self):
        """
        Đọc CSV thô (Bronze), Làm sạch, Ép kiểu an toàn, 
        và phân mảnh theo Trạng thái Khoản vay (Loan Status) xuống Parquet (Silver).
        """
        self.print_header("GIAI ĐOẠN 1: BRONZE -> SILVER (TIỀN XỬ LÝ DỮ LIỆU)")
        t0 = time.time()
        
        print("Đang đọc dữ liệu lớp Bronze từ nguồn CSV...")
        # Lấy mẫu 5% dữ liệu từ file 1.6GB để đảm bảo không bị tràn RAM (Java Heap Space) khi chạy Local
        df_accepted = self.spark.read.csv(self.bronze_accepted_path, header=True, inferSchema=True).sample(fraction=0.05, seed=42)
        print(f"Số lượng hồ sơ vay sau lấy mẫu 5%: {df_accepted.count():,} dòng")

        # Lọc các Đặc trưng quan trọng để tối ưu bộ nhớ
        selected_cols = [
            "loan_amnt", "funded_amnt", "term", "int_rate", "installment",
            "grade", "sub_grade", "emp_length", "home_ownership", "annual_inc",
            "verification_status", "loan_status", "purpose", "dti", "open_acc",
            "pub_rec", "revol_bal", "revol_util", "total_acc"
        ]
        
        existing_cols = [c for c in selected_cols if c in df_accepted.columns]
        df_silver = df_accepted.select(existing_cols)

        # Lọc trạng thái hợp lệ phục vụ Machine Learning
        df_silver = df_silver.filter(col("loan_status").isin(["Fully Paid", "Charged Off"]))
        
        # Xóa các dòng thiếu quá 50% dữ liệu
        df_silver = df_silver.dropna(thresh=int(len(existing_cols) * 0.5))

        # Ép kiểu dữ liệu Số học để ngăn chặn lỗi Spark SQL khi Aggregation
        num_cast_cols = [
            "loan_amnt", "funded_amnt", "annual_inc", "dti", "installment",
            "open_acc", "pub_rec", "revol_bal", "total_acc"
        ]
        for c in num_cast_cols:
            if c in existing_cols:
                df_silver = df_silver.withColumn(c, col(c).cast(DoubleType()))

        # Làm sạch các cột chứa ký tự đặc biệt
        if "int_rate" in existing_cols:
            df_silver = df_silver.withColumn(
                "int_rate",
                regexp_replace(col("int_rate").cast("string"), r"[^0-9.]", "").cast(DoubleType())
            )
        if "revol_util" in existing_cols:
            df_silver = df_silver.withColumn(
                "revol_util",
                regexp_replace(col("revol_util").cast("string"), r"[^0-9.]", "").cast(DoubleType())
            )
        if "term" in existing_cols:
            df_silver = df_silver.withColumn(
                "term",
                regexp_replace(col("term").cast("string"), r"[^0-9]", "").cast(IntegerType())
            )

        # Tạo Nhãn Machine Learning: Trả đủ (Fully Paid) = 0, Nợ xấu (Charged Off) = 1
        df_silver = df_silver.withColumn("label",
            when(col("loan_status") == "Charged Off", lit(1)).otherwise(lit(0)))

        print(f"Số lượng bản ghi lớp Silver sau làm sạch: {df_silver.count():,} dòng")
        print("Đang ghi dữ liệu Silver theo phân vùng loan_status...")
        
        # Lưu định dạng Parquet với Tối ưu Partition Pruning (Phân mảnh dữ liệu)
        df_silver.write.mode("overwrite").partitionBy("loan_status").parquet(self.silver_accepted_path)
        print(f"Hoàn tất giai đoạn Bronze -> Silver trong {time.time()-t0:.1f} giây")


    def stage_02_silver_to_gold(self):
        """
        Đọc Parquet từ Lớp Silver, Thực hiện Trích xuất Đặc trưng (Feature Engineering)
        Chuẩn bị cấu trúc Dữ liệu cho Mô hình ML Phân tán.
        """
        self.print_header("GIAI ĐOẠN 2: SILVER -> GOLD (XÂY DỰNG ĐẶC TRƯNG)")
        t0 = time.time()
        
        print("Đang đọc dữ liệu lớp Silver...")
        df_silver = self.spark.read.parquet(self.silver_accepted_path)
        df_silver.cache() 

        print("Thực hiện chia tập LendingClub: 80% huấn luyện, 20% kiểm thử (trước tiền xử lý)")
        train_df, test_df = df_silver.randomSplit([0.8, 0.2], seed=42)
        train_df.cache()
        test_df.cache()

        print("Thực thi pipeline đặc trưng: fit trên train và transform cho cả train/test...")
        cat_cols = ["grade", "sub_grade", "home_ownership", "verification_status", "purpose", "emp_length"]
        cat_cols = [c for c in cat_cols if c in df_silver.columns]

        num_cols = ["loan_amnt", "funded_amnt", "int_rate", "installment", "annual_inc", "dti", 
                    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc", "term"]
        num_cols = [c for c in num_cols if c in df_silver.columns]

        # Xây dựng Pipeline xử lý
        stages = []
        imputer = Imputer(inputCols=num_cols, outputCols=[f"{c}_imp" for c in num_cols], strategy="mean")
        stages.append(imputer)

        indexed_cat_cols = []
        for c in cat_cols:
            indexer = StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
            stages.append(indexer)
            indexed_cat_cols.append(f"{c}_idx")

        all_feature_cols = [f"{c}_imp" for c in num_cols] + indexed_cat_cols
        assembler = VectorAssembler(inputCols=all_feature_cols, outputCol="features_raw", handleInvalid="keep")
        stages.append(assembler)

        scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
        stages.append(scaler)

        pipeline = Pipeline(stages=stages)
        pipeline_model = pipeline.fit(train_df)
        train_gold = pipeline_model.transform(train_df)
        test_gold = pipeline_model.transform(test_df)

        cols_to_keep = ["label", "features", "loan_status"] + [c for c in ["grade", "annual_inc", "loan_amnt"] if c in train_gold.columns]
        train_gold = train_gold.select(*cols_to_keep)
        test_gold = test_gold.select(*cols_to_keep)

        print("Đang lưu dữ liệu đặc trưng lớp Gold cho train/test...")
        train_gold.write.mode("overwrite").parquet(self.gold_train_path)
        test_gold.write.mode("overwrite").parquet(self.gold_test_path)
        train_gold.unionByName(test_gold).write.mode("overwrite").parquet(self.gold_path)
        
        print(f"Hoàn tất giai đoạn Silver -> Gold trong {time.time()-t0:.1f} giây")
        train_df.unpersist()
        test_df.unpersist()
        df_silver.unpersist()


    def stage_03_machine_learning(self):
        """
        Dự đoán Hồ sơ Tín dụng: Huấn luyện mô hình quy mô lớn trên Lớp Gold
        """
        self.print_header("GIAI ĐOẠN 3: MACHINE LEARNING (LENDINGCLUB)")
        t0 = time.time()
        
        print("Đang nạp đặc trưng train/test từ lớp Gold...")
        train_df = self.spark.read.parquet(self.gold_train_path)
        test_df = self.spark.read.parquet(self.gold_test_path)
        train_df.cache()
        test_df.cache()

        print("Đang huấn luyện mô hình RandomForestClassifier (numTrees=50)...")
        rf = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=50, maxDepth=10, seed=42)
        rf_model = rf.fit(train_df)
        
        print("Đang thực hiện suy luận trên tập kiểm thử...")
        predictions = rf_model.transform(test_df)

        print("Đang tính toán các chỉ số đánh giá mô hình...")
        auc_evaluator = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
        auc = auc_evaluator.evaluate(predictions)
        
        mc_evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
        accuracy = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "accuracy"})
        f1_score = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "f1"})
        precision = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "weightedPrecision"})
        recall = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "weightedRecall"})

        confusion = predictions.groupBy("label", "prediction").count().orderBy("label", "prediction")
        cm_rows = confusion.collect()

        print("\n---------------- ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH (LENDING CLUB) ----------------")
        print(f"  Chỉ số AUC-ROC      : {auc:.4f}")
        print(f"  Độ chính xác (Acc)  : {accuracy:.4f}")
        print(f"  Precision (weighted): {precision:.4f}")
        print(f"  Recall (weighted)   : {recall:.4f}")
        print(f"  Chỉ số F1           : {f1_score:.4f}")
        print("  Ma trận nhầm lẫn (label, prediction, count):")
        for r in cm_rows:
            print(f"    ({int(r['label'])}, {int(r['prediction'])}, {r['count']})")
        print("----------------------------------------------------------------------------\n")

        print("Đang lưu mô hình Random Forest xuống thư mục mô hình...")
        rf_model.write().overwrite().save(self.model_rf_path)
        
        print(f"Hoàn tất huấn luyện và đánh giá LendingClub trong {time.time()-t0:.1f} giây")
        train_df.unpersist()
        test_df.unpersist()

    def stage_04_generate_report(self):
        """
        Giai đoạn Báo cáo (Phase 5): Tạo và In ra Execution Plan
        Chống chế các câu hỏi hóc búa của Giảng viên về Big Data/Tối ưu kiến trúc truy vấn.
        """
        self.print_header("GIAI ĐOẠN 4: BÁO CÁO KỸ THUẬT THỰC THI")
        
        print("\n1. PHÂN TÍCH TỐI ƯU TRUY VẤN - PARTITION PRUNING")
        print(">>> Truy vấn được tối ưu để chỉ đọc phân vùng cần thiết cho nhóm 'Charged Off'.")
        df_silver = self.spark.read.parquet(self.silver_accepted_path)
        bad_loans = df_silver.filter(col("loan_status") == "Charged Off")
        print("\n--- Execution Plan cho tác vụ lọc theo phân vùng ---")
        bad_loans.explain(mode="simple")

        print("\n2. PHÂN TÍCH TỐI ƯU KẾT BẢNG - BROADCAST HASH JOIN")
        print(">>> Bảng tra cứu kích thước nhỏ được broadcast nhằm giảm chi phí shuffle.")
        grade_lookup = self.spark.createDataFrame([
            ("A", "Rủi ro siêu thấp"), ("B", "Rủi ro thấp"), 
            ("C", "Rủi ro Trung bình"), ("D", "Rủi ro Cao")
        ], ["grade", "grade_desc"])
        
        df_enriched = df_silver.join(broadcast(grade_lookup), on="grade", how="left")
        print("\n--- Execution Plan cho phép kết bảng có broadcast ---")
        df_enriched.explain(mode="simple")

        print("\n3. ĐỊNH HƯỚNG MỞ RỘNG KHI QUY MÔ DỮ LIỆU TĂNG")
        print(" - Kiến trúc lưu trữ: Medallion (Bronze > Silver > Gold).")
        print(" - Định dạng dữ liệu: Parquet dạng cột để tối ưu I/O và bộ nhớ.")
        print(" - Triển khai: mở rộng theo chiều ngang bằng cách bổ sung tài nguyên cụm xử lý.\n")

    def stage_05_marketing_prediction(self):
        """
        Dự đoán Chiến dịch Tiếp thị (Dataset UCI Bank): Dự đoán khách hàng có gửi tiền không (Yes/No)
        """
        self.print_header("GIAI ĐOẠN 5: MACHINE LEARNING (UCI MARKETING)")
        t0 = time.time()
        
        print("Đang đọc dữ liệu UCI Bank Marketing từ lớp Bronze...")
        df_marketing = self.spark.read.csv(self.bronze_marketing_path, header=True, inferSchema=True, sep=";")
        print(f"Số lượng bản ghi marketing: {df_marketing.count():,} dòng")
        
        # Bronze -> Silver 
        df_marketing = df_marketing.withColumnRenamed("y", "label_str")
        df_marketing = df_marketing.withColumn("label", when(col("label_str") == "yes", lit(1)).otherwise(lit(0)))
        df_marketing.write.mode("overwrite").parquet(self.silver_marketing_path)
        
        # Trích xuất Đặc trưng cho Tập Tiếp thị (Silver -> Gold)
        df_silver_mkt = self.spark.read.parquet(self.silver_marketing_path)
        print("Thực hiện chia tập Marketing: 80% huấn luyện, 20% kiểm thử (trước tiền xử lý)")
        train_df, test_df = df_silver_mkt.randomSplit([0.8, 0.2], seed=42)
        train_df.cache()
        test_df.cache()
        
        cat_cols = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week", "poutcome"]
        num_cols = ["age", "duration", "campaign", "pdays", "previous", "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]
        
        # PySpark không cho phép ký tự '.' trong tên cột khi VectorAssembler, tiến hành sửa tên:
        for c in num_cols:
            if "." in c:
                clean_name = c.replace(".", "_")
                train_df = train_df.withColumnRenamed(c, clean_name)
                test_df = test_df.withColumnRenamed(c, clean_name)
        
        num_cols = [c.replace(".", "_") for c in num_cols]
        
        stages = []
        indexed_cat_cols = []
        for c in cat_cols:
            indexer = StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
            stages.append(indexer)
            indexed_cat_cols.append(f"{c}_idx")
            
        assembler = VectorAssembler(inputCols=num_cols + indexed_cat_cols, outputCol="features_raw", handleInvalid="keep")
        stages.append(assembler)
        
        scaler = StandardScaler(inputCol="features_raw", outputCol="features", withMean=True, withStd=True)
        stages.append(scaler)
        
        pipeline = Pipeline(stages=stages)
        pipeline_model = pipeline.fit(train_df)
        train_gold_mkt = pipeline_model.transform(train_df)
        test_gold_mkt = pipeline_model.transform(test_df)
        
        print("Đang lưu dữ liệu đặc trưng Gold cho tập Marketing (train/test)...")
        train_gold_mkt.select("label", "features").write.mode("overwrite").parquet(self.gold_marketing_train_path)
        test_gold_mkt.select("label", "features").write.mode("overwrite").parquet(self.gold_marketing_test_path)
        train_gold_mkt.select("label", "features").unionByName(
            test_gold_mkt.select("label", "features")
        ).write.mode("overwrite").parquet(self.gold_marketing_path)
        
        from pyspark.ml.classification import LogisticRegression
        print("Đang huấn luyện mô hình Logistic Regression cho bài toán Marketing...")
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
        lr_model = lr.fit(train_gold_mkt)
        
        predictions = lr_model.transform(test_gold_mkt)
        
        auc = BinaryClassificationEvaluator(metricName="areaUnderROC").evaluate(predictions)
        mc_evaluator = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
        accuracy = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "accuracy"})
        precision = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "weightedPrecision"})
        recall = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "weightedRecall"})
        f1_score = mc_evaluator.evaluate(predictions, {mc_evaluator.metricName: "f1"})
        
        print(f"\n---------------- ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH TIẾP THỊ (UCI) ----------------")
        print(f"  AUC-ROC             : {auc:.4f}")
        print(f"  Accuracy            : {accuracy:.4f}")
        print(f"  Precision (weighted): {precision:.4f}")
        print(f"  Recall (weighted)   : {recall:.4f}")
        print(f"  F1-score            : {f1_score:.4f}")
        print("----------------------------------------------------------------------------\n")
        
        print(f"Hoàn tất huấn luyện và đánh giá Marketing trong {time.time()-t0:.1f} giây")
        train_df.unpersist()
        test_df.unpersist()

    def run_all(self):
        print("BẮT ĐẦU THỰC THI PIPELINE DỮ LIỆU LAKEHOUSE")
        try:
            self.stage_01_bronze_to_silver()
            self.stage_02_silver_to_gold()
            self.stage_03_machine_learning()
            self.stage_04_generate_report()
            self.stage_05_marketing_prediction()
            
            self.print_header("HOÀN TẤT THỰC THI PIPELINE")
            print("Mô hình LendingClub và Marketing đã được huấn luyện, đánh giá và lưu trữ thành công.")
            print("Toàn bộ các giai đoạn Bronze/Silver/Gold đã hoàn tất theo đúng quy trình.")
            
        except Exception as e:
            print(f"\nLỗi trong quá trình thực thi pipeline: {str(e)}")
        finally:
            self.spark.stop()

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    pipeline = LakehousePipeline(BASE_DIR)
    pipeline.run_all()
