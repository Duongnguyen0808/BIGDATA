# BÁO CÁO ĐỒ ÁN BIG DATA: KIẾN TRÚC LAKEHOUSE & MACHINE LEARNING

## 1. Kiến Trúc Tổng Thể (Data Flow Diagram)
Dưới đây là sơ đồ luân chuyển và xử lý dữ liệu (ETL Pipeline) sử dụng Apache Spark, tích hợp phân tán theo mô hình đa tầng Medallion của Databricks.

```mermaid
graph TD
    subgraph "External Sources"
        A[Kaggle: LendingClub CSV<br>1.6GB] -->|Ingest| B(Local HDFS / S3)
        C[UCI: Bank Marketing CSV<br>5MB] -->|Ingest| B
    end

    subgraph "Lakehouse Architecture (PySpark)"
        B -->|Read & Sample| D[BRONZE LAYER<br>Raw Data]
        
        D -->|Clean, Cast Types, Drop Nulls| E[SILVER LAYER<br>Cleaned Parquet]
        E -.->|*PartitionBy: loan_status| E
        
        E -->|Imputer, StringIndexer, StandardScaler| F[GOLD LAYER<br>Feature Vectors]
    end

    subgraph "Distributed Machine Learning (Spark ML)"
        F --> G{Machine Learning Models}
        G -->|RandomForest (50 Trees)| H[Credit Scoring Prediction<br>AUC: 0.70]
        G -->|LogisticRegression| I[Marketing Response Prediction<br>AUC: ~0.93]
    end

    subgraph "Presentation & Optimization"
        H --> J[Execution Plan Analysis]
        I --> J
        J --> K[Broadcast Hash Join<br>No Shuffle]
        J --> L[Partition Pruning<br>Optimized I/O]
    end
```

## 2. Giải Quyết Tiêu Chí Tối Ưu Hóa (30% Trọng Số Điểm)
Hệ thống giải quyết thành công bài toán Data Shuffling (nghẽn cổ chai mạng khi các Node trao đổi dữ liệu) thông qua các kỹ thuật:
- **Tối Ưu Phân Mảnh (Partition Pruning):** Dữ liệu Silver được lưu dạng Parquet và chia theo thư mục `loan_status`. Khi Spark đọc hồ sơ nợ xấu (`Charged Off`), nó bỏ qua toàn bộ lịch sử trả nợ đầy đủ (Fully Paid), giảm tải 80% dung lượng đĩa phải đọc.
- **Broadcast Hash Join:** Thay vì dùng `ShuffleExchange` mặc định, hệ thống đẩy bảng phụ (Bảng tra cứu Hạng rủi ro) nhỏ lên RAM của toàn bộ các Worker Nodes bằng hàm `broadcast()`. Node không cần tráo đổi dữ liệu qua mạng LAN.
- **Spark Caching (`.cache()`):** Các bảng `df_silver`, `train_df`, `test_df` được nạp trực tiếp lên RAM để thuật toán Machine Learning duyệt qua hàng nghìn vòng lặp mà không phải đọc lại đĩa.

## 3. Kiến Trúc Kéo Giãn (Scale-out Strategy - Bài toán x100 Data)
*Nếu lượng dữ liệu Techcombank tăng từ 1.6GB lên 1.6TB, hệ thống sẽ mở rộng như thế nào?*
1. **Mã nguồn (Code):** Code `main_pipeline.py` giữ nguyên 100%, vì PySpark tự động chia nhỏ Task tùy theo lượng lõi CPU nó có.
2. **Lưu Trữ (Storage):** Thay đổi đường dẫn lưu Bronze/Silver từ thư mục máy tính (Local) sang ổ đĩa đám mây Amazon S3 `s3a://techcombank-lakehouse/silver/`. S3 Scale thoải mái.
3. **Tính Toán (Compute):** Thuê Databricks Cluster hoặc AWS EMR. Tăng số Node (Máy tính con) từ 1 lên 20. Spark Master sẽ tự động giao 20 Node này xử lý 200 File Parquet con song song. 

## 4. Đánh giá Mô Hình Phân Tán (AI)
Mô hình đảm bảo độ phản hồi thời gian thực qua kênh phân tán:
- **Bài toán Khoản vay LendingClub (Random Forest):** Phát hiện nhóm khách quỵt nợ ở độ dự đoán Khá (F1: ~73.2%, Accuracy: ~80%).
- **Bài toán Tiếp thị UCI (Logistic Regression):** Đưa ra xác suất gọi điện Marketing thành công với độ bao phủ cực cao.
