# IT3190 Project Report Outline

## Title
Early Prediction of Student Dropout and Academic Success Using Machine Learning

## 1. Introduction
- Student dropout is a practical problem in higher education.
- The goal is to build an early-warning machine learning system that predicts whether a student is likely to be `Dropout`, `Enrolled`, or `Graduate`.
- The system is intended to support early intervention, not to make automatic academic decisions.

## 2. Problem Formulation
- **Task type:** multi-class classification.
- **Input:** admission/background/socioeconomic features and, in the early-warning setting, semester-1 academic features.
- **Output:** predicted class and class probabilities for `Dropout`, `Enrolled`, and `Graduate`.
- **Main research question:** How much does semester-1 information improve early prediction compared with admission-time information only?

## 3. Dataset
- Dataset: `Predict Students' Dropout and Academic Success`.
- Source: UCI Machine Learning Repository / Kaggle mirror.
- Size: 4,424 student records.
- Features: 36 input attributes.
- Target classes: `Dropout`, `Enrolled`, `Graduate`.
- The class distribution is imbalanced, so accuracy alone is not sufficient.

## 4. Feature Settings
### 4.1 Admission-only setting
Uses information available at or near enrollment. Excludes semester-1 and semester-2 academic variables.

### 4.2 Semester-1 early-warning setting
Uses admission/background features plus semester-1 academic variables. Excludes semester-2 variables because they are too late for an early-warning system.

## 5. Preprocessing
- Categorical code columns are one-hot encoded.
- Numerical columns are median-imputed and standardized.
- Preprocessing is fitted only on the training data inside a scikit-learn pipeline.
- The same fitted pipeline is used for validation, test and Streamlit inference.

## 6. Methods
Models compared:
- DummyClassifier
- Logistic Regression
- Decision Tree
- Random Forest

The final model is Random Forest because it can model nonlinear interactions between academic, financial and demographic factors while remaining CPU-friendly.

## 7. Experimental Protocol
- Stratified 80/20 train-test split.
- 5-fold stratified cross-validation on the training set.
- RandomizedSearchCV for Random Forest hyperparameter tuning.
- The hold-out test set is used once for final evaluation.

## 8. Evaluation Metrics
Main metrics:
- Macro-F1
- Dropout Recall

Additional metrics:
- Accuracy
- Balanced Accuracy
- Macro Precision
- Macro Recall
- Confusion Matrix
- Per-class Precision/Recall/F1

Macro-F1 is selected because all classes should matter, especially the smaller `Enrolled` class. Dropout Recall is important because missing at-risk students is costly.

## 9. Results
Fill this section after running the notebook/script on the real dataset.

### 9.1 Model comparison
Insert `artifacts/model_comparison_cv.csv` and `artifacts/model_comparison_cv.png`.

### 9.2 Admission-only vs Semester-1 setting
Insert `artifacts/feature_setting_test_results.csv`.

### 9.3 Final model result
Insert:
- `artifacts/classification_report_semester1.csv`
- `artifacts/confusion_matrix_semester1.png`

### 9.4 Feature importance
Insert:
- `artifacts/permutation_importance_semester1.csv`
- `artifacts/permutation_importance_semester1.png`

### 9.5 Tối ưu ngưỡng cảnh báo và phân tích lỗi

**Trong 284 sinh viên thực sự bỏ học, hệ thống phát hiện được 227 người khi dùng ngưỡng 30%, tăng 35 người so với cách lấy nhãn có xác suất cao nhất (argmax).** Đổi lại, số cảnh báo nhầm tăng thêm 39. Danh sách cần xem xét tăng từ 259 lên 333 người trên 885 hồ sơ kiểm tra.

#### Cách chọn ngưỡng

Thực nghiệm sử dụng [bộ dữ liệu UCI 697 của Realinho và cộng sự (2021)](https://doi.org/10.24432/C5MC89), gồm 4.424 sinh viên. Nhóm giữ 30 đặc trưng có sẵn đến cuối học kỳ 1 và loại 6 đặc trưng học kỳ 2. Dữ liệu được chia phân tầng với seed 42 thành 3.539 mẫu huấn luyện và 885 mẫu kiểm tra.

Nhóm dùng lại cấu hình Random Forest của báo cáo tiến độ với 700 cây, tối thiểu 4 mẫu mỗi lá, trọng số lớp balanced và số đặc trưng xét tại mỗi lần tách bằng căn bậc hai số đặc trưng đầu vào sau mã hóa. Trong 5 lượt kiểm định chéo phân tầng, mỗi sinh viên được chấm điểm bởi mô hình huấn luyện trên 4 phần khác. Các bước điền khuyết, chuẩn hóa và mã hóa cũng chỉ học từ 4 phần đó.

Nhóm thử các ngưỡng từ 1% đến 100% với bước 1 điểm phần trăm. Ở mỗi mục tiêu Recall, chọn ngưỡng có Precision cao nhất trong số các ngưỡng đạt mục tiêu. Nếu bằng nhau, ưu tiên Recall cao hơn rồi đến ngưỡng cao hơn. Mục tiêu 80% dùng cho cảnh báo chính. Mục tiêu 90% là quy ước bổ sung cho danh sách theo dõi rộng hơn, với ngưỡng thấp hơn ngưỡng cảnh báo.

| Phạm vi trên tập huấn luyện | Ngưỡng | Recall | Precision | Số hồ sơ |
|---|---:|---:|---:|---:|
| Cảnh báo, mức cao | ≥ 30% | 80,56% | 70,14% | 1.306 |
| Theo dõi, gồm cả trung bình và cao | ≥ 21% | 90,68% | 54,96% | 1.876 |

![Đường Precision–Recall từ dự đoán ngoài fold và hai ngưỡng đã chọn](step3/precision_recall.png)

Nhóm khóa hai ngưỡng trước khi đánh giá trên tập kiểm tra. Từ 30% trở lên, quy tắc mới gán Dropout. Dưới 30%, quy tắc lấy lớp có xác suất cao hơn giữa Enrolled và Graduate. Ứng dụng lưu cả nhãn gốc và nhãn sau điều chỉnh để người dùng thấy vì sao một sinh viên có thể được cảnh báo dù nhãn gốc là Enrolled.

#### Kết quả trên cùng 885 mẫu kiểm tra

| Chỉ số | Argmax | Ngưỡng 30% |
|---|---:|---:|
| Recall Dropout | 67,61% | **79,93%** |
| Precision Dropout | 74,13% | 68,17% |
| F1 Dropout | 0,7072 | 0,7358 |
| Macro-F1 | 0,6535 | 0,6417 |
| Accuracy | 69,94% | 70,51% |
| Phát hiện đúng (TP) | 192 | 227 |
| Bỏ sót (FN) | 92 | 57 |
| Cảnh báo nhầm (FP) | 67 | 106 |
| Không cảnh báo đúng (TN) | 534 | 495 |

Recall tăng 12,32 điểm phần trăm và đạt khoảng mục tiêu 75–80% của đề tài, còn thấp hơn mốc 80% khoảng 0,07 điểm phần trăm. Precision giảm 5,96 điểm phần trăm. Trong 74 cảnh báo bổ sung có 35 trường hợp bỏ học thật. Việc điều chỉnh phù hợp khi nhóm hỗ trợ có thể xem xét thêm hồ sơ để giảm bỏ sót. Nếu ưu tiên mức cân bằng giữa ba lớp, Macro-F1 của cách dự đoán gốc cao hơn.

Để đo riêng tác động của ngưỡng, hai dòng kết quả sử dụng cùng một mô hình và cùng tập kiểm tra. Mốc so sánh là Random Forest 30 biến với trọng số balanced ở mục 4.2 của báo cáo cuối kỳ. Bản UCI ghi “Marital Status” khác chữ hoa với “Marital status” trong danh sách biến phân loại, nên pipeline của nhóm xử lý trường này như một biến số. Cần giữ nguyên cách xử lý khi tái lập phép so sánh. Báo cáo tiến độ ghi 69,01%. Chưa xác định được nguyên nhân chênh lệch giữa hai lần chạy. Phép so sánh trong bảng sử dụng cùng mô hình, xác suất và tập kiểm tra để đo riêng tác động của ngưỡng.

![Ma trận nhầm lẫn với hàng là lớp thực tế và cột là lớp dự đoán](step3/confusion_matrices.png)

#### Những trường hợp nào còn bị bỏ sót?

- Trong 57 ca bỏ sót, 29 được phân vào Enrolled và 28 vào Graduate. Có 29 người ở mức trung bình và 28 người ở mức thấp. Nhóm trung bình vì thế có ích để theo dõi khi còn nguồn lực.
- Nhóm bỏ sót có trung vị 5 học phần đạt và điểm HK1 là 12,75. Nhóm phát hiện đúng có trung vị 1 học phần đạt và điểm HK1 là 10,00. Cả 57 ca bỏ sót đều đóng học phí đúng hạn, so với 59,03% ở nhóm phát hiện đúng. Các hồ sơ này có dấu hiệu học tập và học phí tương đối thuận lợi nên khó phân biệt chỉ với thông tin HK1. Đây là mô tả dữ liệu, chưa chứng minh nguyên nhân bỏ học.
- Trong 106 cảnh báo nhầm, 66 sinh viên thực tế thuộc Enrolled và 40 thuộc Graduate. Trung vị số học phần đạt ở nhóm cảnh báo nhầm là 4, so với 6 ở nhóm không bỏ học được nhận diện đúng. Số Enrolled được phân loại đúng giảm từ 84 xuống 61, góp phần làm giảm Macro-F1.

Ba mức rủi ro trên tập kiểm tra gồm **333 cao**, **147 trung bình** và **405 thấp**. Điểm do Random Forest xuất ra chưa được hiệu chỉnh xác suất. Dùng các mức này để ưu tiên trao đổi với sinh viên và kiểm tra thêm thông tin trước khi can thiệp.

Có thể kiểm tra lại [100 ngưỡng đã thử](step3/thresholds_cv.csv), [bảng so sánh](step3/comparison.csv) và [thống kê nhóm lỗi](step3/error_profile.csv). Các danh sách chi tiết theo từng hồ sơ nằm trong thư mục kết quả cục bộ.

## 10. System Demo
The Streamlit app supports:
- Single-student prediction.
- Batch CSV prediction.
- Model report view with before/after metrics and confusion matrices.
- [Risk filters, CSV export and demo instructions](../app/README.md).

Run:

```bash
streamlit run app/app.py
```

## 11. Difficulties and Solutions
Possible points to discuss:
- Categorical columns are integer-coded but not ordinal, so one-hot encoding is required.
- The target distribution is imbalanced, so Macro-F1 and Dropout Recall are emphasized.
- To avoid data leakage, semester-2 variables are excluded from the final early-warning setting.
- Test data is not used during model selection.

## 12. Conclusion
- The project builds a complete classical ML system for student dropout early warning.
- The key comparison is admission-only vs semester-1 prediction.
- The final deliverable includes code, notebook, trained model artifacts, report and Streamlit demo.
