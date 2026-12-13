# Slide Outline

This outline matches the 12-minute presentation deck.

## Slide 1 — Title
Student Dropout Early Warning System.

## Slide 2 — Practical Problem
Student support only works when risk is detected early.

## Slide 3 — Dataset
UCI/Kaggle student dropout dataset: 4,424 records, 36 features, 3 target classes.

## Slide 4 — Target Distribution
Show class imbalance: Graduate 2,209; Dropout 1,421; Enrolled 794.

## Slide 5 — Early-Warning Design
Compare admission-only features vs admission + semester-1 features. Exclude semester-2 variables to avoid late leakage.

## Slide 6 — Preprocessing Pipeline
Numerical features: median imputation + standardization. Categorical coded features: one-hot encoding.

## Slide 7 — Model Comparison
DummyClassifier, Logistic Regression, Decision Tree, Random Forest.

## Slide 8 — Experimental Protocol
Stratified 80/20 split; 5-fold CV on training; Random Forest tuning; final test once.

## Slide 9 — Evaluation Metrics
Macro-F1 and Dropout Recall are the main metrics. Also report accuracy, balanced accuracy, confusion matrix and feature importance.

## Slide 10 — Demo System
**Từ điểm dự đoán đến danh sách cần hỗ trợ**

- Thấp dưới 21% · Trung bình từ 21% đến dưới 30% · Cao từ 30%.
- Demo 40 hồ sơ, lọc nhóm cao, xem nhãn gốc, xuất danh sách đã lọc.
- Mở [kịch bản demo](../app/README.md) trước khi thuyết trình.

## Slide 11 — Results After Training
**Giảm 35 ca bỏ sót, tăng 39 cảnh báo nhầm**

Trên 885 mẫu kiểm tra, Recall Dropout tăng từ 67,61% lên 79,93%. Precision giảm từ 74,13% xuống 68,17%. Ngưỡng 30% được chọn bằng dự đoán ngoài fold trên tập train.

![So sánh trước và sau khi áp dụng ngưỡng](../reports/step3/confusion_matrices.png)

Dùng [đường Precision–Recall](../reports/step3/precision_recall.png) để giải thích cách chọn ngưỡng khi trả lời câu hỏi.

## Slide 12 — Conclusion
The project delivers a complete ML workflow: dataset, preprocessing, model selection, evaluation, interpretation and demo.
