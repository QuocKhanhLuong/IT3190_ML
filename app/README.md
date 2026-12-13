# Cảnh báo sớm nguy cơ bỏ học

Từ thư mục gốc dự án, chạy lệnh sau nếu đã có bộ mô hình trong `artifacts/step3/`.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py --server.address=127.0.0.1
```

## Tạo lại mô hình trên máy mới

Dùng Python 3.12 và chạy từ thư mục chứa `requirements.txt`. Nếu đã có môi trường, có thể bỏ qua bước tạo lại.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiments_step3_threshold.py
```

Script mục 3 ưu tiên CSV cục bộ. Nếu chưa có dữ liệu, script tải [CSV chính thức từ UCI](https://archive.ics.uci.edu/static/public/697/data.csv) qua HTTPS vào thư mục tạm. Để dùng lại khi ngoại tuyến, lưu tệp ở `data/dataset.csv`. Có thể tải và chạy bằng PowerShell như sau.

```powershell
New-Item -ItemType Directory -Path data -Force
.\.venv\Scripts\python.exe -c "from pathlib import Path; import requests; r=requests.get('https://archive.ics.uci.edu/static/public/697/data.csv', timeout=60); r.raise_for_status(); Path('data/dataset.csv').write_bytes(r.content)"
.\.venv\Scripts\python.exe experiments_step3_threshold.py --data data/dataset.csv
.\.venv\Scripts\python.exe -X utf8 -m unittest -v test_threshold test_streamlit
```

Thực nghiệm dùng cấu hình Random Forest trong báo cáo tiến độ. Thư mục `artifacts/step3/` chứa mô hình, `metrics_and_metadata.json`, hai biểu đồ, bảng so sánh, `demo.csv`, `test_predictions.csv`, `FN.csv` và `FP.csv`. Cột `row_id` là chỉ số dòng từ 0 của dữ liệu đầu vào. Các tệp sinh tự động ở ngoài Git. Các biểu đồ và số liệu tổng hợp của lần chạy báo cáo nằm trong [reports/step3](../reports/step3).

Ứng dụng đối chiếu SHA-256 của mô hình với metadata trước khi dùng ngưỡng. Nếu chỉ có mô hình cũ trong `artifacts/`, ứng dụng hiển thị dự đoán gốc. Khi đổi mô hình cần tính lại ngưỡng. Để sử dụng chức năng tải mô hình Joblib và JSON trong phiên cục bộ đáng tin cậy, đặt `$env:ALLOW_TRUSTED_MODEL_UPLOAD = '1'` trước khi mở Streamlit. Chỉ nạp tệp mô hình do nhóm kiểm soát vì Joblib có thể thực thi mã khi đọc tệp.

## Kịch bản demo khoảng 90 giây

1. Mở **Danh sách sinh viên → Dữ liệu mẫu**. Trong lần chạy báo cáo, 40 hồ sơ UCI được gắn mã minh họa, gồm 19 cao, 3 trung bình và 18 thấp. Đây là tập con dùng để demo. Báo cáo đánh giá trên toàn bộ 885 hồ sơ kiểm tra.
2. Chọn **Cao** và tìm một dòng có nhãn gốc Enrolled. Giải thích rằng chỉ cần điểm Dropout từ 30% là hệ thống cảnh báo. Chọn **Trung bình** để xem 3 hồ sơ có điểm từ 21% đến dưới 30%. Tải CSV và đối chiếu số dòng. Chọn **Tất cả** để bỏ lọc.
3. Chọn **Tải CSV lên** và dùng `artifacts/step3/demo.csv` hoặc mẫu nhập liệu. Tệp UTF-8 có tiêu đề, phân cách bằng dấu phẩy hoặc chấm phẩy, mỗi dòng có 30 đặc trưng số theo mã UCI. Cột `student_id` là tùy chọn. Ứng dụng bỏ qua cột thừa khi dự đoán và giữ lại chúng khi xuất. Nếu thiếu mã, ứng dụng đánh số dòng từ 1.
4. Mở **Đánh giá cá nhân**, nhập thông tin rồi bấm **Đánh giá rủi ro** để xem xác suất ba lớp và gợi ý hỗ trợ. Giá trị mặc định là thống kê từ tập huấn luyện.
5. Mở **Báo cáo mô hình**. Chỉ ra 35 ca phát hiện thêm và 39 cảnh báo nhầm tăng thêm. Giải thích vì sao cần xem xét cả hai con số trước khi sử dụng danh sách hỗ trợ.

Trong CSV kết quả, `prediction` là nhãn gốc, `adjusted_prediction` là nhãn theo ngưỡng, `prob_Dropout` nằm trong [0, 1], `risk_level` là mức rủi ro và `alert` chỉ bật cho mức cao. Ngưỡng được áp dụng trước khi làm tròn để hiển thị.

Nguồn dữ liệu [Realinho và cộng sự, UCI 697 (2021)](https://doi.org/10.24432/C5MC89), giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
