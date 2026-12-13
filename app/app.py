"""Run with python -m streamlit run app/app.py from the project root."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

if __package__:
    from .risk import classify, LABELS, LEVELS
else:
    from risk import classify, LABELS, LEVELS

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
MODEL = "student_dropout_semester1_rf.joblib"
META = "metrics_and_metadata.json"
COLORS = {"Cao": "#b33831", "Trung bình": "#9b6008", "Thấp": "#05755b"}


@st.cache_resource(show_spinner=False)
def read_model(path, modified):
    raw = path.read_bytes()
    return joblib.load(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def load_bundle():
    folder = ARTIFACTS / "step3"
    if not (folder / MODEL).exists():
        folder = ARTIFACTS
    # Joblib deserializes executable Python. Only enable uploads in a trusted session.
    if os.getenv("ALLOW_TRUSTED_MODEL_UPLOAD") == "1":
        with st.sidebar:
            uploaded = st.file_uploader("Mô hình tin cậy", type=["joblib", "pkl"])
            meta_file = st.file_uploader("Thông tin đi kèm", type="json")
        if uploaded:
            raw = uploaded.getvalue()
            model, digest = joblib.load(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()
            metadata = json.loads(meta_file.getvalue()) if meta_file else {}
            folder = None
        elif meta_file:
            raise ValueError("Hãy tải lên cả mô hình đi kèm với tệp JSON.")
    if folder is not None:
        path = folder / MODEL
        if not path.exists():
            raise FileNotFoundError("Chưa có mô hình. Hãy chạy thực nghiệm rồi mở lại trang.")
        model, digest = read_model(path, path.stat().st_mtime_ns)
        meta_path = folder / META
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if "thresholds" in metadata:
        limits = metadata["thresholds"]
        if set(limits) != {"low", "high"} or not 0 < limits["low"] < limits["high"] <= 1:
            raise ValueError("Cấu hình ngưỡng không hợp lệ.")
    if metadata.get("thresholds") or metadata.get("model_sha256"):
        if metadata.get("model_sha256") != digest:
            raise ValueError("Mô hình và cấu hình ngưỡng không cùng phiên bản. Hãy tạo lại cả hai.")
    if list(model.feature_names_in_) != metadata.get("final_features", list(model.feature_names_in_)):
        raise ValueError("Danh sách đặc trưng không khớp mô hình.")
    return model, metadata, folder, digest


def parse_csv(raw):
    if not raw.strip():
        raise ValueError("Tệp CSV rỗng.")
    try:
        header = raw.splitlines()[0]
        sep = ";" if header.count(b";") > header.count(b",") else ","
        # pandas automatically renames duplicate headers, masking ambiguous inputs.
        names = [name.strip() for name in next(csv.reader([header.decode("utf-8-sig")], delimiter=sep))]
        frame = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8-sig", dtype={"student_id": str})
    except (ValueError, UnicodeError, csv.Error, pd.errors.ParserError) as exc:
        raise ValueError("Không đọc được CSV. Hãy kiểm tra định dạng và mã hóa UTF-8.") from exc
    if len(set(names)) != len(names):
        raise ValueError("Tên cột bị trùng.")
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Số trường dữ liệu trong dòng không khớp với tiêu đề CSV.")
    frame.columns = frame.columns.str.strip()
    return frame


def predict_df(model, df, thresholds):
    if df.empty:
        raise ValueError("CSV chưa có dòng sinh viên nào.")
    features = list(model.feature_names_in_)
    if "Marital Status" in features:
        df = df.rename(columns={"Marital status": "Marital Status"})
    elif "Marital status" in features:
        df = df.rename(columns={"Marital Status": "Marital status"})
    if not df.columns.is_unique:
        raise ValueError("Tên cột bị trùng.")
    missing = [c for c in features if c not in df]
    if missing:
        raise ValueError("Thiếu cột bắt buộc — " + ", ".join(missing))
    X = df[features].apply(pd.to_numeric, errors="coerce")
    invalid = X.columns[~np.isfinite(X).all()]
    if len(invalid):
        raise ValueError("Ô trống hoặc giá trị không phải số trong cột " + ", ".join(invalid))
    proba = model.predict_proba(X)
    if thresholds:
        result = classify(proba, model.classes_, **thresholds)
    else:
        result = pd.DataFrame(proba, columns=model.classes_).add_prefix("prob_")
        result["prediction"] = model.predict(X)
    out = df.reset_index(drop=True).copy()
    if "student_id" not in out:
        out.insert(0, "student_id", np.arange(1, len(out) + 1))
    reserved = ["alert", "risk_level", "prediction", "adjusted_prediction", *["prob_" + c for c in LABELS]]
    return pd.concat([out.drop(columns=reserved, errors="ignore"), result], axis=1)


def form_defaults(model):
    defaults, options = {}, {}
    for name, transformer, cols in model.named_steps["preprocess"].transformers_:
        if name == "num":
            defaults.update(zip(cols, transformer.named_steps["imputer"].statistics_))
        elif name == "cat":
            options.update(zip(cols, transformer.named_steps["onehot"].categories_))
            defaults.update(zip(cols, transformer.named_steps["imputer"].statistics_))
    return {c: defaults[c] for c in model.feature_names_in_}, options


def render_summary(predictions):
    counts = predictions["risk_level"].value_counts()
    columns = st.columns(4)
    for column, level in zip(columns, ["Tổng số", *LEVELS]):
        number = len(predictions) if level == "Tổng số" else counts.get(level, 0)
        color = COLORS.get(level, "#20476b")
        label = level if level == "Tổng số" else "Rủi ro " + level.lower()
        column.markdown(
            f'<div style="border:1px solid #8799ac55;border-radius:12px;padding:14px 18px">'
            f'<span style="font-size:14px">{label}</span><br>'
            f'<b style="color:color-mix(in srgb,currentColor 45%,{color});font-size:30px">{number}</b></div>', unsafe_allow_html=True)


def batch_view(model, thresholds, folder, digest, defaults):
    demo = folder / "demo.csv" if folder else None
    can_demo = demo and demo.exists() and thresholds
    source = st.radio("Nguồn dữ liệu", ["Dữ liệu mẫu", "Tải CSV lên"] if can_demo else ["Tải CSV lên"],
                      horizontal=True, label_visibility="collapsed")
    if source == "Tải CSV lên":
        template = pd.DataFrame([defaults]).to_csv(index=False)
        st.download_button("Tải mẫu nhập liệu", template, "mau_sinh_vien.csv", "text/csv")
        upload = st.file_uploader("Chọn tệp CSV với mỗi dòng là một sinh viên", type="csv", key="batch_csv")
        if not upload:
            return
        raw = upload.getvalue()
    else:
        raw = demo.read_bytes()
        st.caption("40 hồ sơ minh họa từ tập kiểm tra UCI · Mã sinh viên được tạo cho bản demo.")
    cache_key = (digest, json.dumps(thresholds), hashlib.sha256(raw).digest())
    if st.session_state.get("batch_key") != cache_key:
        st.session_state.batch_results = predict_df(model, parse_csv(raw), thresholds)
        st.session_state.batch_key = cache_key
    rows = st.session_state.batch_results.sort_values("prob_Dropout", ascending=False)
    view = rows
    if thresholds:
        render_summary(rows)
        level = st.radio("Lọc mức rủi ro", ["Tất cả", *LEVELS], horizontal=True, key="risk_filter")
        if level != "Tất cả":
            view = rows[rows.risk_level == level]
    if view.empty:
        st.info("Không có sinh viên nào thuộc mức đã chọn.")
        return
    st.caption(f"Hiển thị {len(view)} / {len(rows)} sinh viên · Sắp xếp theo nguy cơ bỏ học giảm dần")
    display = view[["student_id", "prob_Dropout", "prediction", "prob_Enrolled", "prob_Graduate"]].copy()
    if thresholds:
        display.insert(1, "risk_level", view.risk_level)
        display.insert(3, "alert", view.alert.map({True: "Cảnh báo", False: "—"}))
    for name in LABELS:
        display["prob_" + name] *= 100
    configs = {f"prob_{name}": st.column_config.NumberColumn(name, format="%.2f%%") for name in LABELS}
    configs.update(student_id="Mã SV", risk_level="Rủi ro", prediction="Nhãn gốc", alert="Trạng thái")
    configs["prob_Dropout"] = st.column_config.ProgressColumn("Dropout", min_value=0, max_value=100,
                                                            format="%.2f%%")
    st.dataframe(display, column_config=configs, hide_index=True, width="stretch")
    st.download_button(f"Tải CSV kết quả ({len(view)} dòng)", view.to_csv(index=False).encode("utf-8-sig"),
                       "ket_qua_da_loc.csv", "text/csv", type="primary")

def single_view(model, thresholds, defaults, options, digest):
    st.caption("Nhập mã theo bộ dữ liệu UCI. Giá trị ban đầu lấy từ dữ liệu huấn luyện.")
    with st.form("single"):
        row = {}
        for academic, title in [(True, "Kết quả học kỳ 1"), (False, "Thông tin nhập học và bối cảnh")]:
            with st.expander(title, expanded=academic):
                cols = st.columns(2)
                keys = [c for c in defaults if c.startswith("Curricular units") == academic]
                for i, key in enumerate(keys):
                    host = cols[i % 2]
                    if key in options:
                        values = options[key].tolist()
                        row[key] = host.selectbox(key, values, index=values.index(defaults[key]))
                    else:
                        row[key] = host.number_input(key, value=float(defaults[key]), format="%.6f")
        submitted = st.form_submit_button("Đánh giá rủi ro", type="primary")
    key = (digest, json.dumps(thresholds), tuple(row.values()))
    if submitted:
        st.session_state.single_result = predict_df(model, pd.DataFrame([row]), thresholds).iloc[0]
        st.session_state.single_key = key
    if st.session_state.get("single_key") == key:
        result = st.session_state.single_result
        if thresholds:
            messages = {"Cao": "Ưu tiên liên hệ hỗ trợ.", "Trung bình": "Theo dõi thêm kết quả học tập.",
                        "Thấp": "Tiếp tục theo dõi định kỳ."}
            level = result.risk_level
            notice = {"Cao": st.warning, "Trung bình": st.info, "Thấp": st.success}[level]
            notice(f"Rủi ro {level.lower()} · {messages[level]}")
        st.write(f"Nhãn có xác suất cao nhất — **{result.prediction}**")
        for col, name in zip(st.columns(3), LABELS):
            col.metric(name, f"{result['prob_' + name]:.2%}")
            col.progress(float(result["prob_" + name]))


def report_view(metadata, folder):
    if "comparison" in metadata:
        before, after = (metadata["comparison"][key] for key in ("prediction", "adjusted_prediction"))
        st.subheader("Hiệu quả cảnh báo bỏ học")
        st.caption(f"{metadata['test_size']} sinh viên trong tập kiểm tra · Ngưỡng được chọn trên tập huấn luyện")
        for col, key, label in zip(st.columns(3), ["recall_dropout", "fn", "fp"],
                                   ["Recall Dropout", "Bỏ sót", "Cảnh báo nhầm"]):
            delta = after[key] - before[key]
            if key == "recall_dropout":
                col.metric(label, f"{after[key]:.2%}", f"{100 * delta:+.2f} điểm %")
            else:
                col.metric(label, after[key], f"{delta:+d}", delta_color="inverse")
        table = {"Chỉ số": ["Precision Dropout", "Recall Dropout", "F1 Dropout", "Macro-F1", "Accuracy"]}
        for key, values in [("Nhãn gốc", before), ("Theo ngưỡng", after)]:
            table[key] = [f"{values[k]:.2%}" for k in ("precision", "recall_dropout", "f1_dropout", "macro_f1", "accuracy")]
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.caption("Khi đánh giá theo ngưỡng, nhóm rủi ro cao nhận nhãn Dropout. Các trường hợp còn lại "
                   "nhận nhãn có điểm cao hơn giữa Enrolled và Graduate.")
    elif "test_metrics" in metadata:
        metrics = metadata["test_metrics"]
        for col, key in zip(st.columns(3), ["accuracy", "macro_f1", "recall_dropout"]):
            if key in metrics:
                col.metric(key.replace("_", " ").title(), f"{metrics[key]:.2%}")
    else:
        st.info("Chưa có kết quả kiểm tra cho mô hình này.")
    if folder:
        for name in ["precision_recall.png", "confusion_matrices.png", "model_comparison_cv.png",
                     "confusion_matrix_semester1.png", "permutation_importance_semester1.png"]:
            if (folder / name).exists():
                st.image(str(folder / name), width="stretch")
    with st.expander("Thông tin mô hình"):
        st.json(metadata)


def main():
    st.set_page_config(page_title="Cảnh báo học tập · IT3190", page_icon="🎓", layout="wide")
    st.markdown("<style>.stMainBlockContainer{padding-top:3.8rem} "
                "div[data-testid=stHeading] h1{padding-top:0;font-size:2rem}</style>",
                unsafe_allow_html=True)
    st.caption("IT3190   /   NHÓM 20     •     HỌC KỲ 1")
    st.title("Cảnh báo sớm nguy cơ bỏ học")
    try:
        model, metadata, folder, digest = load_bundle()
        defaults, options = form_defaults(model)
    except Exception as exc:
        st.error(str(exc))
        st.code("python experiments_step3_threshold.py")
        st.stop()
    thresholds = metadata.get("thresholds")
    if thresholds:
        low, high = thresholds["low"], thresholds["high"]
        st.caption(f"Điểm Dropout  ·  Thấp dưới {low:.0%}  ·  Trung bình từ {low:.0%} đến dưới {high:.0%}  "
                   f"·  Cao từ {high:.0%}  ·  Cảnh báo dùng để ưu tiên hỗ trợ sinh viên.")
    else:
        st.warning("Mô hình chưa có ngưỡng. Chỉ hiển thị dự đoán gốc. Chạy experiments_step3_threshold.py để phân mức.")
    batch, single, report = st.tabs(["Danh sách sinh viên", "Đánh giá cá nhân", "Báo cáo mô hình"])
    with batch:
        try:
            batch_view(model, thresholds, folder, digest, defaults)
        except (ValueError, TypeError, OSError) as exc:
            st.error(str(exc))
    with single:
        single_view(model, thresholds, defaults, options, digest)
    with report:
        report_view(metadata, folder)


if __name__ == "__main__":
    main()
