from __future__ import annotations

import contextlib
import io
import re
import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parent
CODE_DIR = ROOT / "code"
DATA_DIR = ROOT / "data"

LESSONS = {
    "01_linreg.py": "01 · Hồi quy tuyến tính",
    "02_gradient_descent.py": "02 · Gradient descent",
    "03_logistic.py": "03 · Hồi quy logistic",
    "04_knn_scratch.py": "04 · K-NN tự cài đặt",
    "05_tree.py": "05 · Cây quyết định",
    "06_kmeans_scratch.py": "06 · K-means tự cài đặt",
    "07_qlearning.py": "07 · Q-learning",
    "08_perceptron.py": "08 · Perceptron",
    "09_forward_backward.py": "09 · Lan truyền thuận/ngược",
    "10_mlp_scratch.py": "10 · MLP tự cài đặt",
    "11_moons.py": "11 · So sánh mô hình trên Moons",
    "12_digits.py": "12 · Nhận dạng chữ số",
    "13_conv.py": "13 · Bộ lọc tích chập Sobel",
    "14_regularization.py": "14 · Điều chuẩn",
}


def execute_lesson(filename: str) -> tuple[dict, str]:
    output = io.StringIO()
    script_path = CODE_DIR / filename
    with contextlib.redirect_stdout(output):
        namespace = runpy.run_path(str(script_path), run_name="__main__")
    return namespace, output.getvalue()


def parse_accuracy_lines(output: str) -> list[tuple[str, float, float | None]]:
    rows = []
    for line in output.splitlines():
        match = re.search(
            r"^\s*(.+?)\s+train=([0-9.]+)\s+test=([0-9.]+)\s*$", line
        )
        if match:
            rows.append((match.group(1).strip(), float(match.group(2)), float(match.group(3))))
    return rows


def get_metrics(filename: str, ns: dict, output: str) -> list[tuple[str, str]]:
    if filename == "01_linreg.py":
        return [
            ("RMSE", f"{mean_squared_error(ns['y_te'], ns['pred']) ** 0.5:.3f}"),
            ("R²", f"{r2_score(ns['y_te'], ns['pred']):.3f}"),
            ("Hệ số", np.array2string(ns["model"].coef_.round(2))),
        ]
    if filename == "02_gradient_descent.py":
        mse = np.mean((ns["w"] * ns["x"] + ns["b"] - ns["y"]) ** 2)
        return [("MSE cuối", f"{mse:.3f}"), ("w", f"{ns['w']:.3f}"), ("b", f"{ns['b']:.3f}")]
    if filename == "03_logistic.py":
        return [
            ("Accuracy", f"{ns['clf'].score(ns['X_te'], ns['y_te']):.3f}"),
            ("Hệ số", f"{ns['clf'].coef_[0, 0]:.3f}"),
        ]
    if filename == "04_knn_scratch.py":
        return [("Accuracy (k=5)", f"{(ns['pred'] == ns['y_te']).mean():.3f}")]
    if filename == "05_tree.py":
        return [("Accuracy", f"{ns['tree'].score(ns['X_te'], ns['y_te']):.3f}")]
    if filename == "06_kmeans_scratch.py":
        return [
            ("Số vòng lặp", str(ns["it"] + 1)),
            ("Kích thước cụm", " / ".join(map(str, np.bincount(ns["lab"])))),
        ]
    if filename == "07_qlearning.py":
        return [
            ("Số episode", "2000"),
            ("Giá trị Q lớn nhất", f"{ns['Q'].max():.2f}"),
        ]
    if filename == "08_perceptron.py":
        rows = re.findall(r"(AND|OR|XOR):.*?accuracy=([0-9.]+)", output)
        return [(f"Accuracy {name}", value) for name, value in rows]
    if filename == "09_forward_backward.py":
        return [("Xác suất đầu ra", f"{ns['p']:.3f}"), ("Loss", f"{ns['L']:.3f}")]
    if filename == "10_mlp_scratch.py":
        return [
            ("MSE", f"{np.mean((ns['p'] - ns['y']) ** 2):.4f}"),
            ("Accuracy XOR", f"{((ns['p'] >= 0.5) == (ns['y'] >= 0.5)).mean():.3f}"),
        ]
    if filename == "11_moons.py":
        return [
            (f"Test · {name}", f"{model.score(ns['X_te'], ns['y_te']):.3f}")
            for name, model in ns["models"].items()
        ]
    if filename == "12_digits.py":
        return [
            ("Accuracy train", f"{ns['mlp'].score(ns['X_tr'], ns['y_tr']):.3f}"),
            ("Accuracy test", f"{ns['mlp'].score(ns['X_te'], ns['y_te']):.3f}"),
        ]
    if filename == "13_conv.py":
        return [
            ("Kích thước ảnh", str(ns["img"].shape)),
            ("Kích thước đầu ra", str(ns["out"].shape)),
        ]
    if filename == "14_regularization.py":
        return [(f"Test · {name}", f"{test:.3f}") for name, _, test in parse_accuracy_lines(output)]
    return []


def plot_iris(ns: dict, title: str) -> plt.Figure:
    features = np.asarray(ns["X"])
    test_features = np.asarray(ns["X_te"])
    fig, ax = plt.subplots()
    scatter = ax.scatter(features[:, 2], features[:, 3], c=ns["y"], cmap="viridis", alpha=0.75)
    ax.scatter(
        test_features[:, 2],
        test_features[:, 3],
        facecolors="none",
        edgecolors="black",
        label="Tập kiểm tra",
    )
    ax.set(xlabel="Chiều dài cánh hoa", ylabel="Chiều rộng cánh hoa", title=title)
    ax.legend()
    fig.colorbar(scatter, ax=ax, label="Nhãn thật")
    return fig


def create_plot(filename: str, ns: dict, output: str) -> plt.Figure:
    if filename == "01_linreg.py":
        df = pd.read_csv(DATA_DIR / "diem_thi.csv")
        hours = np.linspace(df["gio_hoc"].min(), df["gio_hoc"].max(), 100)
        line = pd.DataFrame(
            {"gio_hoc": hours, "so_buoi_vang": np.full_like(hours, df["so_buoi_vang"].mean())}
        )
        fig, ax = plt.subplots()
        ax.scatter(df["gio_hoc"], df["diem"], alpha=0.7, label="Dữ liệu")
        ax.plot(hours, ns["model"].predict(line), color="crimson", label="Dự đoán (số buổi vắng trung bình)")
        ax.set(xlabel="Giờ học", ylabel="Điểm", title="Hồi quy tuyến tính")
        ax.legend()
        return fig

    if filename == "02_gradient_descent.py":
        fig, ax = plt.subplots()
        ax.scatter(ns["x"], ns["y"], alpha=0.7, label="Dữ liệu")
        xs = np.linspace(ns["x"].min(), ns["x"].max(), 100)
        ax.plot(xs, ns["w"] * xs + ns["b"], color="crimson", label="Đường đã học")
        ax.set(xlabel="Giờ học", ylabel="Điểm", title="Gradient descent")
        ax.legend()
        return fig

    if filename == "03_logistic.py":
        hours = np.linspace(0, 9, 200).reshape(-1, 1)
        fig, ax = plt.subplots()
        ax.scatter(ns["X_te"].ravel(), ns["y_te"], alpha=0.7, label="Tập kiểm tra")
        ax.plot(hours.ravel(), ns["clf"].predict_proba(hours)[:, 1], color="crimson", label="P(đậu)")
        ax.set(xlabel="Giờ học", ylabel="Xác suất / nhãn", ylim=(-0.05, 1.05), title="Hồi quy logistic")
        ax.legend()
        return fig

    if filename in ("04_knn_scratch.py", "05_tree.py"):
        return plot_iris(ns, "Iris · chiều dài và chiều rộng cánh hoa")

    if filename == "06_kmeans_scratch.py":
        fig, ax = plt.subplots()
        scatter = ax.scatter(ns["X"][:, 0], ns["X"][:, 1], c=ns["lab"], cmap="viridis", alpha=0.75)
        ax.scatter(ns["C"][:, 0], ns["C"][:, 1], marker="X", s=180, c="red", label="Tâm cụm")
        ax.set(xlabel="Thu nhập", ylabel="Điểm chi tiêu", title="Phân cụm khách hàng")
        ax.legend()
        fig.colorbar(scatter, ax=ax, label="Cụm")
        return fig

    if filename == "07_qlearning.py":
        fig, ax = plt.subplots()
        ax.imshow(np.zeros((ns["n"], ns["n"])), cmap="Blues", vmin=0, vmax=1)
        arrows = "^v<>"
        for r in range(ns["n"]):
            for c in range(ns["n"]):
                state = (r, c)
                label = "G" if state == ns["goal"] else "X" if state == ns["trap"] else arrows[ns["Q"][state].argmax()]
                ax.text(c, r, label, ha="center", va="center", fontsize=18)
        ax.set(title="Chính sách Q-learning", xticks=range(ns["n"]), yticks=range(ns["n"]))
        return fig

    if filename == "08_perceptron.py":
        rows = re.findall(r"(AND|OR|XOR):.*?accuracy=([0-9.]+)", output)
        names = [name for name, _ in rows]
        scores = [float(score) for _, score in rows]
        fig, ax = plt.subplots()
        bars = ax.bar(names, scores, color=["#4c78a8", "#59a14f", "#e15759"])
        ax.bar_label(bars, fmt="%.2f")
        ax.set(ylim=(0, 1.05), ylabel="Accuracy", title="Perceptron trên các cổng logic")
        return fig

    if filename == "09_forward_backward.py":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
        ax1.bar(["W2[0]", "W2[1]"], ns["dW2"], color="#4c78a8")
        image = ax2.imshow(ns["dW1"], cmap="coolwarm", aspect="auto")
        ax2.set(title="Gradient dL/dW1", xlabel="Neuron ẩn", ylabel="Đầu vào")
        fig.colorbar(image, ax=ax2)
        ax1.set(title="Gradient dL/dW2", ylabel="Gradient")
        return fig

    if filename == "10_mlp_scratch.py":
        fig, ax = plt.subplots()
        probabilities = ns["p"].ravel()
        colors = ["#4c78a8" if target < 0.5 else "#e15759" for target in ns["y"].ravel()]
        bars = ax.bar(range(len(probabilities)), probabilities, color=colors)
        ax.bar_label(bars, fmt="%.2f")
        ax.axhline(0.5, color="black", linestyle="--")
        ax.set(
            xticks=range(len(probabilities)),
            xticklabels=[str(row.tolist()) for row in ns["X"]],
            ylim=(0, 1.05),
            ylabel="P(XOR = 1)",
            title="MLP tự cài đặt · XOR",
        )
        return fig

    if filename == "11_moons.py":
        model_name = st.selectbox("Mô hình để vẽ", list(ns["models"]), key="moon-model")
        model = ns["models"][model_name]
        x_min, x_max = ns["X"][:, 0].min() - 0.5, ns["X"][:, 0].max() + 0.5
        y_min, y_max = ns["X"][:, 1].min() - 0.5, ns["X"][:, 1].max() + 0.5
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, 160), np.linspace(y_min, y_max, 160))
        grid = np.c_[xx.ravel(), yy.ravel()]
        fig, ax = plt.subplots()
        ax.contourf(xx, yy, model.predict(grid).reshape(xx.shape), alpha=0.25, cmap="coolwarm")
        scatter = ax.scatter(ns["X_te"][:, 0], ns["X_te"][:, 1], c=ns["y_te"], cmap="coolwarm", edgecolors="black")
        ax.set(title=f"Phân loại Moons · {model_name}", xlabel="Đặc trưng 1", ylabel="Đặc trưng 2")
        fig.colorbar(scatter, ax=ax, label="Nhãn thật")
        return fig

    if filename == "12_digits.py":
        predictions = ns["mlp"].predict(ns["X_te"])
        matrix = confusion_matrix(ns["y_te"], predictions)
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(
            title="Ma trận nhầm lẫn · tập kiểm tra",
            xlabel="Nhãn dự đoán",
            ylabel="Nhãn thật",
            xticks=range(10),
            yticks=range(10),
        )
        fig.colorbar(image, ax=ax)
        return fig

    if filename == "13_conv.py":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
        ax1.imshow(ns["img"], cmap="gray")
        ax1.set(title="Ảnh đầu vào 8×8")
        image = ax2.imshow(ns["out"], cmap="coolwarm")
        ax2.set(title="Đáp ứng Sobel 6×6")
        fig.colorbar(image, ax=ax2)
        return fig

    if filename == "14_regularization.py":
        rows = parse_accuracy_lines(output)
        names = [name for name, _, _ in rows]
        train_scores = [train for _, train, _ in rows]
        test_scores = [test for _, _, test in rows]
        positions = np.arange(len(names))
        fig, ax = plt.subplots()
        ax.bar(positions - 0.18, train_scores, width=0.36, label="Train")
        ax.bar(positions + 0.18, test_scores, width=0.36, label="Test")
        ax.set(xticks=positions, xticklabels=names, ylim=(0, 1.05), ylabel="Accuracy", title="Ảnh hưởng của điều chuẩn")
        ax.tick_params(axis="x", labelrotation=15)
        ax.legend()
        return fig

    raise ValueError(f"Không có biểu đồ cho bài {filename}")


st.set_page_config(page_title="AI2010 · Bài thực hành", page_icon="📊", layout="wide")
st.title("AI2010 · Bài thực hành học máy")
st.caption("Chọn một bài ở thanh bên, chạy script gốc và xem kết quả cùng biểu đồ.")

with st.sidebar:
    st.header("Danh sách bài")
    filename = st.selectbox(
        "Chọn bài thực hành",
        list(LESSONS),
        format_func=lambda item: LESSONS[item],
    )
    run_clicked = st.button("Chạy bài này", type="primary", use_container_width=True)

st.subheader(LESSONS[filename])
script_path = CODE_DIR / filename

if run_clicked:
    with st.spinner("Đang chạy script..."):
        namespace, console_output = execute_lesson(filename)
    st.session_state.setdefault("lesson_results", {})[filename] = (namespace, console_output)

result = st.session_state.get("lesson_results", {}).get(filename)
if result is None:
    st.info("Nhấn **Chạy bài này** ở thanh bên để thực thi script và tạo biểu đồ.")
else:
    namespace, console_output = result
    metrics = get_metrics(filename, namespace, console_output)
    if metrics:
        columns = st.columns(min(len(metrics), 4))
        for index, (label, value) in enumerate(metrics):
            columns[index % len(columns)].metric(label, value)

    st.pyplot(create_plot(filename, namespace, console_output), width="stretch")
    with st.expander("Kết quả terminal"):
        st.code(console_output or "(Script không in nội dung ra terminal.)", language="text")

with st.expander("Mã nguồn của bài"):
    st.code(script_path.read_text(encoding="utf-8"), language="python")
