
import os
import gc
import json
import time
import threading
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import streamlit as st
import pandas as pd
import torch
from PIL import Image, ImageOps
import road_cnn as rc

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="UTH - Road Damage AI",
    page_icon="🛣️",
    layout="wide"
)

DEVICE = "cpu"
rc.SIZE = 512
torch.set_num_threads(2)

FAST = "Nhanh - EfficientNetV2S 512"
ENS = "Ensemble - EfficientNetV2S 512 + ResNet50"

LABELS = [
    "Bình thường",
    "Ổ gà",
    "Nứt dọc",
    "Nứt ngang"
]

required = [
    "EfficientNetV2S_512.pt",
    "ResNet50.pt",
    "ensemble.json",
    "comparison.csv"
]

missing = [
    name for name in required
    if not (ROOT / name).is_file()
]

if missing:
    st.error("Thiếu file: " + ", ".join(missing))
    st.stop()

spec = json.loads(
    (ROOT / "ensemble.json").read_text(
        encoding="utf-8"
    )
)

expected = [
    ("EfficientNetV2S 512",
     "EfficientNetV2S_512.pt", 0.75, False),
    ("ResNet50", "ResNet50.pt", 0.25, False)
]

actual = [
    (p["name"], p["checkpoint"],
     p["weight"], p["tta"])
    for p in spec["parts"]
]

if (
    spec["classes"] != rc.CLASSES
    or spec["image_size"] != 512
    or actual != expected
    or abs(spec["temperature"] -
           1.1832159566199232) > 1e-8
):
    st.error("Cấu hình Ensemble không đúng bản Final.")
    st.stop()

metrics = pd.read_csv(ROOT / "comparison.csv")

if len(metrics) != 11 or not (
    metrics["test_n"] == 651
).all():
    st.error("Bảng kết quả không đúng bản Final.")
    st.stop()


@st.cache_resource
def shared_resources():
    return {}, threading.Lock()


cache, lock = shared_resources()


def get_model(mode):
    if "ensemble" in cache:
        model = cache["ensemble"]
        return model if mode == ENS else model.members[0]

    if mode == FAST:
        if "fast" not in cache:
            cache["fast"] = rc.load_model(
                ROOT / "EfficientNetV2S_512.pt",
                DEVICE
            )
        return cache["fast"]

    cache.pop("fast", None)
    gc.collect()

    cache["ensemble"] = rc.load_model(
        ROOT / "ensemble.json",
        DEVICE
    )

    return cache["ensemble"]


def analyze(image, mode, explain):
    image = ImageOps.exif_transpose(image).convert("RGB")

    with lock:
        model = get_model(mode)
        model.eval()

        x = rc.transform()(image).unsqueeze(0)

        start = time.perf_counter()

        with torch.inference_mode():
            probs = (
                model(x)
                .float()
                .softmax(1)[0]
                .cpu()
                .numpy()
            )

        elapsed = (time.perf_counter() - start) * 1000

        idx = int(probs.argmax())
        overlay = None
        note = ""

        if explain:
            _, overlay, heat = rc.gradcam(
                model,
                image,
                DEVICE,
                target=idx
            )

            if not heat.any():
                note = "Grad-CAM không có kích hoạt dương."

    return probs, idx, elapsed, overlay, note


st.title("UTH - ROAD DAMAGE AI")

st.subheader(
    "Hệ thống nhận diện và phân loại "
    "hư hỏng mặt đường bộ"
)

st.caption(
    "Nhóm 8 | Trí tuệ nhân tạo và ứng dụng | CNN"
)

st.info("Máy chủ trực tuyến | Thiết bị suy luận: CPU")

tab1, tab2, tab3 = st.tabs([
    "Nhận diện hư hỏng",
    "Kết quả nghiên cứu",
    "Thông tin đề tài"
])

with tab1:
    left, right = st.columns(2)

    with left:
        uploaded = st.file_uploader(
            "Tải ảnh mặt đường",
            type=["jpg", "jpeg", "png", "webp"]
        )

        mode = st.radio(
            "Chế độ nhận diện",
            [FAST, ENS],
            index=0
        )

        explain = st.checkbox(
            "Hiển thị Grad-CAM",
            value=True
        )

        name = (
            "V3 Selected"
            if mode == ENS
            else "EfficientNetV2S 512"
        )

        r = metrics.loc[
            metrics.model == name
        ].iloc[0]

        st.markdown("**Kết quả Test trên 651 ảnh**")
        a, b = st.columns(2)
        a.metric("Accuracy", f"{r.accuracy:.2%}")
        b.metric("Macro F1", f"{r.macro_f1:.2%}")

        st.caption(
            f"ECE: {r.ece:.2%} | "
            f"Latency GPU T4: "
            f"{r.latency_median_ms:.2f} ms"
        )

        run = st.button(
            "PHÂN TÍCH ẢNH",
            type="primary",
            use_container_width=True
        )

    if run:
        if uploaded is None:
            st.warning("Vui lòng tải ảnh mặt đường.")
        else:
            try:
                image = Image.open(uploaded)

                if image.width * image.height > 40000000:
                    raise ValueError("Ảnh vượt quá 40 MP.")

                image = ImageOps.exif_transpose(
                    image
                ).convert("RGB")

                if max(image.size) > 1600:
                    image.thumbnail(
                        (1600, 1600),
                        Image.Resampling.LANCZOS
                    )
                    st.caption(
                        "Ảnh lớn được thu nhỏ trước "
                        "khi phân tích để tiết kiệm RAM."
                    )

                with st.spinner("Đang phân tích ảnh..."):
                    probs, idx, elapsed, overlay, note = analyze(
                        image, mode, explain
                    )

                with right:
                    st.success(
                        f"Kết quả: {LABELS[idx]}"
                    )

                    st.metric(
                        "Độ tin cậy",
                        f"{probs[idx]:.2%}"
                    )

                    st.markdown("**Xác suất 4 lớp**")

                    for label, p in zip(LABELS, probs):
                        st.write(f"{label}: {p:.2%}")
                        st.progress(float(p))

                    st.metric(
                        "Thời gian suy luận CPU",
                        f"{elapsed:.2f} ms"
                    )

                    if probs[idx] < 0.60:
                        st.warning(
                            "Độ tin cậy thấp, "
                            "cần kiểm tra thủ công."
                        )

                    st.caption(
                        "Độ tin cậy không bảo đảm "
                        "dự đoán đúng."
                    )

                    if idx == 0:
                        st.warning(
                            "Normal không đồng nghĩa "
                            "đường an toàn."
                        )

                    if note:
                        st.caption(note)

                c1, c2 = st.columns(2)

                with c1:
                    st.image(
                        image,
                        caption="Ảnh phân tích",
                        use_container_width=True
                    )

                with c2:
                    if overlay is not None:
                        st.image(
                            overlay,
                            caption="Grad-CAM",
                            use_container_width=True
                        )

                st.caption(
                    "Thời gian suy luận không bao gồm "
                    "nạp mô hình, tiền xử lý và Grad-CAM."
                )

                gc.collect()

            except Exception as e:
                st.error(f"Không thể phân tích ảnh: {e}")

    st.caption(
        "Grad-CAM chỉ giải thích vùng ảnh liên quan "
        "đến dự đoán, không thay thế kiểm định mặt đường."
    )

with tab2:
    st.header("So sánh 10 cấu hình CNN và Ensemble")
    st.caption("Tập Test đối chứng gồm 651 ảnh.")

    columns = [
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "latency_median_ms",
        "size_mb",
        "ece"
    ]

    table = metrics.sort_values(
        "macro_f1",
        ascending=False
    )[columns].copy()

    for col in [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "ece"
    ]:
        table[col] = table[col] * 100

    table["model"] = table["model"].replace(
        {"V3 Selected": "Ensemble"}
    )

    table.columns = [
        "Mô hình",
        "Accuracy (%)",
        "Precision (%)",
        "Recall (%)",
        "Macro F1 (%)",
        "Latency GPU T4 (ms)",
        "Dung lượng (MB)",
        "ECE (%)"
    ]

    st.dataframe(
        table.round(2),
        use_container_width=True,
        hide_index=True
    )

    st.bar_chart(
        table.set_index("Mô hình")[
            ["Accuracy (%)", "Macro F1 (%)"]
        ]
    )

    if (ROOT / "V3_Selected_confusion.png").exists():
        st.subheader("Ma trận nhầm lẫn")
        st.image(
            str(ROOT / "V3_Selected_confusion.png")
        )

    if (ROOT / "gradcam_examples.png").exists():
        st.subheader("Kết quả Grad-CAM")
        st.image(
            str(ROOT / "gradcam_examples.png")
        )

with tab3:
    st.header("Thông tin đề tài")

    st.markdown("""
    **Sử dụng thuật toán mạng nơ-ron tích chập
    để nhận diện và phân loại hư hỏng mặt đường bộ**

    - Trường Đại học Giao thông vận tải TP.HCM
    - Nhóm 8
    - Tổng dữ liệu: 5.880 ảnh
    - Train: 4.556 ảnh
    - Validation: 673 ảnh
    - Test: 651 ảnh
    - Ensemble: EfficientNetV2S 512 (75%)
      + ResNet50 (25%)
    - Macro F1 Validation: 80,63%
    - Macro F1 Test: 76,38%
    - Accuracy Test: 77,27%
    - Chưa có kiểm thử ngoài độc lập.
    """)
