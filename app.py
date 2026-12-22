"""Интерфейс BeeWatch: загрузка медиа, инференс, визуализация, CSV."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import altair as alt
import cv2
import streamlit as st

from beewatch.analytics import activity_report
from beewatch.assets import DEMO, MODEL, ensure_asset
from beewatch.detector import BeeDetector
from beewatch.media import analyze_samples, load_image, video_samples

st.set_page_config(page_title="BeeWatch · Мониторинг пчёл", page_icon="🐝", layout="wide")

@st.cache_resource
def model():
    return BeeDetector(ensure_asset(MODEL))

def activity_chart(df):
    """Показываем измерения, сглаживание, порог и отмеченные сигналы."""
    base = alt.Chart(df).encode(x=alt.X("time_s:Q", title="Время записи, с"))
    y = alt.Y("bee_count:Q", title="Видимые пчёлы в кадре", scale=alt.Scale(zero=True))
    measured = base.mark_line(point=True, color="#B77912").encode(
        y=y, tooltip=["time_s", "bee_count", "mean_confidence"])
    smooth = base.mark_line(color="#416A50", strokeWidth=2).encode(
        y=alt.Y("smooth_count:Q", title="Видимые пчёлы в кадре"))
    threshold = base.mark_line(color="#BC5542", strokeDash=[6, 4]).encode(
        y="drop_threshold:Q")
    flags = base.transform_filter(alt.datum.low_activity).mark_point(
        color="#BC5542", filled=True, size=110).encode(y=y)
    return (measured + smooth + threshold + flags).properties(height=320).interactive()

st.title("🐝 BeeWatch")
st.caption("Мониторинг активности медоносных пчёл • проектная практика МИФИ × Skillfactory")
st.markdown("Загрузите запись летка улья или фотографию. Модель найдёт пчёл, "
            "а для видео построит динамику числа видимых особей.")
st.sidebar.header("Настройки анализа")
confidence = st.sidebar.slider("Уверенность детекции", .10, .80, .35, .05,
                              help="Меньше порог — больше обнаружений и возможных ложных срабатываний.")
period = st.sidebar.slider("Интервал выборки видео, с", .25, 5., 1., .25)
base_n = st.sidebar.slider("Кадров для базового уровня", 3, 15, 5)
drop = st.sidebar.slider("Снижение от базы, %", 20, 80, 40, 5)
st.sidebar.caption("Сигнал: 3 последовательных измерения ниже порога. "
                   "Интервал длинных видео увеличивается для лимита 240 кадров.")
mode = st.radio("Источник", ["Демонстрационное видео", "Свой файл"], horizontal=True)
upload = None
if mode == "Свой файл":
    upload = st.file_uploader("Загрузите фото или видео", type=["jpg", "jpeg", "png", "mp4", "mov", "avi", "webm"])
    st.caption("До 100 МБ. Для лучшего результата снимайте леток с фиксированной камеры.")
else:
    st.caption("Видео из открытого архива Gratheon: 30 секунд наблюдения за летком. "
               "[Источник](https://gratheon.com/research/datasets/). Скачивается только при запуске.")
signature = (mode, sha256(upload.getvalue()).hexdigest() if upload else None,
             confidence, period, base_n, drop)
if st.button("Запустить анализ", type="primary", disabled=mode == "Свой файл" and upload is None):
    st.session_state.pop("result", None)
    temp_path = None
    status = st.empty()
    try:
        status.info("Подготовка модели (первый запуск скачивает веса)…")
        detector = model()
        is_image = bool(upload and Path(upload.name).suffix.lower() in {".jpg", ".jpeg", ".png"})
        if is_image:
            samples = [(0., load_image(upload.getvalue()))]
        elif upload:
            with NamedTemporaryFile(suffix=Path(upload.name).suffix, delete=False) as temp:
                temp.write(upload.getvalue())
                temp_path = Path(temp.name)
            samples = video_samples(temp_path, period)
        else:
            samples = video_samples(ensure_asset(DEMO), period)
        records, previews = analyze_samples(samples, detector, confidence,
            lambda n: status.info(f"Обработано кадров: {n}"))
        df = activity_report(records, base_n, drop / 100)
        st.session_state.result = (signature, df, previews, is_image)
        status.empty()
    except Exception as exc:
        status.empty()
        st.error(f"Не удалось выполнить анализ: {exc}")
        st.caption("Проверьте соединение и формат файла. Для офлайн-режима заранее скачайте "
                   "проверенные ресурсы по инструкции README.")
    finally:
        if temp_path:
            temp_path.unlink(missing_ok=True)

result = st.session_state.get("result")
if result is not None and result[0] == signature:
    _, df, previews, is_image = result
    st.divider()
    st.subheader("Результаты")
    if is_image:
        a, b = st.columns(2)
        a.metric("Обнаружено пчёл", int(df.bee_count.iloc[0]))
        v = df.mean_confidence.iloc[0]
        b.metric("Средняя уверенность", "—" if v is None or v != v else f"{v:.0%}")
    else:
        a, b, c, d = st.columns(4)
        a.metric("Кадров", len(df))
        b.metric("Среднее в кадре", f"{df.bee_count.mean():.1f}")
        c.metric("Максимум в кадре", int(df.bee_count.max()))
        d.metric("Измерений с сигналом", int(df.low_activity.sum()))
        if df.low_activity.any():
            st.warning("Зафиксировано снижение относительно начала записи. "
                       "Проверьте погоду, освещение, положение камеры и сам улей.")
        elif df.baseline.isna().all():
            st.info("Недостаточная или нулевая база для расчёта сигнала.")
        else:
            st.success("По заданному правилу устойчивого снижения не обнаружено.")
        st.altair_chart(activity_chart(df), use_container_width=True)
        st.caption("Золото — число детекций, зелёный — скользящее среднее по 3 кадрам, "
                   "красный пунктир — порог, красные точки — сигнал.")
    st.subheader("Кадры с рамками детекции")
    index = st.slider("Кадр предпросмотра", 1, len(previews), 1) - 1 if len(previews) > 1 else 0
    seconds, frame = previews[index]
    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), caption=f"{seconds:.2f} с • первые кадры выборки")
    with st.expander("Таблица измерений"):
        st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("Скачать CSV", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="beewatch_activity.csv", mime="text/csv")
elif result is not None:
    st.info("Параметры изменились. Запустите анализ заново.")
else:
    st.info("Выберите источник и нажмите «Запустить анализ».")
st.divider()
st.caption("Количество в кадре — косвенный показатель видимой активности. "
           "Одни и те же пчёлы могут встречаться повторно. "
           "BeeWatch не диагностирует гибель семьи, не считает популяцию и не измеряет опыление напрямую.")
