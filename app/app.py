import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import model_from_json
import joblib


# ==================== ЗАГРУЗКА МОДЕЛИ И SCALER ====================
@st.cache_resource
def load_model():
    with open('retinopathy_model.json', 'r') as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
    model.load_weights('retinopathy_weights.weights.h5')
    return model


@st.cache_resource
def load_scaler():
    return joblib.load('scaler.save')


model = load_model()
scaler = load_scaler()

# ==================== НАСТРОЙКА СТРАНИЦЫ ====================
st.set_page_config(page_title="Диабетическая ретинопатия", page_icon="🩺")
st.title("🩺 Скрининг диабетической ретинопатии")
st.write("Введите значения признаков, полученные при анализе изображений глазного дна:")

# ==================== ИНТЕРФЕЙС ВВОДА ====================
features = [0] * 19  # список для 19 признаков

### 1. Бинарные признаки (чекбоксы) — колонки 0, 1, 18
st.subheader("Бинарные признаки (отметьте, если признак присутствует):")

col1, col2, col3 = st.columns(3)
with col1:
    features[0] = 1 if st.checkbox("Признак 0", help="0 или 1") else 0
with col2:
    features[1] = 1 if st.checkbox("Признак 1", help="0 или 1") else 0
with col3:
    features[18] = 1 if st.checkbox("Признак 18", help="0 или 1") else 0

### 2. Целочисленные признаки (2–7)
st.subheader("Целочисленные признаки (введите целое число):")

# Точные диапазоны для признаков 2-7
int_ranges = [
    (1, 151),  # признак 2
    (1, 132),  # признак 3
    (1, 120),  # признак 4
    (1, 105),  # признак 5
    (1, 97),  # признак 6
    (1, 89)  # признак 7
]

cols_int = st.columns(6)
for i, col in enumerate(cols_int):
    idx = i + 2  # индекс признака 2..7
    min_val, max_val = int_ranges[i]
    # Берём среднее как значение по умолчанию
    default_val = (min_val + max_val) // 2
    features[idx] = col.number_input(
        f"Признак {idx}",
        min_value=min_val,
        max_value=max_val,
        value=default_val,
        step=1,
        key=f"int_{idx}"
    )

### 3. Вещественные признаки (8–17)
st.subheader("Вещественные признаки (введите число):")

# Точные диапазоны для признаков 8-17
float_ranges = [
    (0.349, 403.939),  # признак 8
    (0.0, 167.131),  # признак 9
    (0.0, 106.07),  # признак 10
    (0.0, 59.766),  # признак 11
    (0.0, 51.423),  # признак 12
    (0.0, 20.098),  # признак 13
    (0.0, 5.937),  # признак 14
    (0.0, 3.086),  # признак 15
    (0.367, 0.592),  # признак 16
    (0.0579, 0.219)  # признак 17
]

# Значения по умолчанию (середина диапазона)
float_defaults = [
    (0.349 + 403.939) / 2,
    (0.0 + 167.131) / 2,
    (0.0 + 106.07) / 2,
    (0.0 + 59.766) / 2,
    (0.0 + 51.423) / 2,
    (0.0 + 20.098) / 2,
    (0.0 + 5.937) / 2,
    (0.0 + 3.086) / 2,
    (0.367 + 0.592) / 2,
    (0.0579 + 0.219) / 2
]

# Создаём 5 рядов по 2 поля в каждом
for row in range(5):
    cols_float = st.columns(2)
    for j, col in enumerate(cols_float):
        idx = 8 + row * 2 + j  # индексы 8..17
        if idx > 17:
            break
        min_val, max_val = float_ranges[idx - 8]
        default_val = float_defaults[idx - 8]

        # Для маленьких диапазонов делаем более точный шаг
        if max_val - min_val < 1:
            step = 0.001
            format_str = "%.3f"
        elif max_val - min_val < 10:
            step = 0.01
            format_str = "%.2f"
        else:
            step = 0.1
            format_str = "%.1f"

        features[idx] = col.number_input(
            f"Признак {idx}",
            min_value=min_val,
            max_value=max_val,
            value=default_val,
            step=step,
            format=format_str,
            key=f"float_{idx}"
        )

# ==================== ПРЕДСКАЗАНИЕ ====================
if st.button("Оценить риск"):
    # Преобразуем в массив и масштабируем
    input_array = np.array([features])
    input_scaled = scaler.transform(input_array)

    # Предсказание
    prob = model.predict(input_scaled)[0][0]

    # Результат
    st.subheader("Результат:")
    if prob >= 0.5:
        st.error(f"🔴 Высокий риск ретинопатии (вероятность: {prob:.1%})")
    else:
        st.success(f"🟢 Низкий риск ретинопатии (вероятность: {prob:.1%})")

    st.info("Данный результат не является медицинским диагнозом. Обратитесь к специалисту.")

# ==================== ОТЛАДКА (можно убрать) ====================
with st.expander("Показать введённые значения"):
    st.write(features)