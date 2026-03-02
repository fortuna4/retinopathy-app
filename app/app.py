import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import model_from_json
import joblib


# Загрузка модели из JSON и весов
@st.cache_resource
def load_model():
    # Загружаем архитектуру из JSON
    with open('retinopathy_model.json', 'r') as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json)
    # Загружаем веса
    model.load_weights('retinopathy_weights.weights.h5')
    return model


# Загрузка scaler
@st.cache_resource
def load_scaler():
    return joblib.load('scaler.save')


# Загружаем модель и scaler
model = load_model()
scaler = load_scaler()

# Настройка страницы
st.set_page_config(page_title="Диабетическая ретинопатия", page_icon="🩺")
st.title("🩺 Скрининг диабетической ретинопатии")
st.write("Отметьте наличие следующих признаков (по данным изображений глазного дна):")

# Создаём 19 чекбоксов (признаки без названий)
features = []
for i in range(19):
    val = st.checkbox(f"Признак {i + 1}", key=f"f{i}")
    features.append(1 if val else 0)

# Кнопка для предсказания
if st.button("Оценить риск"):
    # Преобразуем входные данные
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