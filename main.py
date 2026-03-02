import arff
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

import matplotlib
matplotlib.use('Agg')  # для сохранения графиков без GUI

print("Текущая рабочая директория:", os.getcwd())

# ==================== ЗАГРУЗКА ДАННЫХ ====================
file_path = 'retinopathy_project/data/messidor_features.arff'

with open(file_path, 'r') as f:
    data = arff.load(f)

columns = [attr[0] for attr in data['attributes']]
rows = data['data']
df = pd.DataFrame(rows, columns=columns)

print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.describe())

# ==================== ПОДГОТОВКА ДАННЫХ ====================
target_col = df.columns[-1]
print("Колонки:", df.columns.tolist())
print(f"Целевая колонка: {target_col}")
print(df[target_col].value_counts())

# Преобразуем целевую колонку в целые числа
df[target_col] = df[target_col].astype(int)
print("После преобразования:")
print(df[target_col].value_counts())

# Визуализация распределения классов
sns.countplot(x=target_col, data=df)
plt.title('Распределение классов')
plt.savefig('class_distribution.png')
plt.close()

# Разделение на признаки и цель
X = df.drop(columns=[target_col]).values
y = df[target_col].values

# Разбиение на train, val, test
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Масштабирование
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Сохранение scaler
joblib.dump(scaler, 'scaler.save')

print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}, Test shape: {X_test.shape}")
print("Файлы в текущей папке:", os.listdir('.'))

# ==================== НЕЙРОСЕТЬ ====================
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# 1. Архитектура модели
model = keras.Sequential([
    layers.Input(shape=(19,)),  # 19 признаков
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')  # бинарная классификация
])

# 2. Компиляция
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy',
                       tf.keras.metrics.Precision(),
                       tf.keras.metrics.Recall()])

# 3. Колбэки
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
checkpoint = callbacks.ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)

# 4. Обучение
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    callbacks=[early_stop, checkpoint],
    verbose=1
)

# 5. Оценка на тесте
test_loss, test_acc, test_precision, test_recall = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_acc:.4f}")
print(f"Test Precision: {test_precision:.4f}")
print(f"Test Recall: {test_recall:.4f}")

# 6. F1-score
from sklearn.metrics import f1_score
y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int)
f1 = f1_score(y_test, y_pred)
print(f"Test F1-score: {f1:.4f}")

# ==================== СОХРАНЕНИЕ МОДЕЛИ (JSON + WEIGHTS) ====================
# Сохраняем архитектуру в JSON
model_json = model.to_json()
with open('retinopathy_model.json', 'w') as json_file:
    json_file.write(model_json)

# Сохраняем веса
model.save_weights('retinopathy_weights.weights.h5')

print("Модель сохранена как 'retinopathy_model.json' и 'retinopathy_weights.h5'")

# ==================== ГРАФИКИ ОБУЧЕНИЯ ====================
# График потерь
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss over epochs')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig('loss_plot.png')
plt.close()

# График точности
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy over epochs')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig('accuracy_plot.png')
plt.close()

print("Графики сохранены: loss_plot.png, accuracy_plot.png")
print("Файлы в папке после обучения:", os.listdir('.'))