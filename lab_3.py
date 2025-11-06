import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, roc_curve, auc
from sklearn.metrics import confusion_matrix

# Загрузка данных
df = pd.read_csv('train_processed.csv')

# Просмотр информации о данных
print("Информация о датасете:")
print(df.info())
print("\nПервые 5 строк:")
print(df.head())
print("\nПропущенные значения:")
print(df.isnull().sum())

# Обработка пропущенных значений
# Для числовых признаков
numeric_columns = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
numeric_imputer = SimpleImputer(strategy='median')
df[numeric_columns] = numeric_imputer.fit_transform(df[numeric_columns])

# Для категориальных признаков
categorical_columns = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']
categorical_imputer = SimpleImputer(strategy='most_frequent')
df[categorical_columns] = categorical_imputer.fit_transform(df[categorical_columns])

# Кодирование категориальных переменных
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

print("\nПосле обработки пропущенных значений:")
print(df.isnull().sum())

# ЗАДАЧА РЕГРЕССИИ: Предсказание Age
print("\n" + "=" * 50)
print("ЗАДАЧА РЕГРЕССИИ: Предсказание Age")
print("=" * 50)

# Подготовка данных для регрессии
X_reg = df.drop(['Age', 'Transported'], axis=1)
y_reg = df['Age']

# Разделение на train/test
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Масштабирование признаков
scaler_reg = StandardScaler()
X_reg_train_scaled = scaler_reg.fit_transform(X_reg_train)
X_reg_test_scaled = scaler_reg.transform(X_reg_test)

# Обучение моделей регрессии
models_reg = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

results_reg = {}

for name, model in models_reg.items():
    # Обучение модели
    model.fit(X_reg_train_scaled, y_reg_train)

    # Предсказания
    y_reg_pred = model.predict(X_reg_test_scaled)

    # Оценка качества
    mse = mean_squared_error(y_reg_test, y_reg_pred)
    r2 = r2_score(y_reg_test, y_reg_pred)

    results_reg[name] = {
        'model': model,
        'mse': mse,
        'r2': r2,
        'predictions': y_reg_pred
    }

    print(f"\n{name}:")
    print(f"  MSE: {mse:.4f}")
    print(f"  R²: {r2:.4f}")

# Визуализация результатов регрессии
plt.figure(figsize=(15, 5))

# График 1: Сравнение предсказаний
plt.subplot(1, 3, 1)
for name, result in results_reg.items():
    plt.scatter(y_reg_test, result['predictions'], alpha=0.5, label=name)
plt.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], 'k--', lw=2)
plt.xlabel('Фактические значения')
plt.ylabel('Предсказанные значения')
plt.title('Сравнение моделей регрессии')
plt.legend()

# График 2: Ошибки предсказания
plt.subplot(1, 3, 2)
best_reg_name = max(results_reg.keys(), key=lambda x: results_reg[x]['r2'])
best_reg_pred = results_reg[best_reg_name]['predictions']
errors = y_reg_test - best_reg_pred
plt.hist(errors, bins=30, alpha=0.7)
plt.xlabel('Ошибка предсказания')
plt.ylabel('Частота')
plt.title('Распределение ошибок (лучшая модель)')

# График 3: Сравнение метрик
plt.subplot(1, 3, 3)
models_names = list(results_reg.keys())
r2_scores = [results_reg[name]['r2'] for name in models_names]
plt.bar(models_names, r2_scores, color=['skyblue', 'lightcoral'])
plt.ylabel('R² Score')
plt.title('Сравнение R² scores')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# ЗАДАЧА КЛАССИФИКАЦИИ: Предсказание Transported
print("\n" + "=" * 50)
print("ЗАДАЧА КЛАССИФИКАЦИИ: Предсказание Transported")
print("=" * 50)

# Подготовка данных для классификации
X_clf = df.drop('Transported', axis=1)
y_clf = df['Transported']

# Разделение на train/test
X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

# Масштабирование признаков
scaler_clf = StandardScaler()
X_clf_train_scaled = scaler_clf.fit_transform(X_clf_train)
X_clf_test_scaled = scaler_clf.transform(X_clf_test)

# Обучение моделей классификации
models_clf = {
    'Logistic Regression': LogisticRegression(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
}

results_clf = {}

for name, model in models_clf.items():
    # Обучение модели
    model.fit(X_clf_train_scaled, y_clf_train)

    # Предсказания
    y_clf_pred = model.predict(X_clf_test_scaled)
    y_clf_pred_proba = model.predict_proba(X_clf_test_scaled)[:, 1]

    # Оценка качества
    accuracy = accuracy_score(y_clf_test, y_clf_pred)

    results_clf[name] = {
        'model': model,
        'accuracy': accuracy,
        'predictions': y_clf_pred,
        'probabilities': y_clf_pred_proba
    }

    print(f"\n{name}:")
    print(f"  Accuracy: {accuracy:.4f}")
    print("  Classification Report:")
    print(classification_report(y_clf_test, y_clf_pred))

# ROC-кривая и AUC
plt.figure(figsize=(15, 5))

# График 1: ROC-кривые
plt.subplot(1, 3, 1)
for name, result in results_clf.items():
    fpr, tpr, _ = roc_curve(y_clf_test, result['probabilities'])
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.5)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые')
plt.legend(loc="lower right")

# График 2: Матрица ошибок для лучшей модели
plt.subplot(1, 3, 2)
best_clf_name = max(results_clf.keys(), key=lambda x: results_clf[x]['accuracy'])
best_clf_pred = results_clf[best_clf_name]['predictions']
cm = confusion_matrix(y_clf_test, best_clf_pred)

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Предсказанный класс')
plt.ylabel('Фактический класс')
plt.title(f'Матрица ошибок ({best_clf_name})')

# График 3: Сравнение точности
plt.subplot(1, 3, 3)
models_names = list(results_clf.keys())
accuracies = [results_clf[name]['accuracy'] for name in models_names]
plt.bar(models_names, accuracies, color=['lightgreen', 'orange'])
plt.ylabel('Accuracy')
plt.title('Сравнение точности моделей')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

# Анализ важности признаков для лучшей модели классификации
print("\n" + "=" * 50)
print("АНАЛИЗ ВАЖНОСТИ ПРИЗНАКОВ")
print("=" * 50)

best_clf_model = results_clf[best_clf_name]['model']

if hasattr(best_clf_model, 'feature_importances_'):
    feature_importance = pd.DataFrame({
        'feature': X_clf.columns,
        'importance': best_clf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("Важность признаков:")
    print(feature_importance)

    # Визуализация важности признаков
    plt.figure(figsize=(10, 6))
    sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
    plt.title('Топ-10 самых важных признаков')
    plt.tight_layout()
    plt.show()

# Дополнительный анализ для регрессии
print("\n" + "=" * 50)
print("ДОПОЛНИТЕЛЬНЫЙ АНАЛИЗ РЕГРЕССИИ")
print("=" * 50)

# Корреляция признаков с целевой переменной Age
correlation_with_age = df.corr()['Age'].sort_values(ascending=False)
print("Корреляция признаков с Age:")
print(correlation_with_age)

# Визуализация корреляций
plt.figure(figsize=(10, 6))
correlation_with_age.drop('Age').plot(kind='bar')
plt.title('Корреляция признаков с целевой переменной Age')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Сводка результатов
print("\n" + "=" * 50)
print("СВОДКА РЕЗУЛЬТАТОВ")
print("=" * 50)

print(f"Лучшая модель регрессии: {best_reg_name}")
print(f"  R²: {results_reg[best_reg_name]['r2']:.4f}")
print(f"  MSE: {results_reg[best_reg_name]['mse']:.4f}")

print(f"\nЛучшая модель классификации: {best_clf_name}")
print(f"  Accuracy: {results_clf[best_clf_name]['accuracy']:.4f}")

# Сохранение моделей (опционально)
import joblib

print("\nМодели успешно обучены и оценены!")