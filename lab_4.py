import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.preprocessing import LabelEncoder
import warnings

warnings.filterwarnings('ignore')

df = pd.read_csv('train_processed.csv')

print("Размер датасета:", df.shape)
print("\nПервые 5 строк:")
print(df.head())
print("\nИнформация о данных:")
print(df.info())
print("\nПропущенные значения:")
print(df.isnull().sum())

# Заполнение пропусков в числовых столбцах медианой, в категориальных - модой
for column in df.columns:
    if df[column].dtype in ['float64', 'int64']:
        df[column].fillna(df[column].median(), inplace=True)
    else:
        df[column].fillna(df[column].mode()[0] if not df[column].mode().empty else 'Unknown', inplace=True)

label_encoders = {}
categorical_columns = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']

for col in categorical_columns:
    if col in df.columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le


df['Transported'] = df['Transported'].astype(int)


X = df.drop('Transported', axis=1)
y = df['Transported']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nРазмеры выборок:")
print(f"Тренировочная: {X_train.shape}")
print(f"Тестовая: {X_test.shape}")
print(f"Баланс классов в целевой переменной:")
print(y.value_counts(normalize=True))

# 2. Модель случайного леса с OOB оценкой
print("\n" + "=" * 50)
print("2. СЛУЧАЙНЫЙ ЛЕС")
print("=" * 50)

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    oob_score=True,
    random_state=42
)

rf_model.fit(X_train, y_train)

# OOB оценка
print(f"OOB Score: {rf_model.oob_score_:.4f}")

# Предсказания
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

print(f"Accuracy на тесте: {rf_model.score(X_test, y_test):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))

# Важность признаков
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nВажность признаков:")
print(feature_importance.head(10))

# 3. AdaBoost и Gradient Boosting
print("\n" + "=" * 50)
print("3. ADABOOST И ГРАДИЕНТНЫЙ БУСТИНГ")
print("=" * 50)

# AdaBoost
ada_model = AdaBoostClassifier(
    n_estimators=50,
    random_state=42
)

ada_model.fit(X_train, y_train)
y_pred_ada = ada_model.predict(X_test)
y_pred_proba_ada = ada_model.predict_proba(X_test)[:, 1]

print("ADABOOST:")
print(f"Accuracy: {ada_model.score(X_test, y_test):.4f}")
print(classification_report(y_test, y_pred_ada))

# Gradient Boosting
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.1,
    random_state=42
)

gb_model.fit(X_train, y_train)
y_pred_gb = gb_model.predict(X_test)
y_pred_proba_gb = gb_model.predict_proba(X_test)[:, 1]

print("GRADIENT BOOSTING:")
print(f"Accuracy: {gb_model.score(X_test, y_test):.4f}")
print(classification_report(y_test, y_pred_gb))

# 4. Оценка моделей и ROC-кривые
print("\n" + "=" * 50)
print("4. СРАВНЕНИЕ МОДЕЛЕЙ И ROC-КРИВЫЕ")
print("=" * 50)

# Сравнение метрик
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

models = {
    'Random Forest': (y_pred_rf, y_pred_proba_rf),
    'AdaBoost': (y_pred_ada, y_pred_proba_ada),
    'Gradient Boosting': (y_pred_gb, y_pred_proba_gb)
}

metrics_df = pd.DataFrame(columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'])

for name, (y_pred, y_pred_proba) in models.items():
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc_roc = roc_auc_score(y_test, y_pred_proba)

    metrics_df = pd.concat([metrics_df, pd.DataFrame({
        'Model': [name],
        'Accuracy': [accuracy],
        'Precision': [precision],
        'Recall': [recall],
        'F1-Score': [f1],
        'AUC-ROC': [auc_roc]
    })], ignore_index=True)

print("Сравнение метрик:")
print(metrics_df.round(4))

# Построение ROC-кривых
plt.figure(figsize=(12, 8))

colors = ['blue', 'green', 'red']
linestyles = ['-', '--', '-.']

for i, (name, (_, y_pred_proba)) in enumerate(models.items()):
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, color=colors[i], linestyle=linestyles[i],
             linewidth=2, label=f'{name} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=1)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC-кривые для моделей классификации')
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Матрицы ошибок
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, (name, (y_pred, _)) in enumerate(models.items()):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
    axes[i].set_title(f'Матрица ошибок: {name}')
    axes[i].set_xlabel('Предсказанный класс')
    axes[i].set_ylabel('Истинный класс')

plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Важность признаков для Random Forest
rf_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

axes[0].barh(rf_importance['feature'], rf_importance['importance'])
axes[0].set_title('Важность признаков: Random Forest')
axes[0].set_xlabel('Важность')

# Важность признаков для AdaBoost
ada_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': ada_model.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

axes[1].barh(ada_importance['feature'], ada_importance['importance'])
axes[1].set_title('Важность признаков: AdaBoost')
axes[1].set_xlabel('Важность')

# Важность признаков для Gradient Boosting
gb_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

axes[2].barh(gb_importance['feature'], gb_importance['importance'])
axes[2].set_title('Важность признаков: Gradient Boosting')
axes[2].set_xlabel('Важность')

plt.tight_layout()
plt.show()

# Вывод итоговых результатов
print("\n" + "=" * 50)
print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
print("=" * 50)

best_model = metrics_df.loc[metrics_df['AUC-ROC'].idxmax()]
print(f"Лучшая модель: {best_model['Model']}")
print(f"Лучший AUC-ROC: {best_model['AUC-ROC']:.4f}")
print(f"Лучшая Accuracy: {best_model['Accuracy']:.4f}")

# Анализ OOB ошибки для Random Forest
print(f"\nOOB Score для Random Forest: {rf_model.oob_score_:.4f}")
print("Это означает, что модель правильно классифицировала {:.2f}% OOB выборок".format(rf_model.oob_score_ * 100))