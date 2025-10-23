import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (10, 6)


def load_and_preprocess_data(file_path):
    df = pd.read_csv(file_path)
    print(f"Исходный размер датасета: {df.shape}")

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)

    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    for col in cat_cols:
        mode_val = df[col].mode()[0]
        df[col].fillna(mode_val, inplace=True)


    cols_to_normalize = ['Age', 'Fare', 'SibSp', 'Parch', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
    cols_to_normalize = [col for col in cols_to_normalize if col in df.columns]

    scaler = MinMaxScaler()
    if cols_to_normalize:
        df[cols_to_normalize] = scaler.fit_transform(df[cols_to_normalize])
        print("Применена нормализация к числовым столбцам")


    cat_features = ['Sex', 'Embarked', 'Pclass']
    cat_features = [col for col in cat_features if col in df.columns]
    df = pd.get_dummies(df, columns=cat_features, prefix=cat_features)


    if 'Cabin' in df.columns:
        le = LabelEncoder()
        df['Cabin_encoded'] = df['Cabin'].apply(lambda x: str(x)[0] if str(x) != 'Unknown' else 'U')
        df['Cabin_encoded'] = le.fit_transform(df['Cabin_encoded'])


    cols_to_drop = ['Name', 'Ticket', 'Cabin', 'PassengerId']
    cols_to_drop = [col for col in cols_to_drop if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    print(f"Итоговый размер датасета после подготовки: {df.shape}")
    return df


def train_regression(df):
    if 'RoomService' not in df.columns:
        print("Регрессия пропущена - столбец 'RoomService' отсутствует")
        return None
    X = df.drop(columns=['RoomService', 'Transported'], errors='ignore')
    X = X.select_dtypes(include=[np.number])
    y = df['RoomService']


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True)


    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    mae = np.mean(np.abs(y_test - y_pred))

    print("\n--- РЕГРЕССИЯ (Linear Regression) ---")
    print(f"RMSE: {rmse:.4f}")
    print(f"R²: {r2:.4f}")
    print(f"MAE: {mae:.4f}")


    cv_scores = cross_val_score(lr, X, y, cv=5, scoring='r2')
    print(f"R² кросс-валидация: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")


    if r2 < 0.6:
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        y_rf_pred = rf.predict(X_test)

        rf_rmse = np.sqrt(mean_squared_error(y_test, y_rf_pred))
        rf_r2 = r2_score(y_test, y_rf_pred)
        rf_mae = np.mean(np.abs(y_test - y_rf_pred))

        print("\n--- РЕГРЕССИЯ (RandomForest Regressor) ---")
        print(f"RMSE: {rf_rmse:.4f}")
        print(f"R²: {rf_r2:.4f}")
        print(f"MAE: {rf_mae:.4f}")
        print(f"Улучшение R²: {rf_r2 - r2:.4f}")

        feature_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
        print("\nТоп-5 важных признаков:")
        print(feature_importance.head())

        return {'LinearRegression': (r2, rmse, mae), 'RandomForest': (rf_r2, rf_rmse, rf_mae), 'model_rf': rf, 'X_test': X_test, 'y_test': y_test}

    return {'LinearRegression': (r2, rmse, mae), 'model_lr': lr, 'X_test': X_test, 'y_test': y_test}


def train_classification(df):
    if 'Transported' not in df.columns:
        print("Классификация пропущена - столбец 'Transported' отсутствует")
        return None

    X = df.drop(columns=['Transported'])
    y = df['Transported'].astype(int)


    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y, shuffle=True)


    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    conf_mat = confusion_matrix(y_test, y_pred)
    class_rep = classification_report(y_test, y_pred)

    print("\n--- КЛАССИФИКАЦИЯ (Logistic Regression) ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("Матрица ошибок:")
    print(conf_mat)
    print("Отчет по классификации:")
    print(class_rep)


    cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
    print(f"Accuracy кросс-валидация: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")


    if accuracy < 0.8:
        rf_clf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_clf.fit(X_train, y_train)
        y_rf_pred = rf_clf.predict(X_test)

        rf_accuracy = accuracy_score(y_test, y_rf_pred)
        rf_conf_mat = confusion_matrix(y_test, y_rf_pred)

        print("\n--- КЛАССИФИКАЦИЯ (RandomForest Classifier) ---")
        print(f"Accuracy: {rf_accuracy:.4f}")
        print("Матрица ошибок:")
        print(rf_conf_mat)
        print(f"Улучшение точности: {rf_accuracy - accuracy:.4f}")

        feature_importance = pd.Series(rf_clf.feature_importances_, index=X.columns).sort_values(ascending=False)
        print("\nТоп-5 важных признаков:")
        print(feature_importance.head())

        return {'LogisticRegression': accuracy, 'RandomForest': rf_accuracy, 'model_rf': rf_clf, 'X_test': X_test, 'y_test': y_test, 'conf_mat': rf_conf_mat}

    return {'LogisticRegression': accuracy, 'model_lr': clf, 'X_test': X_test, 'y_test': y_test, 'conf_mat': conf_mat}


def plot_results(reg_results, clf_results):
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))


    if clf_results is not None:
        cm = clf_results.get('conf_mat')
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Not Transported', 'Transported'],
                    yticklabels=['Not Transported', 'Transported'], ax=axes[0, 0])
        axes[0, 0].set_title('Матрица ошибок (Классификация)')
        axes[0, 0].set_xlabel('Предсказанные')
        axes[0, 0].set_ylabel('Фактические')
    else:
        axes[0, 0].text(0.5, 0.5, "Классификация не выполнена", ha='center', va='center')
        axes[0, 0].axis('off')


    if clf_results is not None and 'model_rf' in clf_results:
        importances = pd.Series(clf_results['model_rf'].feature_importances_, index=clf_results['X_test'].columns)
        importances = importances.sort_values(ascending=False).head(8)
        sns.barplot(x=importances.values, y=importances.index, ax=axes[0, 1], palette='viridis')
        axes[0, 1].set_title('Топ-8 признаков (Классификация)')
        axes[0, 1].set_xlabel('Важность')
    else:
        axes[0, 1].text(0.5, 0.5, "Нет данных для важности признаков", ha='center', va='center')
        axes[0, 1].axis('off')


    if reg_results is not None:
        models = []
        scores = []
        if 'LinearRegression' in reg_results:
            models.append('Linear Regression')
            scores.append(reg_results['LinearRegression'][0])
        if 'RandomForest' in reg_results:
            models.append('Random Forest')
            scores.append(reg_results['RandomForest'][0])

        bars = axes[1, 0].bar(models, scores, color=['skyblue', 'lightcoral'][:len(models)])
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].set_title('R² для моделей регрессии')
        for bar, score in zip(bars, scores):
            axes[1, 0].text(bar.get_x() + bar.get_width() / 2, score + 0.02, f'{score:.3f}', ha='center')

    else:
        axes[1, 0].text(0.5, 0.5, "Регрессия не выполнена", ha='center', va='center')
        axes[1, 0].axis('off')


    if clf_results is not None:
        models = []
        scores = []
        models.append('Logistic Regression')
        scores.append(clf_results.get('LogisticRegression', 0))
        if 'RandomForest' in clf_results:
            models.append('Random Forest')
            scores.append(clf_results['RandomForest'])

        bars = axes[1, 1].bar(models, scores, color=['lightgreen', 'gold'][:len(models)])
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_title('Accuracy для моделей классификации')
        for bar, score in zip(bars, scores):
            axes[1, 1].text(bar.get_x() + bar.get_width() / 2, score + 0.02, f'{score:.3f}', ha='center')
    else:
        axes[1, 1].text(0.5, 0.5, "Классификация не выполнена", ha='center', va='center')
        axes[1, 1].axis('off')

    plt.tight_layout()
    plt.show()


def main():
    try:
        df = load_and_preprocess_data('train.csv')

        reg_results = train_regression(df)
        clf_results = train_classification(df)

        plot_results(reg_results, clf_results)

    except FileNotFoundError:
        print("Ошибка: файл 'train.csv' не найден.")
    except KeyError as e:
        print(f"Ошибка: отсутствует столбец - {e}")
    except Exception as e:
        print(f"Произошла ошибка: {e}")


if __name__ == "__main__":
    main()