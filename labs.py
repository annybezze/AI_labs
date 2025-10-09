import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
import warnings

warnings.filterwarnings('ignore')

try:
    # 1. Вывести данные из датасета на экран
    print("=== 1. ВЫВОД ДАННЫХ ИЗ ДАТАСЕТА ===")
    df = pd.read_csv('train.csv')
    print("Первые 10 строк датасета:")
    print(df.head(10))
    print(f"\nРазмер датасета: {df.shape}")
    print(f"Столбцы: {list(df.columns)}")

    # 2. Получить количество пропущенных значений для каждого столбца
    print("\n=== 2. ПРОПУЩЕННЫЕ ЗНАЧЕНИЯ ===")
    missing_values = df.isnull().sum()
    print("Количество пропущенных значений по столбцам:")
    for column, count in missing_values.items():
        if count > 0:
            print(f"{column}: {count} пропущенных значений ({count / len(df) * 100:.2f}%)")

    # 3. Заполнить пропущенные значения
    print("\n=== 3. ЗАПОЛНЕНИЕ ПРОПУЩЕННЫХ ЗНАЧЕНИЙ ===")
    df_filled = df.copy()

    # Заполняем Age медианой (с проверкой)
    if 'Age' in df_filled.columns:
        age_median = df_filled['Age'].median()
        age_missing_before = df_filled['Age'].isnull().sum()
        df_filled['Age'].fillna(age_median, inplace=True)
        print(f"Заполнено {age_missing_before} пропусков в столбце Age медианой: {age_median:.2f}")
    else:
        print("Столбец 'Age' не найден в датасете")

    # Заполняем Embarked модой (с проверкой)
    if 'Embarked' in df_filled.columns:
        embarked_mode = df_filled['Embarked'].mode()[0] if not df_filled['Embarked'].mode().empty else 'S'
        embarked_missing_before = df_filled['Embarked'].isnull().sum()
        df_filled['Embarked'].fillna(embarked_mode, inplace=True)
        print(f"Заполнено {embarked_missing_before} пропусков в столбце Embarked модой: {embarked_mode}")
    else:
        print("Столбец 'Embarked' не найден в датасете")

    # Заполняем Cabin специальным значением (с проверкой)
    if 'Cabin' in df_filled.columns:
        cabin_missing_before = df_filled['Cabin'].isnull().sum()
        df_filled['Cabin'].fillna('Unknown', inplace=True)
        print(f"Заполнено {cabin_missing_before} пропусков в столбце Cabin значением 'Unknown'")
    else:
        print("Столбец 'Cabin' не найден в датасете")

    # Проверяем, что пропуски заполнены
    remaining_missing = df_filled.isnull().sum().sum()
    print(f"\nПропущенные значения после заполнения: {remaining_missing}")

    # 4. Провести нормализацию данных
    print("\n=== 4. НОРМАЛИЗАЦИЯ ДАННЫХ ===")

    # Выбираем числовые столбцы для нормализации (только существующие)
    numeric_columns = ['Age', 'Fare', 'SibSp', 'Parch']
    # Оставляем только те столбцы, которые существуют в датасете
    numeric_columns = [col for col in numeric_columns if col in df_filled.columns]

    if numeric_columns:
        scaler = MinMaxScaler()

        # Создаем копию для нормализованных данных
        df_normalized = df_filled.copy()

        # Нормализуем только числовые столбцы
        df_normalized[numeric_columns] = scaler.fit_transform(df_normalized[numeric_columns])

        print("Данные до нормализации (первые 5 строк):")
        print(df_filled[numeric_columns].head())
        print("\nДанные после нормализации (первые 5 строк):")
        print(df_normalized[numeric_columns].head())
    else:
        print("Нет числовых столбцов для нормализации")
        df_normalized = df_filled.copy()

    # 5. Преобразование категориальных данных
    print("\n=== 5. ПРЕОБРАЗОВАНИЕ КАТЕГОРИАЛЬНЫХ ДАННЫХ ===")

    df_final = df_normalized.copy()

    # Метод 1: One-Hot Encoding для столбцов с небольшим количеством категорий
    categorical_columns = ['Sex', 'Embarked', 'Pclass']
    # Оставляем только существующие столбцы
    categorical_columns = [col for col in categorical_columns if col in df_final.columns]

    if categorical_columns:
        # One-Hot Encoding
        df_encoded = pd.get_dummies(df_final, columns=categorical_columns, prefix=categorical_columns)
        print(f"После One-Hot Encoding количество столбцов: {df_encoded.shape[1]}")
    else:
        df_encoded = df_final.copy()
        print("Нет категориальных столбцов для One-Hot Encoding")

    # Метод 2: Label Encoding для столбцов с большим количеством категорий
    if 'Cabin' in df_encoded.columns:
        label_encoder = LabelEncoder()

        # Применяем Label Encoding к столбцу Cabin (только для первых букв)
        df_encoded['Cabin_encoded'] = df_encoded['Cabin'].apply(
            lambda x: str(x)[0] if pd.notna(x) and str(x) != 'Unknown' and str(x) != 'nan' else 'U'
        )

        # Проверяем, что есть данные для кодирования
        if df_encoded['Cabin_encoded'].nunique() > 0:
            df_encoded['Cabin_encoded'] = label_encoder.fit_transform(df_encoded['Cabin_encoded'])
            print(
                f"Применен Label Encoding к столбцу Cabin. Уникальных значений: {df_encoded['Cabin_encoded'].nunique()}")
        else:
            print("Нет данных для Label Encoding в столбце Cabin")
    else:
        print("Столбец 'Cabin' не найден для Label Encoding")

    # Удаляем исходные категориальные столбцы, которые были закодированы
    columns_to_drop = ['Name', 'Ticket', 'Cabin', 'PassengerId']
    # Удаляем только существующие столбцы
    columns_to_drop_existing = [col for col in columns_to_drop if col in df_encoded.columns]

    if columns_to_drop_existing:
        df_encoded = df_encoded.drop(columns=columns_to_drop_existing, errors='ignore')
        print(f"Удалены столбцы: {columns_to_drop_existing}")

    print(f"Итоговое количество столбцов после преобразований: {df_encoded.shape[1]}")
    print(f"Итоговый размер датасета: {df_encoded.shape}")

    # Выводим информацию о преобразованном датасете
    print("\n=== ИТОГОВЫЙ ДАТАСЕТ ===")
    print("Первые 5 строк итогового датасета:")
    print(df_encoded.head())

    print("\nИнформация о датасете:")
    print(df_encoded.info())

    # Дополнительная информация о преобразованиях
    print("\n=== СВОДКА ПРЕОБРАЗОВАНИЙ ===")
    print(f"Исходный размер: {df.shape}")
    print(f"После заполнения пропусков: {df_filled.shape}")
    print(f"После нормализации: {df_normalized.shape}")
    print(f"После кодирования категориальных переменных: {df_encoded.shape}")
    print(f"Итоговые столбцы: {list(df_encoded.columns)}")

except FileNotFoundError:
    print("ОШИБКА: Файл 'train.csv' не найден!")
    print("Убедитесь, что:")
    print("1. Файл находится в той же папке, что и ваш скрипт")
    print("2. Имя файла написано правильно (чувствительно к регистру)")
    print("3. Файл имеет расширение .csv")

except KeyError as e:
    print(f"ОШИБКА: Столбец не найден - {e}")
    print("Доступные столбцы в вашем датасете:")
    if 'df' in locals():
        print(list(df.columns))
    else:
        print("Не удалось загрузить датасет для проверки столбцов")

except Exception as e:
    print(f"ОШИБКА: {e}")
    print(f"Тип ошибки: {type(e).__name__}")

    # Дополнительная информация для отладки
    if 'df' in locals():
        print(f"Размер датасета: {df.shape}")
        print(f"Столбцы: {list(df.columns)}")