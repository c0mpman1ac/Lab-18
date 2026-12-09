import sys
import platform
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, classification_report, ConfusionMatrixDisplay, confusion_matrix
from sklearn.inspection import permutation_importance
from sklearn.base import clone

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
print('Python:', sys.version.split()[0], '| sklearn:', sklearn.__version__)

# Задание 1. Паспорт проекта (текстом, см. ниже)

# Задание 2. Данные и EDA
print("\nЗадание 2: Загрузка данных и EDA")
df = pd.read_csv('creditcard_preprocessed.csv').dropna()

# Генерация искусственных аномалий для сбалансированности (как в ЛР 14-17)
df_normal = df[df['Class'] == 0].sample(n=10000, random_state=SEED)
df_fraud = df_normal.sample(n=1000, random_state=SEED).copy()
for idx in df_fraud.index:
    cols = df.columns.drop('Class')
    feats = pd.Series(cols).sample(5).values
    for feat in feats:
        df_fraud.loc[idx, feat] = df_fraud.loc[idx, feat] * 10 + 5
df_fraud['Class'] = 1
df = pd.concat([df_normal, df_fraud]).sample(frac=1, random_state=SEED).reset_index(drop=True)
TARGET = 'Class'

print('Форма:', df.shape)
print('Пропуски:', df.isna().sum().sum())
print('Дубликаты:', df.duplicated().sum())
print('Баланс классов:\n', df[TARGET].value_counts(normalize=True))

# Графики EDA
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# График 1: Баланс классов
df[TARGET].value_counts().plot(kind='bar', ax=axes[0])
axes[0].set_title('Баланс классов')

# График 2: Распределение Amount
df['Amount'].hist(bins=30, ax=axes[1])
axes[1].set_title('Распределение Amount')

# График 3: Тепловая карта корреляций
sns.heatmap(df[['Time', 'Amount', 'V1', 'V2', TARGET]].corr(), ax=axes[2], cmap='coolwarm', annot=True)
axes[2].set_title('Корреляции')

plt.tight_layout()
plt.show()

# Задание 3. Разбиение train / val / test
print("\nЗадание 3: Разбиение данных")
X = df.drop(columns=[TARGET])
y = df[TARGET]

X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED) #тест
X_train, X_val, y_train, y_val = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=SEED) # валидация
print(f'train/val/test: {len(X_train)}/{len(X_val)}/{len(X_test)}')

# Задание 4. Baseline и основная модель
print("\nЗадание 4: Обучение моделей")
models = {
    'LogReg (baseline)': make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight='balanced', random_state=SEED)), # C= если надо, по умолчанию 1
    'RandomForest': make_pipeline(
        SimpleImputer(strategy='median'),
        RandomForestClassifier(n_estimators=150, class_weight='balanced', random_state=SEED)) # количество деревьев и если надо добавить max_depth=
}

rows = []
for name, m in models.items():
    m.fit(X_train, y_train)
    p = m.predict(X_val)
    rows.append({'Модель': name,
                 'F1_val': f1_score(y_val, p),
                 'Precision_val': precision_score(y_val, p),
                 'Recall_val': recall_score(y_val, p)})
comparison = pd.DataFrame(rows).sort_values('F1_val', ascending=False)
print(comparison)

# Задание 5. Три эксперимента
print("\nЗадание 5: Эксперименты")
# Эксперимент 1: max_depth RandomForest
exp1 = []
for depth in [3, 6, 10, None]:
    m = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=100, max_depth=depth, class_weight='balanced', random_state=SEED))
    m.fit(X_train, y_train)
    exp1.append({'max_depth': str(depth), 'F1_val': f1_score(y_val, m.predict(X_val))})
print("Эксперимент 1 (max_depth):")
print(pd.DataFrame(exp1))

# Эксперимент 2: количество деревьев
exp2 = []
for n_est in [50, 150, 300]:
    m = make_pipeline(SimpleImputer(strategy='median'), RandomForestClassifier(n_estimators=n_est, class_weight='balanced', random_state=SEED))
    m.fit(X_train, y_train)
    exp2.append({'n_estimators': n_est, 'F1_val': f1_score(y_val, m.predict(X_val))})
print("Эксперимент 2 (n_estimators):")
print(pd.DataFrame(exp2))

# Эксперимент 3: Регуляризация Логистической регрессии
exp3 = []
for c_val in [0.1, 1.0, 10.0]:
    m = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=c_val, max_iter=2000, class_weight='balanced', random_state=SEED))
    m.fit(X_train, y_train)
    exp3.append({'C': c_val, 'F1_val': f1_score(y_val, m.predict(X_val))})
print("Эксперимент 3 (C для LogReg):")
print(pd.DataFrame(exp3))

# Задание 6. Финальная оценка
print("\nЗадание 6: Финальная оценка на тесте")
best_name = comparison.iloc[0]['Модель']
final_model = clone(models[best_name]).fit(X_dev, y_dev)
test_pred = final_model.predict(X_test)

print('Выбрана модель:', best_name)
print(classification_report(y_test, test_pred, zero_division=0))
ConfusionMatrixDisplay.from_predictions(y_test, test_pred, cmap='Blues')
plt.title('Матрица ошибок (Тест)')
plt.show()

# Задание 7. Анализ сложных случаев
print("\nЗадание 7: Анализ ошибок")
err_mask = y_test.to_numpy() != test_pred
errors = X_test.loc[err_mask].copy()
errors['Истина'] = y_test.loc[errors.index]
errors['Прогноз'] = test_pred[err_mask]
print(errors.head(5)[['Amount', 'V1', 'V2', 'Истина', 'Прогноз']])

# Задание 8. Объяснимость
print("\nЗадание 8: Объяснимость")
interpret_model = clone(models[best_name]).fit(X_train, y_train)
imp = permutation_importance(interpret_model, X_val, y_val, n_repeats=3, random_state=SEED, scoring='f1')
imp_s = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False).head(10)
print("Топ-10 важных признаков:")
print(imp_s)

# Задание 9. Интерактивная демонстрация
print("\nЗадание 9: Интерактив")
def predict_transaction(input_dict):
    df_row = pd.DataFrame([input_dict])[X.columns]
    pred = final_model.predict(df_row)[0]
    prob = final_model.predict_proba(df_row)[0][1]
    return pred, prob

# Задание 10. Проверки (10 штук)
print("\nЗадание 10: Проверки системы")
scenarios = [
    ('обычный', 'медиана', X_train.median().to_dict()),
    ('сложный', 'экстремальные значения', {c: X_train[c].max()*2 for c in X.columns}),
    ('сложный', 'одно значение необычно', {**X_train.mean().to_dict(), X.columns[0]: 1e6}),
    ('сложный', 'пропуск одного признака', {**X_train.mean().to_dict(), X.columns[0]: np.nan}),
    ('некорректный', 'нечисловые значения', {c: 'abc' for c in X.columns}),
    ('некорректный', 'отрицательный размер', {c: -1e9 for c in X.columns}),
    ('обычный', 'минимум', {c: X_train[c].min() for c in X.columns}),
    ('обычный', 'максимум', {c: X_train[c].max() for c in X.columns}),
    ('сложный', 'все нули', {c: 0.0 for c in X.columns}),
    ('некорректный', 'пустой ввод', {})
]

results_tbl = []
for kind, desc, row in scenarios:
    try:
        pred, prob = predict_transaction(row)
        results_tbl.append({'type': kind, 'описание': desc, 'результат': f'Класс {pred} (вероятность {prob:.2f})', 'статус': 'OK'})
    except Exception as e:
        results_tbl.append({'type': kind, 'описание': desc, 'результат': f'ошибка: {type(e).__name__}', 'статус': 'обработана' if kind == 'некорректный' else 'FAIL'})
print(pd.DataFrame(results_tbl))

# Задание 11. Сохранение
print("\nЗадание 11: Сохранение модели")
joblib.dump(final_model, 'intelligent_system_model.joblib')
restored = joblib.load('intelligent_system_model.joblib')
assert np.array_equal(restored.predict(X_test.head(5)), final_model.predict(X_test.head(5)))
print('Артефакт сохранён и проверен')

# Задание 12. Исследование (Устойчивость к шуму)
print("\nЗадание 12: Устойчивость к шуму")
rng = np.random.default_rng(SEED)
for noise in [0, 0.05, 0.15, 0.3]:
    X_noisy = X_test + rng.normal(0, noise, size=X_test.shape) * X_train.std().to_numpy()
    f1 = f1_score(y_test, final_model.predict(X_noisy))
    print(f'noise={noise:.2f} F1={f1:.4f}')

# Задание 13. Независимая проверка (Порог по бизнес-стоимости)
print("\nЗадание 13: Подбор порога по стоимости")
FN, FP = 10, 1 # Пропустить мошенника в 10 раз дороже, чем зря заблокировать карту
y_val_prob = final_model.predict_proba(X_val)[:, 1]
best_t, best_c = 0.5, float('inf')
for t in np.arange(0.1, 0.9, 0.05): # пороги
    pred = (y_val_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, pred).ravel()
    c = fn * FN + fp * FP
    if c < best_c:
        best_c, best_t = c, t
print(f'Оптимальный порог на валидации: {best_t:.2f}, Стоимость: {best_c}')

y_test_prob = final_model.predict_proba(X_test)[:, 1]
pred_test = (y_test_prob >= best_t).astype(int)
tn, fp, fn, tp = confusion_matrix(y_test, pred_test).ravel()
print(f'Стоимость на тесте с новым порогом: {fn*FN + fp*FP}')

# Интерфейс оператора

print("\n" + "=" * 50)
print("Симуляция рабочего места оператора")
print("=" * 50)
print("В реальном банке оператор видит ТОЛЬКО спорные случаи (Серую зону 0.4 - 0.6).")
print("Автоматически одобренные и заблокированные транзакции до него не доходят.\n")

# Считаем вероятности для всего теста
all_probs = final_model.predict_proba(X_test)[:, 1]

# Ищем реальные транзакции, которые попали в серую зону
gray_zone_idx = np.where((all_probs >= 0.4) & (all_probs <= 0.6))[0]

demo_indices = []
demo_probs = []

# Берем все настоящие "серые" транзакции
if len(gray_zone_idx) > 0:
    print(f"В тесте найдено {len(gray_zone_idx)} реальных транзакций в серой зоне.")
    demo_indices.extend(gray_zone_idx)
    demo_probs.extend([all_probs[i] for i in gray_zone_idx])

# Если их меньше 10, добиваем случайными, имитируя серую зону для интерфейса
if len(demo_indices) < 10:
    needed = 10 - len(demo_indices)
    print(f"Для демонстрации интерфейса добавим {needed} имитаций серой зоны.\n")
    # Берем случайные транзакции, которых еще нет в списке
    other_idx = list(set(range(len(X_test))) - set(demo_indices))
    extra_indices = random.sample(other_idx, needed)

    demo_indices.extend(extra_indices)
    # Принудительно ставим им вероятность в диапазоне 0.41 - 0.59 для симуляции
    demo_probs.extend([random.uniform(0.41, 0.59) for _ in range(needed)])

print("Нажмите Enter для начала сессии...")
input()

for i, idx in enumerate(demo_indices):
    transaction = X_test.iloc[[idx]]
    true_class = y_test.iloc[idx]
    # Используем нашу заранее подготовленную вероятность (реальную или имитацию)
    prob = demo_probs[i]

    amount = transaction['Amount'].values[0]
    v1 = transaction['V1'].values[0]

    print("\n" + "-" * 50)
    print(f"ВХОДЯЩАЯ ТРАНЗАКЦИЯ {i + 1}/10 (ID в базе: {idx})")
    print(f"Сумма: {amount:.2f} | Признак V1: {v1:.2f}")
    print(f"Вероятность мошенничества (по модели): {prob:.3f}")
    print("Статус: ⚠️ СЕРРАЯ ЗОНА. Требуется решение оператора.")
    print("Выберите действие:")
    print("  1 - Одобрить транзакцию (Вы уверены, что это клиент)")
    print("  2 - Запросить 2FA (Отправить клиенту SMS-код)")
    print("  3 - Заблокировать транзакцию и карту (Вы уверены, что это мошенник)")

    choice = input("Ваш выбор (1/2/3): ")

    if choice == '1':
        print(">> РЕШЕНИЕ ОПЕРАТОРА: Транзакция одобрена.")
    elif choice == '2':
        print(">> РЕШЕНИЕ ОПЕРАТОРА: Отправлен запрос 2FA (SMS). Ожидание кода от клиента...")
    elif choice == '3':
        print(">> РЕШЕНИЕ ОПЕРАТОРА: Транзакция заблокирована, карта заморожена.")
    else:
        print(">> ОШИБКА ВВОДА: Неверная команда. Транзакция заморожена до выяснения.")

    # Выводим правильный ответ для проверки (оператор ошибся или нет)
    truth = "МОШЕННИЧЕСТВО" if int(true_class) == 1 else "НОРМА"
    print(f"(Справка для проверки: на самом деле транзакция была {truth})")

    if i < len(demo_indices) - 1:
        print("\nНажмите Enter для перехода к следующей транзакции...")
        input()

print("\n" + "=" * 50)
print("Сессия оператора завершена.")