"""Лабораторна робота 3. Прогнозування часових рядів за допомогою нейронних мереж (варіант 1).

Дані: UCI «EMG dataset in Lower Limb», атрибут 1 з 5 - електроміограма (ЕМГ) прямого м'яза стегна (RF).
Запис 1Nsen: здоровий учасник № 1 чотири рази розгинає ногу в коліні з положення сидячи.

Етапи: підготовка ряду -> аналіз періодичності -> навчання кількох архітектур (MLP і LSTM) ->
вибір найкращої -> аналіз залишків -> прогноз на майбутній період.
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графіки лише зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.stattools import acf

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "emg_lower_limb" / "1Nsen.txt"
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)
LOG = open(OUT / "log.txt", "w", encoding="utf-8")
RESULTS = {}
tf.get_logger().setLevel("ERROR")

FS = 1000  # частота запису сигналу, Гц (1000 вимірювань за секунду)
BIN_MS = 50  # довжина інтервалу усереднення, мс
TEST_SHARE = 0.25  # частка ряду (його кінець), відкладена для тестування
EPOCHS = 300
BATCH = 8
SEED = 42


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def create_dataset(data, time_step=1):
    """Ріже ряд на приклади: вхід - time_step попередніх значень, вихід - наступне значення."""
    X, Y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:(i + time_step), 0])
        Y.append(data[i + time_step, 0])
    return np.array(X), np.array(Y).reshape(-1, 1)


def build_model(kind, layers, time_steps):
    """MLP: вікно ряду подається як звичайний вектор. LSTM: як послідовність (time_steps, 1)."""
    model = tf.keras.Sequential()
    if kind == "MLP":
        model.add(tf.keras.Input(shape=(time_steps,)))
        for units in layers:
            model.add(tf.keras.layers.Dense(units, activation="relu"))
    else:
        model.add(tf.keras.Input(shape=(time_steps, 1)))
        for k, units in enumerate(layers):
            model.add(tf.keras.layers.LSTM(units, return_sequences=k < len(layers) - 1))
    model.add(tf.keras.layers.Dense(1))
    model.compile(loss="mean_squared_error", optimizer="adam")
    return model


def shape_x(kind, X):
    return X if kind == "MLP" else X.reshape(X.shape[0], X.shape[1], 1)


# ---------------------------------------------------------------------------
# 1. Зчитування даних
# ---------------------------------------------------------------------------
col_names = ["RF", "BF", "VM", "ST", "FX"]
dataf = pd.read_csv(DATA, sep=r"\s+", skiprows=7, names=col_names, encoding="latin1")
log("=== 1. Вихідні дані (файл 1Nsen.txt) ===")
log(dataf.shape)
log(dataf.head())
log(dataf.describe().T[["mean", "std", "min", "max"]])

raw = dataf["RF"].values  # атрибут 1 з 5: ЕМГ прямого м'яза стегна, мВ
t_raw = np.arange(len(raw)) / FS

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(t_raw, raw, lw=0.5, label="ЕМГ м'яза RF, мВ")
ax.set_xlabel("Час, с")
ax.set_ylabel("ЕМГ, мВ")
ax2 = ax.twinx()
ax2.plot(t_raw, dataf["FX"].values, color="tab:red", alpha=0.6, label="Кут згину коліна FX, град")
ax2.set_ylabel("Кут, град")
ax.set_title("Сирий сигнал ЕМГ (атрибут 1) і кут у колінному суглобі")
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.88))
savefig("fig1_raw_signal.png")

# ---------------------------------------------------------------------------
# 2. Формування часового ряду: амплітуда ЕМГ (RMS) в інтервалах по BIN_MS мс
# ---------------------------------------------------------------------------
# Сирий ЕМГ-сигнал - це швидкі хаотичні коливання навколо нуля. Корисна інформація міститься не в окремому
# вимірюванні, а в розмаху коливань: чим сильніше напружений м'яз, тим він більший. Тому прогнозний показник -
# середньоквадратичне значення (RMS) сигналу за короткий інтервал, тобто рівень активності м'яза.
bin_n = BIN_MS * FS // 1000
n_bins = len(raw) // bin_n
rms = np.sqrt((raw[:n_bins * bin_n].reshape(n_bins, bin_n) ** 2).mean(axis=1)) * 1000  # мВ -> мкВ
dataset = rms.reshape(-1, 1)
t = np.arange(n_bins) * BIN_MS / 1000
log("\n=== 2. Часовий ряд: RMS-амплітуда ЕМГ ===")
log(f"Інтервал усереднення: {BIN_MS} мс, довжина ряду: {n_bins} значень")
log(f"min = {rms.min():.2f}, max = {rms.max():.2f}, mean = {rms.mean():.2f} мкВ")
log("Перші 10 значень:", np.round(rms[:10], 2).tolist())
RESULTS["series"] = {"bin_ms": BIN_MS, "n": int(n_bins), "min": float(rms.min()), "max": float(rms.max()),
                     "mean": float(rms.mean()), "first10": np.round(rms[:10], 2).tolist()}

plt.figure(figsize=(12, 4.5))
plt.plot(t, rms)
plt.xlabel("Час, с")
plt.ylabel("RMS-амплітуда ЕМГ, мкВ")
plt.title("Часовий ряд: рівень активності м'яза RF")
plt.grid(alpha=0.3)
savefig("fig2_series.png")

# ---------------------------------------------------------------------------
# 3. Аналіз періодичності (автокореляційна функція)
# ---------------------------------------------------------------------------
max_lag = n_bins // 2
r = acf(rms, nlags=max_lag)
# Період - лаг найвищого піку АКФ після того, як вона вперше опустилася нижче нуля
first_neg = int(np.argmax(r < 0))
period = first_neg + int(np.argmax(r[first_neg:]))
log("\n=== 3. Періодичність ===")
log(f"АКФ уперше стає від'ємною на лагу {first_neg}")
log(f"Найвищий пік АКФ: лаг {period} (r = {r[period]:.3f}) -> період ≈ {period * BIN_MS / 1000:.2f} с")
RESULTS["period"] = {"lag": int(period), "acf": float(r[period]), "seconds": period * BIN_MS / 1000}

plt.figure(figsize=(12, 4))
plt.stem(range(len(r)), r, markerfmt=" ", basefmt="k-")
conf = 1.96 / math.sqrt(n_bins)
plt.axhline(conf, color="gray", ls="--", lw=0.8)
plt.axhline(-conf, color="gray", ls="--", lw=0.8)
plt.axvline(period, color="tab:red", ls=":", label=f"період = {period} лагів")
plt.xlabel("Лаг")
plt.ylabel("Автокореляція")
plt.title("Автокореляційна функція ряду")
plt.legend()
savefig("fig3_acf.png")

# ---------------------------------------------------------------------------
# 4. Підготовка даних для мережі
# ---------------------------------------------------------------------------
time_steps = period  # вікно = один період: мережа бачить повний попередній цикл руху
split_point = n_bins - round(n_bins * TEST_SHARE)  # індекс у ряді, з якого починаються тестові значення
train_size = split_point - time_steps  # кількість тренувальних прикладів

# Масштабування в [0, 1]. Scaler навчається лише на тренувальній частині ряду (без «підглядання» в тест).
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(dataset[:split_point])
data_scaled = scaler.transform(dataset)

X, Y = create_dataset(data_scaled, time_steps)
X_train, X_test = X[:train_size], X[train_size:]
Y_train, Y_test = Y[:train_size], Y[train_size:]
Y_trainInv = scaler.inverse_transform(Y_train)
Y_testInv = scaler.inverse_transform(Y_test)
log("\n=== 4. Підготовка даних ===")
log(f"time_steps = {time_steps}, n_features = 1")
log("X:", X.shape, " Y:", Y.shape)
log("Тренувальних прикладів:", len(X_train), " тестових:", len(X_test))
RESULTS["data"] = {"time_steps": int(time_steps), "train": int(len(X_train)), "test": int(len(X_test))}

# Наївний сезонний прогноз (значення один період тому) - точка відліку для оцінки користі мереж
naive_test = dataset[split_point - period:len(dataset) - period]
naive_rmse = math.sqrt(mean_squared_error(Y_testInv, naive_test))
naive_corr = float(np.corrcoef(Y_testInv.ravel(), naive_test.ravel())[0, 1])
log(f"Наївний сезонний прогноз на тесті: RMSE = {naive_rmse:.2f}, corr = {naive_corr:.2f}")
RESULTS["naive"] = {"test_rmse": naive_rmse, "test_corr": naive_corr}

# ---------------------------------------------------------------------------
# 5. Навчання і порівняння архітектур
# ---------------------------------------------------------------------------
ARCHS = [
    ("MLP-1", "MLP", (8,)),
    ("MLP-2", "MLP", (16, 8)),
    ("MLP-3", "MLP", (32, 16, 8)),
    ("LSTM-1", "LSTM", (16,)),
    ("LSTM-2", "LSTM", (12, 24, 12)),  # архітектура з методичних вказівок
]


def evaluate(model, kind):
    tr = scaler.inverse_transform(model.predict(shape_x(kind, X_train), verbose=0))
    te = scaler.inverse_transform(model.predict(shape_x(kind, X_test), verbose=0))
    return tr, te, {
        "train_rmse": math.sqrt(mean_squared_error(Y_trainInv, tr)),
        "train_corr": float(np.corrcoef(Y_trainInv.ravel(), tr.ravel())[0, 1]),
        "test_rmse": math.sqrt(mean_squared_error(Y_testInv, te)),
        "test_corr": float(np.corrcoef(Y_testInv.ravel(), te.ravel())[0, 1]),
    }


log("\n=== 5. Порівняння архітектур ===")
log(f"epochs = {EPOCHS}, batch_size = {BATCH}, optimizer = adam, loss = MSE")
models, histories, preds = {}, {}, {}
RESULTS["archs"] = {}
for name, kind, layers in ARCHS:
    tf.keras.utils.set_random_seed(SEED)
    model = build_model(kind, layers, time_steps)
    hist = model.fit(shape_x(kind, X_train), Y_train, validation_data=(shape_x(kind, X_test), Y_test),
                     epochs=EPOCHS, batch_size=BATCH, verbose=0)
    tr, te, m = evaluate(model, kind)
    m.update(kind=kind, layers=list(layers), params=int(model.count_params()))
    models[name], histories[name], preds[name] = model, hist.history, (tr, te)
    RESULTS["archs"][name] = m
    log(f"{name:7s} {kind:4s} шари={str(layers):13s} параметрів={m['params']:5d}  "
        f"Train RMSE={m['train_rmse']:.2f} corr={m['train_corr']:.2f}  "
        f"Test RMSE={m['test_rmse']:.2f} corr={m['test_corr']:.2f}")

best = min(RESULTS["archs"], key=lambda k: RESULTS["archs"][k]["test_rmse"])
best_kind = RESULTS["archs"][best]["kind"]
model = models[best]
trainPredictInv, testPredictInv = preds[best]
RESULTS["best"] = best
log(f"\nНайкраща архітектура за Test RMSE: {best}")
summary = []
model.summary(print_fn=summary.append)
log("\n".join(summary))

plt.figure(figsize=(10, 5))
for name in models:
    plt.plot(histories[name]["loss"], label=name, lw=2.2 if name == best else 1)
plt.yscale("log")
plt.xlabel("Епоха")
plt.ylabel("MSE на тренувальних даних (масштабованих)")
plt.title("Процес навчання мереж")
plt.legend()
plt.grid(alpha=0.3)
savefig("fig4_loss_all.png")

plt.figure(figsize=(10, 5))
plt.plot(histories[best]["loss"], label="тренувальні дані")
plt.plot(histories[best]["val_loss"], label="тестові дані")
plt.yscale("log")
plt.xlabel("Епоха")
plt.ylabel("MSE")
plt.title(f"Процес навчання найкращої мережі ({best})")
plt.legend()
plt.grid(alpha=0.3)
savefig("fig5_loss_best.png")

# ---------------------------------------------------------------------------
# 6. Аналіз якості найкращої моделі: залишки
# ---------------------------------------------------------------------------
trainPredictPlot = np.full((len(dataset), 1), np.nan)
trainPredictPlot[time_steps:split_point] = trainPredictInv
testPredictPlot = np.full((len(dataset), 1), np.nan)
testPredictPlot[split_point:] = testPredictInv

dataPredict = np.where(np.isnan(trainPredictPlot), testPredictPlot, trainPredictPlot)
residuals = dataset - dataPredict
res = residuals[~np.isnan(residuals)]
res_train = residuals[time_steps:split_point].ravel()
res_test = residuals[split_point:].ravel()
log("\n=== 6. Залишки найкращої моделі ===")
log(f"Train: середнє = {res_train.mean():.3f}, СКВ = {res_train.std():.3f}")
log(f"Test:  середнє = {res_test.mean():.3f}, СКВ = {res_test.std():.3f}")
RESULTS["residuals"] = {"train_mean": float(res_train.mean()), "train_std": float(res_train.std()),
                        "test_mean": float(res_test.mean()), "test_std": float(res_test.std())}

plt.figure(figsize=(12, 4.5))
plt.plot(t, residuals)
plt.axvline(t[split_point], color="gray", ls="--", label="початок тестової частини")
plt.axhline(0, color="k", lw=0.6)
plt.xlabel("Час, с")
plt.ylabel("Залишок, мкВ")
plt.title("Графік залишків моделі")
plt.legend()
savefig("fig6_residuals.png")

plt.figure(figsize=(7, 4.5))
plt.hist(res, bins=15, edgecolor="white")
plt.xlabel("Залишок, мкВ")
plt.ylabel("Кількість")
plt.title("Гістограма залишків моделі")
savefig("fig7_residuals_hist.png")

# ---------------------------------------------------------------------------
# 7. Проекція ряду на тренувальних і тестових даних
# ---------------------------------------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(t, dataset, label="фактичний ряд")
plt.plot(t, trainPredictPlot, color="green", label="модель: тренувальні дані")
plt.plot(t, testPredictPlot, color="red", label="модель: тестові дані")
plt.xlabel("Час, с")
plt.ylabel("RMS-амплітуда ЕМГ, мкВ")
plt.title(f"Проекція ряду, мережа {best}")
plt.legend()
plt.grid(alpha=0.3)
savefig("fig8_projection.png")

# ---------------------------------------------------------------------------
# 8. Прогноз на багато кроків (рекурсивно: кожен прогноз стає входом для наступного)
# ---------------------------------------------------------------------------
def forecast(start_window, steps):
    window = start_window.copy()
    out = []
    for _ in range(steps):
        y_next = float(model.predict(shape_x(best_kind, window.reshape(1, time_steps)), verbose=0)[0, 0])
        out.append(y_next)
        window = np.append(window[1:], y_next)
    return scaler.inverse_transform(np.array(out).reshape(-1, 1)).ravel()


# 8.1. Перевірка на тестовій частині: мережа бачить лише тренувальні дані і прогнозує весь тест «наосліп».
# Це важчий режим, ніж у п. 5-7, де для кожного кроку на вхід подавалися справжні попередні значення.
rec_test = forecast(data_scaled[split_point - time_steps:split_point, 0], len(Y_test))
rec_rmse = math.sqrt(mean_squared_error(Y_testInv.ravel(), rec_test))
rec_corr = float(np.corrcoef(Y_testInv.ravel(), rec_test)[0, 1])
log("\n=== 8.1. Рекурсивний прогноз тестової частини ===")
log(f"Горизонт {len(Y_test)} кроків: RMSE = {rec_rmse:.2f}, corr = {rec_corr:.2f}")
RESULTS["recursive_test"] = {"rmse": rec_rmse, "corr": rec_corr, "steps": int(len(Y_test))}

plt.figure(figsize=(12, 5))
plt.plot(t, dataset, label="фактичний ряд")
plt.plot(t[split_point:], testPredictInv, color="red", label="прогноз на 1 крок")
plt.plot(t[split_point:], rec_test, color="purple", ls="--", label=f"рекурсивний прогноз на {len(Y_test)} кроків")
plt.axvline(t[split_point], color="gray", ls="--")
plt.xlabel("Час, с")
plt.ylabel("RMS-амплітуда ЕМГ, мкВ")
plt.title(f"Тестова частина: два режими прогнозу, мережа {best}")
plt.legend()
plt.grid(alpha=0.3)
savefig("fig9_recursive_test.png")

# 8.2. Прогноз на майбутній період, якого немає в даних
fut_pred = 2 * period
Ypr = forecast(data_scaled[-time_steps:, 0], fut_pred)
t_fut = (n_bins + np.arange(fut_pred)) * BIN_MS / 1000
log("\n=== 8.2. Прогноз на майбутній період ===")
log(f"Горизонт: {fut_pred} кроків ({fut_pred * BIN_MS / 1000:.1f} с)")
log("Прогнозні значення, мкВ:", np.round(Ypr, 2).tolist())
RESULTS["forecast"] = {"horizon": int(fut_pred), "values": np.round(Ypr, 2).tolist(),
                       "min": float(Ypr.min()), "max": float(Ypr.max()),
                       "peak_time": float(t_fut[int(np.argmax(Ypr))])}

plt.figure(figsize=(12, 5))
plt.plot(t, dataset, label="фактичний ряд")
plt.plot(t_fut, Ypr, color="red", label="прогноз")
plt.xlabel("Час, с")
plt.ylabel("RMS-амплітуда ЕМГ, мкВ")
plt.title(f"Прогноз на {fut_pred} кроків уперед, мережа {best}")
plt.legend()
plt.grid(alpha=0.3)
savefig("fig10_forecast.png")

(OUT / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
LOG.close()
