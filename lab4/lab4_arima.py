"""Лабораторна робота 4. Прогнозування часових рядів методом ARIMA (варіант 1).

Дані ті самі, що й у ЛР 3: UCI «EMG dataset in Lower Limb», атрибут 1 з 5 (ЕМГ м'яза RF), запис 1Nsen.
Ряд - RMS-амплітуда ЕМГ в інтервалах по 50 мс. Тестова частина та горизонт прогнозу збігаються з ЛР 3,
тому результати ARIMA і нейронних мереж можна порівнювати напряму.

Етапи: підготовка ряду -> перевірка стаціонарності -> автоматичний підбір моделі (auto_arima) ->
проекція на тестових даних -> аналіз залишків -> прогноз на майбутній період.
"""
import contextlib
import io
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графіки лише зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pmdarima import auto_arima
from sklearn.metrics import mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "emg_lower_limb" / "1Nsen.txt"
LAB3_RESULTS = BASE.parent / "lab3" / "output" / "results.json"
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)
LOG = open(OUT / "log.txt", "w", encoding="utf-8")
RESULTS = {}

FS = 1000  # частота запису сигналу, Гц
BIN_MS = 50  # довжина інтервалу усереднення, мс
TEST_SHARE = 0.25  # частка ряду (його кінець), відкладена для тестування


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def adf_report(series, name):
    """Розширений тест Дікі-Фуллера: p < 0,05 означає, що ряд стаціонарний."""
    stat, pvalue = adfuller(series)[:2]
    verdict = "стаціонарний" if pvalue < 0.05 else "нестаціонарний"
    log(f"{name}: ADF = {stat:.3f}, p-value = {pvalue:.4f} -> {verdict}")
    return {"stat": float(stat), "pvalue": float(pvalue), "stationary": bool(pvalue < 0.05)}


# ---------------------------------------------------------------------------
# 1. Зчитування даних і формування часового ряду (так само, як у ЛР 3)
# ---------------------------------------------------------------------------
col_names = ["RF", "BF", "VM", "ST", "FX"]
dataf = pd.read_csv(DATA, sep=r"\s+", skiprows=7, names=col_names, encoding="latin1")
raw = dataf["RF"].values  # атрибут 1 з 5: ЕМГ прямого м'яза стегна, мВ

bin_n = BIN_MS * FS // 1000
n_bins = len(raw) // bin_n
dataset = np.sqrt((raw[:n_bins * bin_n].reshape(n_bins, bin_n) ** 2).mean(axis=1)) * 1000  # RMS, мкВ
t = np.arange(n_bins) * BIN_MS / 1000
log("=== 1. Часовий ряд ===")
log(f"Довжина ряду: {n_bins} значень (крок {BIN_MS} мс), min = {dataset.min():.2f}, max = {dataset.max():.2f} мкВ")

plt.figure(figsize=(12, 4.5))
plt.plot(t, dataset)
plt.xlabel("Час, с")
plt.ylabel("RMS-амплітуда ЕМГ, мкВ")
plt.title("Часовий ряд: рівень активності м'яза RF")
plt.grid(alpha=0.3)
savefig("fig1_series.png")

# ---------------------------------------------------------------------------
# 2. Періодичність і стаціонарність
# ---------------------------------------------------------------------------
r = acf(dataset, nlags=n_bins // 2)
first_neg = int(np.argmax(r < 0))
period = first_neg + int(np.argmax(r[first_neg:]))
log("\n=== 2. Періодичність і стаціонарність ===")
log(f"Період за АКФ: {period} лагів ({period * BIN_MS / 1000:.2f} с), r = {r[period]:.3f}")
RESULTS["period"] = int(period)
RESULTS["adf"] = {
    "original": adf_report(dataset, "Вихідний ряд"),
    "diff1": adf_report(np.diff(dataset), "Перша різниця (d = 1)"),
    "seasonal": adf_report(dataset[period:] - dataset[:-period], f"Сезонна різниця (D = 1, s = {period})"),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
plot_acf(dataset, lags=2 * period, ax=axes[0], title="Автокореляційна функція (ACF)")
plot_pacf(dataset, lags=40, ax=axes[1], title="Часткова автокореляційна функція (PACF)")
savefig("fig2_acf_pacf.png")

# ---------------------------------------------------------------------------
# 3. Розбиття на тренувальну і тестову частини (та сама межа, що в ЛР 3)
# ---------------------------------------------------------------------------
split_point = n_bins - round(n_bins * TEST_SHARE)
train, test = dataset[:split_point], dataset[split_point:]
x_test = np.arange(split_point, n_bins)
log("\n=== 3. Розбиття ===")
log("train:", train.shape, " test:", test.shape)
RESULTS["split"] = {"train": int(len(train)), "test": int(len(test))}

# ---------------------------------------------------------------------------
# 4. Підбір моделі ARIMA
# ---------------------------------------------------------------------------
# auto_arima перебирає структури моделі й обирає ту, в якої найменший критерій AIC.
# m = період сезонності; d і D (порядки звичайної та сезонної різниць) визначаються тестами.
log("\n=== 4. Підбір моделі (auto_arima) ===")
trace = io.StringIO()
with contextlib.redirect_stdout(trace):
    modelARIMA = auto_arima(train, start_p=1, start_q=1,
                            test="adf",
                            max_p=5, max_q=5,
                            m=period,
                            d=None,
                            seasonal=True,
                            start_P=0, max_P=1, max_Q=1,
                            D=1,
                            trace=True,
                            error_action="ignore",
                            suppress_warnings=True,
                            stepwise=True)
log(trace.getvalue().strip())
order, seasonal_order = modelARIMA.order, modelARIMA.seasonal_order
log(f"\nОбрана модель: ARIMA{order}{seasonal_order[:3]}[{seasonal_order[3]}], AIC = {modelARIMA.aic():.3f}")
log(modelARIMA.summary())
RESULTS["model"] = {
    "order": list(order), "seasonal_order": list(seasonal_order), "aic": float(modelARIMA.aic()),
    "params": {k: float(v) for k, v in zip(modelARIMA.arima_res_.param_names, modelARIMA.params())},
    "trace": [line.strip() for line in trace.getvalue().splitlines() if "ARIMA(" in line and "AIC" in line],
}

# ---------------------------------------------------------------------------
# 5. Проекція ряду на тестових даних
# ---------------------------------------------------------------------------
prediction, confint = modelARIMA.predict(n_periods=len(test), return_conf_int=True)
prediction = np.asarray(prediction)
test_rmse = math.sqrt(mean_squared_error(test, prediction))
test_corr = float(np.corrcoef(test, prediction)[0, 1])
fitted = np.asarray(modelARIMA.predict_in_sample())
burn = period + 1  # перші значення не мають передісторії для різниць, тому в оцінку не входять
train_rmse = math.sqrt(mean_squared_error(train[burn:], fitted[burn:]))
train_corr = float(np.corrcoef(train[burn:], fitted[burn:])[0, 1])
naive = dataset[split_point - period:n_bins - period]  # наївний сезонний прогноз: значення один період тому
naive_rmse = math.sqrt(mean_squared_error(test, naive))
inside = float(np.mean((test >= confint[:, 0]) & (test <= confint[:, 1])))
log("\n=== 5. Якість моделі ===")
log(f"Train Score: {train_rmse:.2f} RMSE   Train corr: {train_corr:.2f}  (прогноз на 1 крок уперед)")
log(f"Test Score:  {test_rmse:.2f} RMSE   Test corr:  {test_corr:.2f}  (прогноз на {len(test)} кроків уперед)")
log(f"Наївний сезонний прогноз на тесті: RMSE = {naive_rmse:.2f}")
log(f"Частка тестових значень усередині 95 % довірчого інтервалу: {inside:.2f}")
RESULTS["quality"] = {"train_rmse": train_rmse, "train_corr": train_corr, "test_rmse": test_rmse,
                      "test_corr": test_corr, "naive_rmse": naive_rmse, "inside_ci": inside}

if LAB3_RESULTS.exists():
    lab3 = json.loads(LAB3_RESULTS.read_text(encoding="utf-8"))
    nn = lab3["archs"][lab3["best"]]
    rec = lab3["recursive_test"]
    log(f"Для порівняння, ЛР 3 (мережа {lab3['best']}): прогноз на 1 крок - RMSE = {nn['test_rmse']:.2f}, "
        f"corr = {nn['test_corr']:.2f}; рекурсивний на {rec['steps']} кроків - RMSE = {rec['rmse']:.2f}, "
        f"corr = {rec['corr']:.2f}")
    RESULTS["lab3"] = {"best": lab3["best"], "test_rmse": nn["test_rmse"], "test_corr": nn["test_corr"],
                       "rec_rmse": rec["rmse"], "rec_corr": rec["corr"]}

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(t, dataset, label="фактичний ряд")
ax.plot(t[x_test], prediction, color="tab:orange", label="проекція ARIMA")
ax.fill_between(t[x_test], confint[:, 0], confint[:, 1], color="grey", alpha=0.3, label="95 % довірчий інтервал")
ax.set_xlabel("Час, с")
ax.set_ylabel("RMS-амплітуда ЕМГ, мкВ")
ax.set_title("Проекція ряду на тестовому наборі")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
savefig("fig3_projection.png")

# ---------------------------------------------------------------------------
# 6. Аналіз залишків (адекватність моделі)
# ---------------------------------------------------------------------------
modelARIMA.plot_diagnostics(figsize=(13, 9))
savefig("fig4_diagnostics.png")

resid = np.asarray(modelARIMA.resid())[burn:]
lb = acorr_ljungbox(resid, lags=[10, 20], return_df=True)
log("\n=== 6. Залишки ===")
log(f"Середнє = {resid.mean():.3f}, СКВ = {resid.std():.3f}")
log("Тест Льюнга-Бокса (p > 0,05 - автокореляції в залишках немає):")
log(lb)
RESULTS["residuals"] = {"mean": float(resid.mean()), "std": float(resid.std()),
                        "ljung_box": {int(k): float(v) for k, v in lb["lb_pvalue"].items()}}

# ---------------------------------------------------------------------------
# 7. Прогноз на майбутній період
# ---------------------------------------------------------------------------
# Спочатку модель «дочитує» тестову частину ряду (структура не змінюється), потім прогнозує далі.
nHorizon = 2 * period
modelARIMA.update(test)
predictionFut, confFut = modelARIMA.predict(n_periods=nHorizon, return_conf_int=True)
predictionFut = np.asarray(predictionFut)
t_fut = (n_bins + np.arange(nHorizon)) * BIN_MS / 1000
log("\n=== 7. Прогноз на майбутній період ===")
log(f"Горизонт: {nHorizon} кроків ({nHorizon * BIN_MS / 1000:.1f} с)")
log("Прогнозні значення, мкВ:", np.round(predictionFut, 2).tolist())
RESULTS["forecast"] = {"horizon": int(nHorizon), "values": np.round(predictionFut, 2).tolist(),
                       "min": float(predictionFut.min()), "max": float(predictionFut.max()),
                       "peak_time": float(t_fut[int(np.argmax(predictionFut))])}

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(t, dataset, label="фактичний ряд")
ax.plot(t_fut, predictionFut, color="tab:orange", label="прогноз ARIMA")
ax.fill_between(t_fut, confFut[:, 0], confFut[:, 1], color="grey", alpha=0.3, label="95 % довірчий інтервал")
ax.set_xlabel("Час, с")
ax.set_ylabel("RMS-амплітуда ЕМГ, мкВ")
ax.set_title(f"Прогноз на {nHorizon} кроків уперед")
ax.legend(loc="upper left")
ax.grid(alpha=0.3)
savefig("fig5_forecast.png")

(OUT / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
LOG.close()
