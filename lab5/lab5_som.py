"""Лабораторна робота 5. Кластеризація (розпізнавання образів) за допомогою карт Кохонена (варіант 1).

Частина А - контрольний приклад з методичних вказівок: квіти ірису Фішера (150 об'єктів, 3 класи).
Частина Б - індивідуальне завдання: UCI «Bar Crawl: Detecting Heavy Drinking» (варіант 1).
    Об'єкт - 10-секундне вікно сигналу акселерометра смартфона, описане 11 ознаками руху.
    Відомий клас (для перевірки): 0 - тверезий (TAC < 0,08), 1 - сп'янілий (TAC >= 0,08).

Мережа SOM навчається без міток класів. Мітки використовуються лише після навчання - щоб підписати нейрони
і оцінити помилку класифікації.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графіки лише зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from minisom import MiniSom
from sklearn.datasets import load_iris
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "bar_crawl" / "features.csv"
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)
LOG = open(OUT / "log.txt", "w", encoding="utf-8")
RESULTS = {}
SEED = 42

FEATURES = ["std_x", "std_y", "std_z", "mean_mag", "std_mag", "min_mag", "max_mag", "jerk", "zcr", "skew_mag",
            "kurt_mag"]
# Ознаки-амплітуди мають «довгий хвіст» (більшість значень малі, окремі - дуже великі), тому їх логарифмуємо
LOG_FEATURES = ["std_x", "std_y", "std_z", "mean_mag", "std_mag", "min_mag", "max_mag", "jerk"]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def train_som(X, shape, n_iter, sigma=1.0, learning_rate=0.5):
    """Створює і навчає карту Кохонена розміром shape[0] x shape[1]."""
    som = MiniSom(shape[0], shape[1], X.shape[1], sigma=sigma, learning_rate=learning_rate, random_seed=SEED)
    som.random_weights_init(X)
    som.train_random(X, n_iter)
    return som


def winners(som, X):
    """Для кожного об'єкта - координати нейрона-переможця (найближчого за вагами)."""
    return np.array([som.winner(x) for x in X])


def label_neurons(som, X, y, n_classes):
    """Підписує нейрони: кожен нейрон отримує клас, об'єктів якого в ньому найбільше."""
    shape = som.get_weights().shape[:2]
    counts = np.zeros(shape + (n_classes,), dtype=int)
    for (i, j), cls in zip(winners(som, X), y):
        counts[i, j, cls] += 1
    labels = np.where(counts.sum(axis=2) > 0, counts.argmax(axis=2), -1)  # -1: у нейрон не потрапив жоден об'єкт
    return labels, counts


def classify(som, labels, X):
    """Клас об'єкта = клас його нейрона-переможця; якщо нейрон порожній - клас найближчого підписаного."""
    weights = som.get_weights()
    labeled = np.argwhere(labels >= 0)
    pred = []
    for x in X:
        i, j = som.winner(x)
        if labels[i, j] < 0:
            dist = np.linalg.norm(weights[labeled[:, 0], labeled[:, 1]] - x, axis=1)
            i, j = labeled[dist.argmin()]
        pred.append(labels[i, j])
    return np.array(pred)


def som_experiment(X_train, y_train, X_test, y_test, shape, n_iter, n_classes, sigma=1.0):
    som = train_som(X_train, shape, n_iter, sigma=sigma)
    labels, counts = label_neurons(som, X_train, y_train, n_classes)
    err_train = float(np.mean(classify(som, labels, X_train) != y_train))
    pred_test = classify(som, labels, X_test)
    return som, labels, counts, pred_test, {
        "shape": list(shape),
        "quantization_error": float(som.quantization_error(X_train)),
        "empty_neurons": int((labels < 0).sum()),
        "error_train": err_train,
        "error_test": float(np.mean(pred_test != y_test)),
    }


def plot_distance_map(som, X, y, markers, colors, class_names, title, name, jitter=0.0):
    """Топологічна карта (карта відстаней): світла клітинка = нейрон далеко від сусідів (межа кластерів)."""
    rng = np.random.default_rng(SEED)
    plt.figure(figsize=(9, 7))
    plt.pcolor(som.distance_map().T, cmap="bone")
    plt.colorbar(label="середня відстань до сусідніх нейронів")
    for (i, j), cls in zip(winners(som, X), y):
        dx, dy = rng.uniform(-jitter, jitter, 2)
        plt.plot(i + 0.5 + dx, j + 0.5 + dy, markers[cls], markeredgecolor=colors[cls], markerfacecolor="None",
                 markersize=8 if jitter == 0 else 4, markeredgewidth=1.5 if jitter == 0 else 0.7)
    for cls, cname in enumerate(class_names):
        plt.plot([], [], markers[cls], markeredgecolor=colors[cls], markerfacecolor="None", label=cname)
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=len(class_names))
    plt.title(title)
    savefig(name)


# ===========================================================================
#                 ЧАСТИНА А. Контрольний приклад: іриси Фішера
# ===========================================================================
log("=" * 70)
log("ЧАСТИНА А. Контрольний приклад: іриси Фішера")
log("=" * 70)
iris = load_iris()
X, y1 = iris.data, iris.target
y_uni = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
log("Розмір даних:", X.shape, " класи:", y_uni)
log("Перші 5 об'єктів:\n", X[:5])

X = MinMaxScaler(feature_range=(0, 1)).fit_transform(X)
log("Після нормалізації в [0, 1]:\n", np.round(X[:5], 4))

som_shape = (5, 5)
som = train_som(X, som_shape, 3000)
w = winners(som, X)
cluster_labels = w[:, 0] * som_shape[0] + w[:, 1]
log("\nМітки кластерів (номер нейрона-переможця, 0..24):")
log(cluster_labels)

labels, counts = label_neurons(som, X, y1, 3)
pred = classify(som, labels, X)
iris_error = float(np.mean(pred != y1))
cm = confusion_matrix(y1, pred)
log("\nКласи нейронів (-1 - порожній нейрон):\n", labels.T[::-1])
log("Матриця невідповідностей (рядки - справжній клас, стовпці - клас нейрона):\n", cm)
log(f"Помилка класифікації: {iris_error:.4f} ({int((pred != y1).sum())} зі {len(y1)} об'єктів)")
RESULTS["iris"] = {"shape": list(som_shape), "error": iris_error, "wrong": int((pred != y1).sum()),
                   "confusion": cm.tolist(), "quantization_error": float(som.quantization_error(X)),
                   "empty_neurons": int((labels < 0).sum())}

plot_distance_map(som, X, y1, ["o", "s", "v"], ["r", "g", "y"], y_uni,
                  "Іриси: топологічна карта Кохонена 5x5 (карта відстаней)", "fig1_iris_distance_map.png")

colors = ["red", "green", "blue"]
plt.figure(figsize=(7, 7))
for (i, j), cls in zip(w, y1):
    plt.text(i + 0.5, j + 0.5, str(cls), color=colors[cls], fontdict={"weight": "bold", "size": 12},
             ha="center", va="center")
plt.axis([0, som_shape[0], 0, som_shape[1]])
plt.grid(True)
plt.title("Іриси: цифрова карта Кохонена (цифра - номер класу)")
savefig("fig2_iris_digit_map.png")

plt.figure(figsize=(8, 4.5))
plt.hist(cluster_labels, bins=np.arange(26) - 0.5, edgecolor="white")
plt.xlabel("Номер нейрона")
plt.ylabel("Кількість об'єктів")
plt.title("Іриси: розподіл об'єктів по нейронах карти")
savefig("fig3_iris_hist.png")

# ===========================================================================
#        ЧАСТИНА Б. Індивідуальне завдання: Bar Crawl (варіант 1)
# ===========================================================================
log("\n" + "=" * 70)
log("ЧАСТИНА Б. Індивідуальне завдання: Bar Crawl - Detecting Heavy Drinking")
log("=" * 70)
dataf = pd.read_csv(DATA)
class_names = ["тверезий (TAC < 0,08)", "сп'янілий (TAC ≥ 0,08)"]
log("Розмір даних:", dataf.shape)
log(dataf.head())
log("\nОпис ознак:\n", dataf[FEATURES].describe().T[["mean", "std", "min", "max"]].round(4))
log("\nКількість об'єктів у класах:\n", dataf["class"].value_counts().sort_index())
RESULTS["bar"] = {"n": int(len(dataf)), "class_counts": dataf["class"].value_counts().sort_index().tolist(),
                  "describe": dataf[FEATURES].describe().T[["mean", "std", "min", "max"]].round(4).to_dict("index")}

# Підготовка: логарифм для ознак-амплітуд, потім нормалізація в [0, 1]
Xb = dataf[FEATURES].copy()
Xb[LOG_FEATURES] = np.log10(Xb[LOG_FEATURES] + 0.001)
Xb = MinMaxScaler(feature_range=(0, 1)).fit_transform(Xb)
yb = dataf["class"].values

# Щоб оцінка помилки була чесною, нейрони підписуємо за 70 % даних, а помилку рахуємо на решті 30 %
X_train, X_test, y_train, y_test = train_test_split(Xb, yb, test_size=0.3, random_state=SEED, stratify=yb)
log(f"\nНавчальна вибірка: {X_train.shape}, тестова: {X_test.shape}")

# --- Експеримент: карти різного розміру -----------------------------------
log("\n--- Вибір архітектури: карти різного розміру ---")
log("Розмір  Нейронів  Помилка квантування  Порожніх  Помилка(train)  Помилка(test)")
sizes = [(1, 2), (2, 2), (3, 3), (5, 5), (7, 7), (10, 10), (15, 15)]
experiments = {}
RESULTS["bar"]["sizes"] = []
for shape in sizes:
    n_iter = max(5000, 500 * shape[0] * shape[1])
    sigma = 0.5 if min(shape) < 3 else max(1.0, shape[0] / 5)
    exp = som_experiment(X_train, y_train, X_test, y_test, shape, n_iter, 2, sigma=sigma)
    experiments[shape] = exp
    m = exp[4]
    m.update(n_iter=n_iter, sigma=sigma)
    RESULTS["bar"]["sizes"].append(m)
    log(f"{shape[0]:2d}x{shape[1]:<2d}   {shape[0] * shape[1]:5d}      {m['quantization_error']:.4f}            "
        f"{m['empty_neurons']:4d}       {m['error_train']:.4f}         {m['error_test']:.4f}")

sz = RESULTS["bar"]["sizes"]
xs = [f"{m['shape'][0]}x{m['shape'][1]}" for m in sz]
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(xs, [m["error_train"] for m in sz], "o-", label="помилка класифікації (train)")
ax.plot(xs, [m["error_test"] for m in sz], "s-", label="помилка класифікації (test)")
ax.axhline(0.5, color="gray", ls="--", lw=0.8, label="випадкове вгадування (0,5)")
ax.set_xlabel("Розмір карти")
ax.set_ylabel("Помилка класифікації")
ax.set_ylim(0, 0.6)
ax2 = ax.twinx()
ax2.plot(xs, [m["quantization_error"] for m in sz], "^:", color="tab:green", label="помилка квантування")
ax2.set_ylabel("Помилка квантування")
ax.set_title("Bar Crawl: вплив розміру карти Кохонена")
fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.88))
ax.grid(alpha=0.3)
savefig("fig4_bar_map_sizes.png")

# --- Найкраща карта: найменша помилка на тестовій вибірці -----------------
best_shape = tuple(min(sz, key=lambda m: m["error_test"])["shape"])
som_b, labels_b, counts_b, pred_test, best = experiments[best_shape]
cm_b = confusion_matrix(y_test, pred_test)
log(f"\nОбрана карта: {best_shape[0]}x{best_shape[1]} (найменша помилка на тестовій вибірці)")
log("Матриця невідповідностей на тестовій вибірці (рядки - справжній клас, стовпці - прогноз):\n", cm_b)
log(f"Помилка класифікації: {best['error_test']:.4f}, точність: {1 - best['error_test']:.4f}")
sens = cm_b[1, 1] / cm_b[1].sum()
spec = cm_b[0, 0] / cm_b[0].sum()
log(f"Розпізнано сп'янілих: {sens:.4f}, розпізнано тверезих: {spec:.4f}")
RESULTS["bar"]["best"] = dict(best, confusion=cm_b.tolist(), sensitivity=float(sens), specificity=float(spec))

# Карта 1x2 - «чиста» кластеризація на 2 кластери (стільки ж, скільки класів)
two = experiments[(1, 2)]
log("\nКарта 1x2 (два кластери), склад кластерів за класами [тверезі, сп'янілі]:")
log(two[2].reshape(-1, 2))
RESULTS["bar"]["two_clusters"] = dict(two[4], counts=two[2].reshape(-1, 2).tolist())

plot_distance_map(som_b, X_train, y_train, ["o", "s"], ["tab:blue", "tab:red"], class_names,
                  f"Bar Crawl: топологічна карта Кохонена {best_shape[0]}x{best_shape[1]} (карта відстаней)",
                  "fig5_bar_distance_map.png", jitter=0.35)

# Карта класів: частка сп'янілих у кожному нейроні + кількість об'єктів
total = counts_b.sum(axis=2)
share = np.where(total > 0, counts_b[:, :, 1] / np.maximum(total, 1), np.nan)
plt.figure(figsize=(9, 7))
plt.pcolor(share.T, cmap="coolwarm", vmin=0, vmax=1)
plt.colorbar(label="частка сп'янілих серед об'єктів нейрона")
if best_shape[0] <= 10:
    for i in range(best_shape[0]):
        for j in range(best_shape[1]):
            if total[i, j] > 0:
                plt.text(i + 0.5, j + 0.5, str(total[i, j]), ha="center", va="center", fontsize=8)
plt.title("Bar Crawl: карта класів (число - кількість об'єктів у нейроні)")
savefig("fig6_bar_class_map.png")

wb = winners(som_b, X_train)
cluster_labels_b = wb[:, 0] * best_shape[1] + wb[:, 1]
plt.figure(figsize=(9, 4.5))
plt.hist(cluster_labels_b, bins=np.arange(best_shape[0] * best_shape[1] + 1) - 0.5)
plt.xlabel("Номер нейрона")
plt.ylabel("Кількість об'єктів")
plt.title("Bar Crawl: розподіл об'єктів по нейронах карти")
savefig("fig7_bar_hist.png")

# Компонентні площини: як значення окремих ознак розподілені по карті
planes = ["std_mag", "jerk", "zcr", "kurt_mag"]
weights = som_b.get_weights()
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, feat in zip(axes, planes):
    im = ax.pcolor(weights[:, :, FEATURES.index(feat)].T, cmap="viridis")
    ax.set_title(feat)
    fig.colorbar(im, ax=ax)
fig.suptitle("Bar Crawl: компонентні площини карти (нормовані значення ознак у вагах нейронів)")
savefig("fig8_bar_planes.png")

# Чистота нейронів: наскільки нейрони «одноколірні»
purity = counts_b.max(axis=2)[total > 0] / total[total > 0]
log(f"\nСередня чистота нейронів (частка переважного класу): {np.average(purity, weights=total[total > 0]):.4f}")
log(f"Нейронів, де переважний клас має понад 80 % об'єктів: {int((purity > 0.8).sum())} з {int((total > 0).sum())}")
RESULTS["bar"]["purity"] = {"mean": float(np.average(purity, weights=total[total > 0])),
                            "above80": int((purity > 0.8).sum()), "non_empty": int((total > 0).sum())}

(OUT / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
LOG.close()
