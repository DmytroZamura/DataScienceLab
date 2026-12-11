"""Лабораторна робота 6. Кластеризація даних алгоритмами k-means та fuzzy c-means (варіант 1).

Частина А - контрольний приклад з методичних вказівок: квіти ірису Фішера (150 об'єктів, 3 класи).
Частина Б - індивідуальне завдання: UCI «Bar Crawl: Detecting Heavy Drinking» (варіант 1).
    Об'єкт - 10-секундне вікно сигналу акселерометра смартфона, описане 11 ознаками руху.
    Відомий клас (для перевірки): 0 - тверезий (TAC < 0,08), 1 - сп'янілий (TAC >= 0,08).

Обидва алгоритми працюють без міток класів. Мітки потрібні лише для оцінки помилки класифікації.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графіки лише зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as shc
import skfuzzy as fuzz
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, confusion_matrix, davies_bouldin_score,
                             silhouette_score)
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

kmeans_kwargs = {"init": "random", "n_init": 10, "max_iter": 300, "random_state": SEED}


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def fcm(X, c, m=2.0):
    """Нечітка кластеризація c-середніх. Повертає центри, матрицю належності U (об'єкти x кластери) і FPC."""
    centers, u, _, _, history, n_iter, fpc = fuzz.cluster.cmeans(X.T, c=c, m=m, error=1e-5, maxiter=1000, seed=SEED)
    return centers, u.T, float(fpc), int(n_iter), float(history[-1])


def classification_error(y_true, y_pred):
    """Помилка класифікації кластеризацією.

    Номери кластерів довільні, тому спочатку кожному кластеру підбирається клас так, щоб збігів було
    якнайбільше (угорський алгоритм), а потім рахується частка об'єктів, що потрапили «не у свій» кластер.
    """
    cm = confusion_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(-cm)
    mapping = dict(zip(cols, rows))  # кластер -> клас
    mapped = np.array([mapping.get(c, -1) for c in y_pred])
    return float(np.mean(mapped != y_true)), confusion_matrix(y_true, mapped, labels=sorted(set(y_true))), mapping


def quality(X, y_true, y_pred):
    err, cm, mapping = classification_error(y_true, y_pred)
    return {
        "silhouette": float(silhouette_score(X, y_pred)),
        "calinski_harabasz": float(calinski_harabasz_score(X, y_pred)),
        "davies_bouldin": float(davies_bouldin_score(X, y_pred)),
        "adjusted_rand": float(adjusted_rand_score(y_true, y_pred)),
        "error": err,
        "confusion": cm.tolist(),
        "sizes": np.bincount(y_pred).tolist(),
    }


def log_quality(name, q):
    log(f"--- {name} ---")
    log(f"Silhouette Score = {q['silhouette']:.4f}")
    log(f"Calinski Harabasz Index = {q['calinski_harabasz']:.2f}")
    log(f"Davies Bouldin index = {q['davies_bouldin']:.4f}")
    log(f"Adjusted_rand_score = {q['adjusted_rand']:.4f}")
    log(f"Розміри кластерів: {q['sizes']}")
    log("Матриця невідповідностей (рядки - справжній клас, стовпці - клас, приписаний кластеру):")
    log(np.array(q["confusion"]))
    log(f"Помилка класифікації = {q['error']:.4f}")


def elbow_and_silhouette(X, prefix, title):
    """Метод ліктя (SSE для k = 1..10) і силуетний коефіцієнт (k = 2..10) для k-means."""
    sse, sil = [], []
    for k in range(1, 11):
        km = KMeans(n_clusters=k, **kmeans_kwargs).fit(X)
        sse.append(float(km.inertia_))
        if k >= 2:
            sil.append(float(silhouette_score(X, km.labels_)))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(range(1, 11), sse, "o-")
    axes[0].set_xticks(range(1, 11))
    axes[0].set_xlabel("Кількість кластерів k")
    axes[0].set_ylabel("SSE (внутрішньокластерний розкид)")
    axes[0].set_title("Метод ліктя")
    axes[0].grid(alpha=0.3)
    axes[1].plot(range(2, 11), sil, "o-", color="tab:orange")
    axes[1].set_xticks(range(2, 11))
    axes[1].set_xlabel("Кількість кластерів k")
    axes[1].set_ylabel("Силуетний коефіцієнт")
    axes[1].set_title("Силуетний коефіцієнт")
    axes[1].grid(alpha=0.3)
    fig.suptitle(title)
    savefig(f"{prefix}_elbow_silhouette.png")
    log("SSE для k = 1..10:", np.round(sse, 2).tolist())
    log("Силует для k = 2..10:", np.round(sil, 4).tolist())
    log("Найбільший силует при k =", int(np.argmax(sil)) + 2)
    return sse, sil


def dendrogram(X, prefix, title, **kw):
    plt.figure(figsize=(11, 5))
    shc.dendrogram(shc.linkage(X, method="ward"), no_labels=True, **kw)
    plt.ylabel("Відстань об'єднання (метод Уорда)")
    plt.title(title)
    savefig(f"{prefix}_dendrogram.png")


def scatter_pca(X, panels, prefix, title):
    """Проекція багатовимірних даних на площину двох головних компонент (лише для малювання)."""
    pca = PCA(n_components=2, random_state=SEED)
    P = pca.fit_transform(X)
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6))
    for ax, (name, labels, centers) in zip(axes, panels):
        ax.scatter(P[:, 0], P[:, 1], c=labels, cmap="viridis", s=10, alpha=0.7)
        if centers is not None:
            pc = pca.transform(centers)
            ax.scatter(pc[:, 0], pc[:, 1], c="red", marker="X", s=140, edgecolors="k", label="центри")
            ax.legend()
        ax.set_title(name)
        ax.set_xlabel("Головна компонента 1")
        ax.set_ylabel("Головна компонента 2")
    fig.suptitle(f"{title} (пояснена дисперсія: {pca.explained_variance_ratio_.sum():.0%})")
    savefig(f"{prefix}_pca.png")


def run_dataset(X, y, k, key, prefix, title, dendro_kw):
    """Повний цикл для одного набору даних: вибір k, k-means, FCM, оцінка якості, графіки."""
    res = {}
    log(f"\n--- Визначення кількості кластерів ---")
    res["sse"], res["silhouette_by_k"] = elbow_and_silhouette(X, prefix, f"{title}: вибір кількості кластерів")
    dendrogram(X, prefix, f"{title}: дендрограма", **dendro_kw)

    log(f"\n--- Кластеризація на k = {k} кластерів ---")
    kmeans = KMeans(n_clusters=k, **kmeans_kwargs).fit(X)
    log("k-means: ітерацій =", kmeans.n_iter_, " SSE =", round(float(kmeans.inertia_), 4))
    log("Мітки кластерів k-means (перші 60):", kmeans.labels_[:60])
    res["kmeans"] = quality(X, y, kmeans.labels_)
    res["kmeans"].update(n_iter=int(kmeans.n_iter_), sse=float(kmeans.inertia_))
    log_quality("k-means", res["kmeans"])

    centers, U, fpc, n_iter, J = fcm(X, k)
    fcm_labels = U.argmax(axis=1)  # «жорстка» мітка - кластер з найбільшим ступенем належності
    max_u = U.max(axis=1)
    log(f"\nfuzzy c-means: m = 2, ітерацій = {n_iter}, J = {J:.4f}, FPC = {fpc:.4f}")
    log("Матриця належності U (перші 5 об'єктів):\n", np.round(U[:5], 3))
    log("Мітки кластерів FCM (перші 60):", fcm_labels[:60])
    log(f"Середній максимальний ступінь належності = {max_u.mean():.4f}; "
        f"«невпевнених» об'єктів (max u < 0,6): {int((max_u < 0.6).sum())} з {len(X)}")
    res["fcm"] = quality(X, y, fcm_labels)
    res["fcm"].update(n_iter=n_iter, J=J, fpc=fpc, mean_max_u=float(max_u.mean()),
                      uncertain=int((max_u < 0.6).sum()), u_first5=np.round(U[:5], 3).tolist())
    log_quality("fuzzy c-means", res["fcm"])

    res["agreement"] = float(adjusted_rand_score(kmeans.labels_, fcm_labels))
    log(f"\nУзгодженість розбиттів k-means і FCM (ARI між ними) = {res['agreement']:.4f}")

    scatter_pca(X, [("Справжні класи", y, None), ("k-means", kmeans.labels_, kmeans.cluster_centers_),
                    ("fuzzy c-means", fcm_labels, centers)], prefix, title)

    plt.figure(figsize=(7.5, 4.5))
    plt.hist(max_u, bins=25, edgecolor="white")
    plt.axvline(0.6, color="tab:red", ls="--", label="межа «невпевненості» 0,6")
    plt.xlabel("Найбільший ступінь належності об'єкта")
    plt.ylabel("Кількість об'єктів")
    plt.title(f"{title}: впевненість FCM")
    plt.legend()
    savefig(f"{prefix}_fcm_membership.png")

    RESULTS[key] = res
    return kmeans, centers, U


# ===========================================================================
#                 ЧАСТИНА А. Контрольний приклад: іриси Фішера
# ===========================================================================
log("=" * 70)
log("ЧАСТИНА А. Контрольний приклад: іриси Фішера")
log("=" * 70)
iris = load_iris()
X, y1 = iris.data, iris.target
log("Розмір даних:", X.shape)
log("Перші 5 об'єктів:\n", X[:5])
X = MinMaxScaler(feature_range=(0, 1)).fit_transform(X)
log("Після нормалізації в [0, 1]:\n", np.round(X[:5], 4))
run_dataset(X, y1, 3, "iris", "fig_iris", "Іриси", {})

# ===========================================================================
#        ЧАСТИНА Б. Індивідуальне завдання: Bar Crawl (варіант 1)
# ===========================================================================
log("\n" + "=" * 70)
log("ЧАСТИНА Б. Індивідуальне завдання: Bar Crawl - Detecting Heavy Drinking")
log("=" * 70)
dataf = pd.read_csv(DATA)
log("Розмір даних:", dataf.shape)
log(dataf.head())
log("\nКількість об'єктів у класах (0 - тверезий, 1 - сп'янілий):\n", dataf["class"].value_counts().sort_index())

# Підготовка: логарифм для ознак-амплітуд, потім нормалізація в [0, 1]
Xb = dataf[FEATURES].copy()
Xb[LOG_FEATURES] = np.log10(Xb[LOG_FEATURES] + 0.001)
scaler_b = MinMaxScaler(feature_range=(0, 1))
Xb = scaler_b.fit_transform(Xb)
yb = dataf["class"].values
log("Після логарифмування та нормалізації (перші 3 об'єкти):\n", np.round(Xb[:3], 3))

kmeans_b, centers_b, U_b = run_dataset(Xb, yb, 2, "bar", "fig_bar", "Bar Crawl",
                                       {"truncate_mode": "lastp", "p": 40})

# Що означають знайдені кластери: центри k-means у вихідних одиницях і склад кластерів
centers_orig = pd.DataFrame(scaler_b.inverse_transform(kmeans_b.cluster_centers_), columns=FEATURES)
centers_orig[LOG_FEATURES] = 10 ** centers_orig[LOG_FEATURES] - 0.001
log("\n--- Інтерпретація кластерів k-means ---")
log("Центри кластерів у вихідних одиницях:\n", centers_orig.round(3).T)
profile = dataf.assign(cluster=kmeans_b.labels_).groupby("cluster").agg(
    n=("class", "size"), drunk_share=("class", "mean"), mean_tac=("tac", "mean"))
log("\nСклад кластерів (n - об'єктів, drunk_share - частка сп'янілих, mean_tac - середній TAC):\n",
    profile.round(3))
by_pid = pd.crosstab(dataf["pid"], kmeans_b.labels_)
log("\nРозподіл вікон кожного учасника по кластерах:\n", by_pid)
RESULTS["bar"]["centers"] = centers_orig.round(4).to_dict("records")
RESULTS["bar"]["profile"] = profile.round(4).to_dict("index")
RESULTS["bar"]["by_pid"] = {pid: row.tolist() for pid, row in by_pid.iterrows()}
RESULTS["bar"]["n"] = int(len(dataf))

# Додатково: чи з'являється зв'язок із класом при більшій кількості кластерів
log("\n--- Частка сп'янілих у кластерах k-means при різних k ---")
RESULTS["bar"]["share_by_k"] = {}
for k in (2, 3, 4, 5):
    labels = KMeans(n_clusters=k, **kmeans_kwargs).fit(Xb).labels_
    shares = [float(yb[labels == c].mean()) for c in range(k)]
    sizes = np.bincount(labels).tolist()
    RESULTS["bar"]["share_by_k"][k] = {"shares": shares, "sizes": sizes}
    log(f"k = {k}: розміри {sizes}, частки сп'янілих {np.round(shares, 3).tolist()}")

(OUT / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
LOG.close()
