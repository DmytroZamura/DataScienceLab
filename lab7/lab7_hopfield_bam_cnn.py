"""Лабораторна робота 7. Розпізнавання образів за допомогою мереж Хопфілда, BAM та згорткової мережі (CNN).

Частина А - контрольний приклад 1 методичних вказівок: цифри «1», «2», «3» на сітці 5x3,
    мережа Хопфілда та BAM з асоційованими трибітовими кодами.
Частина Б - контрольний приклад 2: згорткова мережа на наборі MNIST.
Частина В - індивідуальне завдання: UCI «Semeion Handwritten Digit» (1593 рукописні цифри 16x16, бінарні пікселі).
    Еталонні образи - «усереднені» цифри кожного класу (за навчальною частиною вибірки);
    асоційовані образи для BAM - друковані цифри 7x5.

Пакет neurolab з методичних вказівок несумісний з NumPy 2 (використовує вилучений np.Inf), тому мережі Хопфілда
і BAM реалізовано безпосередньо на NumPy за формулами методичних вказівок.
"""
import itertools
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # графіки лише зберігаються у файли, вікна не відкриваються
import matplotlib.pyplot as plt
import numpy as np
from hopfieldnetwork import HopfieldNetwork  # готова мережа Хопфілда
from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from bam import BAM  # власний модуль lab7/bam.py

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "semeion" / "semeion.data"
# Власноруч написана цифра «5»: фото та два підготовлені з нього зображення (формат MNIST і формат Semeion)
MY_PHOTO = BASE / "digit_5_photo.jpg"
MY_MNIST = BASE / "digit_5_mnist.png"  # біла цифра на чорному тлі, відцентрована, як у MNIST
MY_SEMEION = BASE / "digit_5_semeion.png"  # чорна цифра на білому тлі, розтягнута на все поле, як у Semeion
MY_DIGIT_LABEL = 5
OUT = BASE / "output"
OUT.mkdir(exist_ok=True)
LOG = open(OUT / "log.txt", "w", encoding="utf-8")
RESULTS = {}
SEED = 42
rng = np.random.default_rng(SEED)
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def log(*args):
    text = " ".join(str(a) for a in args)
    print(text)
    LOG.write(text + "\n")
    LOG.flush()


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def show_patterns(patterns, shape, titles, name, suptitle=None, cols=None):
    """Малює набір біполярних образів (+1 - чорний піксель, -1 - білий)."""
    cols = cols or len(patterns)
    rows = int(np.ceil(len(patterns) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.3 * cols, 1.3 * rows * shape[0] / shape[1] + 0.4))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, p, t in zip(np.ravel(axes), patterns, titles):
        ax.imshow(np.asarray(p).reshape(shape), cmap="gray_r", vmin=-1, vmax=1)
        ax.set_title(t, fontsize=9)
    if suptitle:
        fig.suptitle(suptitle)
    savefig(name)


def fmt_vec(v):
    return "[" + " ".join(f"{int(x):+d}" for x in v) + "]"


# =============================================================================== мережі
class Hopfield:
    """Мережа Хопфілда на основі пакета hopfieldnetwork (синхронне оновлення станів нейронів)."""

    def __init__(self, patterns, rule="hebb", zero="package"):
        """zero - що робить нейрон при нульовому сумарному вході net = 0:
        "package" - як у пакеті hopfieldnetwork (стає +1); "keep" - за формулою 5.2 (зберігає попередній стан)."""
        P = np.asarray(patterns, dtype=float)
        self.zero = zero
        self.net = HopfieldNetwork(N=P.shape[1])
        if rule == "hebb":
            # Правило Хебба: W = (1/n) * sum(x_i^T x_i), діагональ нульова - пакет додає кожен еталон до W
            for p in P:
                self.net.train_pattern(p)
        else:
            # Проекційне правило (псевдообернена матриця): W = X^T (X X^T)^-1 X - кожен еталон є стійким станом.
            # У пакеті цього правила немає, тому матрицю ваг обчислюємо самі й передаємо мережі
            W = P.T @ np.linalg.pinv(P.T)
            np.fill_diagonal(W, 0)  # нейрон не має зв'язку сам із собою
            self.net.w = W

    @property
    def W(self):
        return self.net.w

    def run(self, x, max_steps=100):
        """Ітерує s <- f(W s) до стійкого стану. Повертає стан і кількість кроків."""
        self.net.set_initial_neurons_state(np.asarray(x, dtype=float).copy())
        for step in range(1, max_steps + 1):
            prev = self.net.S.copy()
            if self.zero == "package":
                self.net.update_neurons(1, "sync")  # один синхронний крок пакета: s <- sign(W s), при net = 0 -> +1
            else:
                net = self.net.w @ self.net.S  # той самий крок за формулою 5.2: при net = 0 стан не змінюється
                self.net.S = np.where(net > 1e-12, 1.0, np.where(net < -1e-12, -1.0, self.net.S))
            if np.array_equal(self.net.S, prev):
                return self.net.S.astype(float), step
        return self.net.S.astype(float), max_steps


def distort(p, frac, r):
    """Спотворює образ: інвертує частку frac випадково обраних пікселів."""
    q = np.asarray(p, dtype=float).copy()
    k = int(round(frac * q.size))
    if k:
        idx = r.choice(q.size, k, replace=False)
        q[idx] *= -1
    return q


HAS_PHOTO = MY_MNIST.exists() and MY_SEMEION.exists()


# =============================================================================== ЧАСТИНА А
log("=" * 80)
log("ЧАСТИНА А. Контрольний приклад 1: цифри 1, 2, 3 на сітці 5x3")
log("=" * 80)
# create numbers (рядки сітки 5x3 зверху вниз, у кожному рядку - зліва направо; +1 - чорний, -1 - пробіл)
One = [-1, 1, -1, 1, 1, -1, -1, 1, -1, -1, 1, -1, 1, 1, 1]
Two = [1, 1, 1, -1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, 1]
Three = [1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, 1, 1]
chars_numbers = ["1", "2", "3"]
numbers = np.asarray([One, Two, Three], dtype=float)
numbers[numbers == 0] = -1
log(numbers)
show_patterns(numbers, (5, 3), [f"«{c}»" for c in chars_numbers], "fig01_example_patterns.png")

# Асоційовані зразки (табл. 1 методичних вказівок): трибітові двійкові числа в біполярній формі
codes = np.asarray([[-1, -1, 1], [-1, 1, -1], [-1, 1, 1]], dtype=float)

net_numbers = Hopfield(numbers, rule="hebb")
log("\nМатриця ваг мережі Хопфілда 15x15 (симетрична:", np.allclose(net_numbers.W, net_numbers.W.T), ")")
log("Test on train samples (мережа Хопфілда, правило Хебба):")
ex_hop = []
for i, p in enumerate(numbers):
    out, steps = net_numbers.run(p)
    ok = bool(np.array_equal(out, p))
    ex_hop.append(ok)
    log(fmt_vec(out))
    log(fmt_vec(p))
    log(chars_numbers[i], "-", ok, "| кроків:", steps)

# Варіант за формулою 5.2 методичних вказівок: ті самі ваги, але при net = 0 нейрон зберігає попередній стан
net_numbers_52 = Hopfield(numbers, rule="hebb", zero="keep")
log("\nТа сама мережа, але при net = 0 нейрон зберігає попередній стан (формула 5.2):")
ex_hop_52 = []
for i, p in enumerate(numbers):
    out, steps = net_numbers_52.run(p)
    ok = bool(np.array_equal(out, p))
    ex_hop_52.append(ok)
    log(chars_numbers[i], "-", ok, "| кроків:", steps)
zero_net = [(chars_numbers[i], int(k)) for i, p in enumerate(numbers)
            for k in np.flatnonzero(np.abs(net_numbers.W @ p) < 1e-12)]
log("Нейрони з нульовим входом net при поданні еталона (цифра, номер пікселя 0-14):", zero_net)

bam_numbers = BAM(numbers, codes)
log("\nМатриця ваг BAM 15x3 (W = sum X_i^T Y_i):")
log(bam_numbers.Wf.astype(int).T)
log("Test BAM on train samples (X -> Y та Y -> X):")
ex_bam = []
for i, (x, y) in enumerate(zip(numbers, codes)):
    xr, yr, steps = bam_numbers.run(x)
    x_back, y_back, _ = bam_numbers.run_from_y(y)
    ok_f, ok_b = bool(np.array_equal(yr, y)), bool(np.array_equal(x_back, x))
    ex_bam.append([ok_f, ok_b])
    log(f"«{chars_numbers[i]}»: X -> Y = {fmt_vec(yr)} (еталон {fmt_vec(y)}) {ok_f}; "
        f"Y -> X відновлено: {ok_b}; кроків: {steps}")

# Test with bad data: спотворена трійка з методичних вказівок
test_numbers = np.asarray([-1, 1, 1, -1, -1, 1, -1, 1, 1, -1, -1, 1, 1, 1, -1], dtype=float)
show_patterns([numbers[2], test_numbers], (5, 3), ["еталон «3»", "спотворена «3»"], "fig02_example_defaced3.png")
log("\nTest on defaced 3 (змінено пікселів:", int((test_numbers != numbers[2]).sum()), "з 15)")
out, steps = net_numbers.run(test_numbers)
ex_def_hop = bool(np.array_equal(out, numbers[2]))
log("Хопфілд:", fmt_vec(out), ex_def_hop, "Sim. steps", steps)
out52, steps52 = net_numbers_52.run(test_numbers)
log("Хопфілд (формула 5.2):", fmt_vec(out52), bool(np.array_equal(out52, numbers[2])), "Sim. steps", steps52)
xr, yr, steps_b = bam_numbers.run(test_numbers)
ex_def_bam = bool(np.array_equal(yr, codes[2]))
log("BAM: код", fmt_vec(yr), ex_def_bam, "| образ відновлено:", bool(np.array_equal(xr, numbers[2])),
    "Sim. steps", steps_b)
RESULTS["example"] = {"hopfield_train": ex_hop, "hopfield_train_52": ex_hop_52, "zero_net": zero_net, "bam_train": ex_bam, "defaced_hopfield": ex_def_hop,
                      "defaced_hopfield_steps": steps, "defaced_bam": ex_def_bam,
                      "overlap": (numbers @ numbers.T / 15).round(3).tolist()}
log("Перекриття еталонів (x_i . x_j / n):\n", np.round(numbers @ numbers.T / 15, 3))

# =============================================================================== ЧАСТИНА Б
SKIP_MNIST = "--skip-mnist" in sys.argv
if not SKIP_MNIST:
    log("\n" + "=" * 80)
    log("ЧАСТИНА Б. Контрольний приклад 2: згорткова мережа на MNIST")
    log("=" * 80)
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    img_height = img_width = 28
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    X_train = x_train.reshape(x_train.shape[0], img_width, img_height, 1).astype("float32") / 255
    X_test = x_test.reshape(x_test.shape[0], img_width, img_height, 1).astype("float32") / 255
    Y_train = tf.keras.utils.to_categorical(y_train, 10)
    Y_test = tf.keras.utils.to_categorical(y_test, 10)
    log(f"Кількість train-зобр.: {x_train.shape[0]}, висота/ширина: {x_train.shape[1]}x{x_train.shape[2]}px")
    log(f"Кількість test-зобр.: {x_test.shape[0]}, висота/ширина: {x_test.shape[1]}x{x_test.shape[2]}px")

    plt.figure(figsize=(8, 5))
    for i in range(15):
        plt.subplot(3, 5, i + 1)
        plt.imshow(X_train[i].reshape(img_width, img_height), cmap="gray")
        plt.title(np.argmax(Y_train[i]))
        plt.axis("off")
    savefig("fig03_mnist_samples.png")

    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(img_height, img_width, 1)),
        tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    summary = []
    model.summary(print_fn=lambda s, **kw: summary.append(s))
    log("\n".join(summary))
    n_epochs = 6
    t0 = time.time()
    hist = model.fit(X_train, Y_train, batch_size=128, epochs=n_epochs, validation_split=0.1, verbose=2)
    for e in range(n_epochs):
        log(f"Epoch {e + 1}/{n_epochs} - accuracy: {hist.history['accuracy'][e]:.4f} - loss: "
            f"{hist.history['loss'][e]:.4f} - val_accuracy: {hist.history['val_accuracy'][e]:.4f} - "
            f"val_loss: {hist.history['val_loss'][e]:.4f}")
    log(f"Час навчання: {time.time() - t0:.0f} с")
    test_loss, test_accuracy = model.evaluate(X_test, Y_test, verbose=0)
    log("Accuracy:", round(test_accuracy, 4))
    # Розпізнавання нового зображення: беремо цифру з тестової вибірки, якої мережа не бачила
    image_array = X_test[0].reshape((1, img_width, img_height, 1))
    predicted_class = int(np.argmax(model.predict(image_array, verbose=0)))
    log(f"Модель розпізнала цифру: {predicted_class} (справжня: {y_test[0]})")
    RESULTS["mnist"] = {"history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
                        "test_accuracy": float(test_accuracy), "params": int(model.count_params())}

    if HAS_PHOTO:
        # Розпізнавання власноруч написаної цифри
        image_path = MY_MNIST
        image = Image.open(image_path).convert("L")  # конвертація в зображення відтінків сірого
        image = image.resize((img_width, img_height))  # зміна розмірності зображення на 28x28 пікселів
        image_array = np.array(image).astype("float32") / 255
        image_array = image_array.reshape((1, img_width, img_height, 1))
        predictions = model.predict(image_array, verbose=0)
        predicted_class = int(np.argmax(predictions))
        log(f"\nВласноруч написана цифра ({image_path.name}): модель розпізнала цифру {predicted_class} "
            f"(написано {MY_DIGIT_LABEL}), ймовірність {predictions[0][predicted_class]:.4f}")
        log("Ймовірності класів:", " ".join(f"{d}:{p:.3f}" for d, p in enumerate(predictions[0])))
        RESULTS["mnist"]["my_digit"] = {"pred": predicted_class, "probs": predictions[0].tolist(),
                                        "label": MY_DIGIT_LABEL}
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.6]})
        ax[0].imshow(Image.open(MY_PHOTO))
        ax[0].set_title("фото")
        ax[1].imshow(image_array.reshape(img_width, img_height), cmap="gray")
        ax[1].set_title(f"вхід мережі 28×28 → {predicted_class}")
        for a in ax[:2]:
            a.axis("off")
        ax[2].bar(range(10), predictions[0],
                  color=["tab:red" if d == predicted_class else "tab:gray" for d in range(10)])
        ax[2].set_xticks(range(10))
        ax[2].set_ylim(0, 1)
        ax[2].set_xlabel("цифра")
        ax[2].set_title("ймовірності (softmax)")
        savefig("fig03a_my_digit_mnist.png")

# =============================================================================== ЧАСТИНА В
log("\n" + "=" * 80)
log("ЧАСТИНА В. Індивідуальне завдання: UCI Semeion Handwritten Digit")
log("=" * 80)
raw = np.loadtxt(DATA)
pixels, labels = raw[:, :256], raw[:, 256:].argmax(axis=1)
S = np.where(pixels > 0.5, 1.0, -1.0)  # біполярна форма: чорний піксель +1, білий -1
log("Розмір набору:", raw.shape, "| пікселів в образі:", S.shape[1], "(сітка 16x16)")
log("Кількість зразків кожної цифри:", dict(zip(range(10), np.bincount(labels).tolist())))
log("Частка чорних пікселів:", round(float((S > 0).mean()), 3))
RESULTS["data"] = {"n": int(len(S)), "counts": np.bincount(labels).tolist(), "black_share": float((S > 0).mean())}

# Приклади рукописних цифр: по 2 зразки кожної цифри
idx = [np.flatnonzero(labels == d)[k] for k in (0, 1) for d in range(10)]
show_patterns(S[idx], (16, 16), [str(labels[i]) for i in idx], "fig04_semeion_samples.png", cols=10)

# Поділ на навчальну (70 %) і тестову (30 %) частини: еталони будуються і CNN навчається лише за навчальною
idx_tr, idx_te = train_test_split(np.arange(len(S)), test_size=0.3, stratify=labels, random_state=SEED)
log(f"Навчальна частина: {len(idx_tr)} зразків, тестова: {len(idx_te)}")


def make_prototypes(threshold):
    """Еталон цифри: піксель чорний, якщо він чорний щонайменше в частці threshold навчальних зразків цієї цифри."""
    return np.array([np.where(pixels[idx_tr][labels[idx_tr] == d].mean(axis=0) >= threshold, 1.0, -1.0)
                     for d in range(10)])


def nearest_class(patterns, x):
    """Еталон із найменшою відстанню Хеммінга (найбільшим скалярним добутком)."""
    return int(np.argmax(patterns @ x))


# Поріг обираємо за навчальною частиною: частка зразків, які найближчі до еталона своєї цифри
thr_rows = []
for thr in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    Pt = make_prototypes(thr)
    acc = float(np.mean([nearest_class(Pt, S[i]) == labels[i] for i in idx_tr]))
    thr_rows.append({"threshold": thr, "nearest_acc": acc, "black": float((Pt > 0).mean())})
    log(f"поріг {thr:.2f}: чорних пікселів в еталонах {100 * (Pt > 0).mean():.1f} %, "
        f"зразків, найближчих до еталона своєї цифри, {100 * acc:.1f} %")
THR = max(thr_rows, key=lambda r: r["nearest_acc"])["threshold"]
log("Обраний поріг:", THR)
RESULTS["threshold"] = {"rows": thr_rows, "best": THR}
P = make_prototypes(THR)
show_patterns([make_prototypes(0.5)[d] for d in range(10)], (16, 16), [f"поріг 0,5: {d}" for d in range(10)],
              "fig05a_prototypes_050.png", cols=10)
show_patterns(P, (16, 16), [f"еталон {d}" for d in range(10)], "fig05_prototypes.png", cols=10)

# Асоційовані образи для BAM: друковані цифри шрифту 7x5
FONT = ["01110 10001 10011 10101 11001 10001 01110", "00100 01100 00100 00100 00100 00100 01110",
        "01110 10001 00001 00010 00100 01000 11111", "11111 00010 00100 00010 00001 10001 01110",
        "00010 00110 01010 10010 11111 00010 00010", "11111 10000 11110 00001 00001 10001 01110",
        "00110 01000 10000 11110 10001 10001 01110", "11111 00001 00010 00100 01000 01000 01000",
        "01110 10001 10001 01110 10001 10001 01110", "01110 10001 10001 01111 00001 00010 01100"]
G = np.array([[1.0 if c == "1" else -1.0 for c in s.replace(" ", "")] for s in FONT])
show_patterns(G, (7, 5), [f"код {d}" for d in range(10)], "fig06_glyphs.png", cols=10)

overlap = P @ P.T / P.shape[1]
off = overlap[~np.eye(10, dtype=bool)]
log("\nПерекриття еталонів (x_i . x_j / 256):")
log(np.round(overlap, 2))
log(f"Середнє перекриття різних еталонів: {off.mean():.3f}, максимальне: {off.max():.3f}")
RESULTS["overlap"] = {"mean": float(off.mean()), "max": float(off.max()), "matrix": overlap.round(3).tolist()}
plt.figure(figsize=(6, 5))
plt.imshow(overlap, cmap="viridis", vmin=0, vmax=1)
plt.colorbar(label="перекриття")
for i in range(10):
    for j in range(10):
        plt.text(j, i, f"{overlap[i, j]:.2f}", ha="center", va="center", fontsize=7,
                 color="black" if overlap[i, j] > 0.6 else "white")
plt.xticks(range(10))
plt.yticks(range(10))
plt.title("Перекриття еталонних образів")
savefig("fig07_overlap.png")


# ----------------------------------------------------------------- В.1 Хопфілд на еталонах
def stable_report(net, patterns, names):
    res = []
    for p, nm in zip(patterns, names):
        out, steps = net.run(p)
        ok = bool(np.array_equal(out, p))
        res.append({"digit": nm, "ok": ok, "steps": steps, "diff": int((out != p).sum())})
    return res


log("\nВ.1. Мережа Хопфілда (256 нейронів), правило Хебба, усі 10 еталонів")
hop_hebb = Hopfield(P, "hebb")
r_hebb = stable_report(hop_hebb, P, range(10))
for r in r_hebb:
    log(f"цифра {r['digit']}: розпізнано {r['ok']}, відмінних пікселів після збіжності {r['diff']}, кроків {r['steps']}")
out0, _ = hop_hebb.run(P[0])
spur = [hop_hebb.run(p)[0] for p in P]
show_patterns(spur, (16, 16), [f"вхід {d}" for d in range(10)], "fig08_hebb_spurious.png", cols=10,
              suptitle="Стани мережі Хопфілда (правило Хебба) після подачі еталонів")
log("Однакових стійких станів серед 10 результатів:", len({tuple(s) for s in spur}))


# Ємність мережі за правилом Хебба: для кожної кількості p перебираємо всі поєднання цифр
def capacity(make_net, check, max_p=10):
    rows = []
    for p in range(1, max_p + 1):
        combos = list(itertools.combinations(range(10), p))
        good = [c for c in combos if check(make_net(c), c)]
        rows.append({"p": p, "combos": len(combos), "stored": len(good), "share": len(good) / len(combos),
                     "example": list(good[0]) if good else None})
    return rows


def hop_check(net, c):
    return all(np.array_equal(net.run(P[k])[0], P[k]) for k in c)


cap_hop = capacity(lambda c: Hopfield(P[list(c)], "hebb"), hop_check)
log("\nЄмність мережі Хопфілда (правило Хебба): частка наборів із p цифр, де всі еталони стійкі")
for r in cap_hop:
    log(f"p = {r['p']:2d}: {r['stored']:3d} з {r['combos']:3d} ({100 * r['share']:.1f} %), приклад {r['example']}")
p_max_hebb = max(r["p"] for r in cap_hop if r["stored"])
HEBB_SET = cap_hop[p_max_hebb - 1]["example"]
log(f"Найбільша кількість цифр, яку запам'ятовує мережа Хебба: {p_max_hebb}, набір {HEBB_SET}")
log(f"Теоретична оцінка для некорельованих образів: 0,138 * n = {0.138 * 256:.1f}")

# Для порівняння - випадкові некорельовані образи тієї ж розмірності
rand_cap = []
for p in range(5, 61, 5):
    ok = 0
    for t in range(20):
        R = rng.choice([-1.0, 1.0], size=(p, 256))
        net = Hopfield(R, "hebb")
        ok += all(np.array_equal(net.run(x)[0], x) for x in R)
    rand_cap.append({"p": p, "share": ok / 20})
log("Випадкові образи 256 пікселів (20 повторів):", [(r["p"], r["share"]) for r in rand_cap])

log("\nВ.1. Мережа Хопфілда, проекційне правило (псевдообернена матриця), усі 10 еталонів")
hop_pinv = Hopfield(P, "pinv")
r_pinv = stable_report(hop_pinv, P, range(10))
for r in r_pinv:
    log(f"цифра {r['digit']}: розпізнано {r['ok']}, кроків {r['steps']}")
log("Матриця ваг симетрична:", np.allclose(hop_pinv.W, hop_pinv.W.T))
RESULTS["hopfield"] = {"hebb_all": r_hebb, "capacity": cap_hop, "p_max_hebb": p_max_hebb, "hebb_set": HEBB_SET,
                       "random_capacity": rand_cap, "pinv_all": r_pinv,
                       "hebb_distinct_states": len({tuple(s) for s in spur})}

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar([r["p"] for r in cap_hop], [100 * r["share"] for r in cap_hop], color="tab:blue")
ax[0].set_xlabel("кількість еталонів p")
ax[0].set_ylabel("наборів, збережених повністю, %")
ax[0].set_title("Цифри Semeion (правило Хебба)")
ax[0].set_xticks(range(1, 11))
ax[1].plot([r["p"] for r in rand_cap], [100 * r["share"] for r in rand_cap], "o-", color="tab:orange")
ax[1].axvline(0.138 * 256, color="gray", ls="--", label="0,138·n = 35")
ax[1].set_xlabel("кількість еталонів p")
ax[1].set_ylabel("наборів, збережених повністю, %")
ax[1].set_title("Випадкові некорельовані образи (правило Хебба)")
ax[1].legend()
savefig("fig09_capacity.png")


# ----------------------------------------------------------------- В.2 спотворені образи
def noise_curve(net, patterns, trials=40, seed=SEED):
    r = np.random.default_rng(seed)
    out = []
    for frac in NOISE_LEVELS:
        ok = wrong = 0
        for k, p in enumerate(patterns):
            for t in range(trials):
                res, _ = net.run(distort(p, frac, r))
                if np.array_equal(res, p):
                    ok += 1
                elif any(np.array_equal(res, q) for q in patterns):
                    wrong += 1
        n = trials * len(patterns)
        out.append({"noise": frac, "correct": ok / n, "other_pattern": wrong / n, "spurious": (n - ok - wrong) / n})
    return out


log("\nВ.2. Відновлення спотворених еталонів (інвертовано частку пікселів, 40 спроб на еталон)")
nc_hebb = noise_curve(Hopfield(P[HEBB_SET], "hebb"), P[HEBB_SET])
nc_pinv = noise_curve(hop_pinv, P)
log(f"{'шум':>5} | Хебб, цифри {HEBB_SET}: вірно / інший еталон / хибний стан | проекційне, 10 цифр: ...")
for a, b in zip(nc_hebb, nc_pinv):
    log(f"{100 * a['noise']:4.0f}% | {100 * a['correct']:6.1f} {100 * a['other_pattern']:6.1f} "
        f"{100 * a['spurious']:6.1f} | {100 * b['correct']:6.1f} {100 * b['other_pattern']:6.1f} {100 * b['spurious']:6.1f}")
RESULTS["noise_hopfield"] = {"hebb": nc_hebb, "pinv": nc_pinv}

# Приклад відновлення: еталон, спотворений образ (20 % і 35 %), результат
demo_r = np.random.default_rng(7)
demo = []
titles = []
for d in (3, 5, 8):
    for frac in (0.20, 0.35):
        noisy = distort(P[d], frac, demo_r)
        res, steps = hop_pinv.run(noisy)
        demo += [P[d], noisy, res]
        titles += [f"еталон {d}", f"шум {int(frac * 100)} %", f"результат ({steps} кр.)"]
show_patterns(demo, (16, 16), titles, "fig10_hopfield_recall.png", cols=6)

plt.figure(figsize=(8, 4.5))
x = [100 * a["noise"] for a in nc_pinv]
plt.plot(x, [100 * a["correct"] for a in nc_pinv], "o-", label="проекційне правило, 10 цифр")
plt.plot(x, [100 * a["correct"] for a in nc_hebb], "s-", label=f"правило Хебба, цифри {HEBB_SET}")
plt.plot(x, [100 * a["spurious"] for a in nc_pinv], "o--", color="tab:blue", alpha=0.5,
         label="проекційне: хибні стани")
plt.xlabel("спотворено пікселів, %")
plt.ylabel("частка спроб, %")
plt.title("Мережа Хопфілда: відновлення спотворених еталонів")
plt.grid(alpha=0.3)
plt.legend()
savefig("fig11_hopfield_noise.png")


# ----------------------------------------------------------------- В.3 рукописні зразки
def attractor_class(net, patterns, x):
    """Подає образ у мережу; якщо вона зійшлася до еталона - повертає його номер, інакше -1 (хибний стан)."""
    res, _ = net.run(x)
    for k, p in enumerate(patterns):
        if np.array_equal(res, p):
            return k
    return -1


log(f"\nВ.3. Розпізнавання рукописних цифр тестової частини ({len(idx_te)} зразків) мережею Хопфілда "
    "(проекційне правило)")
St, yt = S[idx_te], labels[idx_te]
hop_pred = np.array([attractor_class(hop_pinv, P, x) for x in St])
nn_pred = np.array([nearest_class(P, x) for x in St])
dist = (St != P[yt]).mean(axis=1)
hop_acc = float((hop_pred == yt).mean())
hop_spur = float((hop_pred == -1).mean())
nn_acc = float((nn_pred == yt).mean())
log(f"Середня відмінність рукописного зразка від еталона своєї цифри: {100 * dist.mean():.1f} % пікселів "
    f"(медіана {100 * np.median(dist):.1f} %, максимум {100 * dist.max():.1f} %)")
log(f"Хопфілд: вірно {100 * hop_acc:.1f} %, інша цифра {100 * ((hop_pred != yt) & (hop_pred >= 0)).mean():.1f} %, "
    f"хибний стан {100 * hop_spur:.1f} %")
log(f"Найближчий еталон (відстань Хеммінга): вірно {100 * nn_acc:.1f} %")
per_digit = [{"digit": d, "hopfield": float((hop_pred[yt == d] == d).mean()),
              "nearest": float((nn_pred[yt == d] == d).mean()),
              "dist": float(dist[yt == d].mean())} for d in range(10)]
for r in per_digit:
    log(f"цифра {r['digit']}: Хопфілд {100 * r['hopfield']:.1f} %, найближчий еталон {100 * r['nearest']:.1f} %, "
        f"відмінність від еталона {100 * r['dist']:.1f} %")
bins = [0, 0.15, 0.20, 0.25, 0.30, 1.0]
by_dist = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (dist >= lo) & (dist < hi)
    by_dist.append({"lo": lo, "hi": hi, "n": int(m.sum()), "hopfield": float((hop_pred[m] == yt[m]).mean()),
                    "spurious": float((hop_pred[m] == -1).mean())})
    log(f"відмінність {100 * lo:.0f}-{100 * hi:.0f} %: зразків {m.sum()}, Хопфілд вірно "
        f"{100 * by_dist[-1]['hopfield']:.1f} %, хибний стан {100 * by_dist[-1]['spurious']:.1f} %")
RESULTS["handwritten"] = {"hopfield_acc": hop_acc, "hopfield_spurious": hop_spur, "nearest_acc": nn_acc,
                          "dist_mean": float(dist.mean()), "dist_median": float(np.median(dist)),
                          "per_digit": per_digit, "by_dist": by_dist}

# Приклади: рукописний зразок -> стан мережі
ex_idx = [np.flatnonzero(yt == d)[0] for d in range(10)]
show_patterns(list(St[ex_idx]) + [hop_pinv.run(St[i])[0] for i in ex_idx], (16, 16),
              [f"зразок {yt[i]}" for i in ex_idx] + [f"→ {hop_pred[i] if hop_pred[i] >= 0 else 'хибний'}"
                                                       for i in ex_idx], "fig12_handwritten_recall.png", cols=10)

# ----------------------------------------------------------------- В.4 BAM
log("\nВ.4. Мережа BAM: X - еталон цифри (256 нейронів), Y - друкована цифра 7x5 (35 нейронів)")


def bam_pairs_report(bam, X, Y, names):
    rows = []
    for x, y, nm in zip(X, Y, names):
        xr, yr, steps = bam.run(x)
        xb, yb, _ = bam.run_from_y(y)
        rows.append({"digit": nm, "fwd": bool(np.array_equal(yr, y)), "x_stable": bool(np.array_equal(xr, x)),
                     "bwd": bool(np.array_equal(xb, x)), "steps": steps,
                     "y_diff": int((yr != y).sum())})
    return rows


bam_all = BAM(P, G, "kosko")
r_bam_all = bam_pairs_report(bam_all, P, G, range(10))
log("BAM (Косько), усі 10 пар:")
for r in r_bam_all:
    log(f"цифра {r['digit']}: X->Y {r['fwd']} (помилкових бітів коду {r['y_diff']}), Y->X {r['bwd']}, "
        f"кроків {r['steps']}")


def bam_check(net, c):
    return all(np.array_equal(net.run(P[k])[1], G[k]) and np.array_equal(net.run_from_y(G[k])[0], P[k]) for k in c)


cap_bam = capacity(lambda c: BAM(P[list(c)], G[list(c)], "kosko"), bam_check, max_p=6)
log("Ємність BAM (Косько): частка наборів із p пар, де всі пари відтворюються в обидва боки")
for r in cap_bam:
    log(f"p = {r['p']:2d}: {r['stored']:3d} з {r['combos']:3d} ({100 * r['share']:.1f} %), приклад {r['example']}")
p_max_bam = max(r["p"] for r in cap_bam if r["stored"])
BAM_SET = cap_bam[p_max_bam - 1]["example"]
log(f"Найбільша кількість пар для BAM Косько: {p_max_bam}, набір {BAM_SET}")

bam_sub = BAM(P[BAM_SET], G[BAM_SET], "kosko")
r_bam_sub = bam_pairs_report(bam_sub, P[BAM_SET], G[BAM_SET], BAM_SET)
log(f"BAM (Косько), пари {BAM_SET}:")
for r in r_bam_sub:
    log(f"цифра {r['digit']}: X->Y {r['fwd']}, Y->X {r['bwd']}, кроків {r['steps']}")

bam_pinv = BAM(P, G, "pinv")
r_bam_pinv = bam_pairs_report(bam_pinv, P, G, range(10))
log("BAM з проекційним правилом, усі 10 пар:")
for r in r_bam_pinv:
    log(f"цифра {r['digit']}: X->Y {r['fwd']}, Y->X {r['bwd']}, кроків {r['steps']}")


def bam_noise(bam, X, Y, trials=40, seed=SEED):
    """Шум на вході X (рукописний образ) -> чи отримано правильний код Y; шум на Y -> чи відновлено X."""
    r = np.random.default_rng(seed)
    rows = []
    for frac in NOISE_LEVELS:
        ok_f = ok_b = 0
        for x, y in zip(X, Y):
            for t in range(trials):
                ok_f += np.array_equal(bam.run(distort(x, frac, r))[1], y)
                ok_b += np.array_equal(bam.run_from_y(distort(y, frac, r))[0], x)
        n = trials * len(X)
        rows.append({"noise": frac, "x_to_y": ok_f / n, "y_to_x": ok_b / n})
    return rows


bn_sub = bam_noise(bam_sub, P[BAM_SET], G[BAM_SET])
bn_pinv = bam_noise(bam_pinv, P, G)
log(f"{'шум':>5} | Косько {BAM_SET}: X->Y  Y->X | проекційна, 10 пар: X->Y  Y->X")
for a, b in zip(bn_sub, bn_pinv):
    log(f"{100 * a['noise']:4.0f}% | {100 * a['x_to_y']:6.1f} {100 * a['y_to_x']:6.1f} | "
        f"{100 * b['x_to_y']:6.1f} {100 * b['y_to_x']:6.1f}")

bam_pred = []
for x in St:
    yr = bam_pinv.run(x)[1]
    hit = [k for k in range(10) if np.array_equal(yr, G[k])]
    bam_pred.append(hit[0] if hit else -1)
bam_pred = np.array(bam_pred)
bam_acc = float((bam_pred == yt).mean())
bam_spur = float((bam_pred == -1).mean())
log(f"BAM (проекційна) на {len(idx_te)} рукописних зразках тестової частини: правильний код {100 * bam_acc:.1f} %, "
    f"код, що не відповідає жодній цифрі, {100 * bam_spur:.1f} %")
RESULTS["bam"] = {"kosko_all": r_bam_all, "capacity": cap_bam, "p_max": p_max_bam, "set": BAM_SET,
                  "kosko_set": r_bam_sub, "pinv_all": r_bam_pinv, "noise_kosko": bn_sub, "noise_pinv": bn_pinv,
                  "handwritten_acc": bam_acc, "handwritten_spurious": bam_spur}

# Візуалізація роботи BAM: X -> Y та Y -> X
demo_r = np.random.default_rng(11)
imgs, ttl = [], []
for d in (0, 4, 7):
    noisy = distort(P[d], 0.25, demo_r)
    xr, yr, _ = bam_pinv.run(noisy)
    imgs += [noisy, yr.reshape(7, 5), xr]
    ttl += [f"X: {d}, шум 25 %", "Y (код)", "X відновлено"]
fig, axes = plt.subplots(1, 9, figsize=(13, 2.2))
for ax, im, t in zip(axes, imgs, ttl):
    ax.imshow(np.asarray(im).reshape((7, 5) if np.size(im) == 35 else (16, 16)), cmap="gray_r", vmin=-1, vmax=1)
    ax.set_title(t, fontsize=8)
    ax.axis("off")
savefig("fig13_bam_recall.png")

plt.figure(figsize=(8, 4.5))
x = [100 * a["noise"] for a in bn_pinv]
plt.plot(x, [100 * a["x_to_y"] for a in bn_pinv], "o-", label="проекційна BAM, 10 пар: X → Y")
plt.plot(x, [100 * a["y_to_x"] for a in bn_pinv], "o--", label="проекційна BAM, 10 пар: Y → X")
plt.plot(x, [100 * a["x_to_y"] for a in bn_sub], "s-", label=f"BAM Косько, пари {BAM_SET}: X → Y")
plt.plot(x, [100 * a["y_to_x"] for a in bn_sub], "s--", label=f"BAM Косько, пари {BAM_SET}: Y → X")
plt.xlabel("спотворено пікселів, %")
plt.ylabel("пару відтворено правильно, %")
plt.title("BAM: відтворення асоційованих образів за спотвореним входом")
plt.grid(alpha=0.3)
plt.legend(fontsize=8)
savefig("fig14_bam_noise.png")

# ----------------------------------------------------------------- В.5 CNN
log("\nВ.5. Згорткова мережа (CNN) на наборі Semeion")
import tensorflow as tf

tf.keras.utils.set_random_seed(SEED)
X01 = pixels.reshape(-1, 16, 16, 1).astype("float32")
Y_cat = tf.keras.utils.to_categorical(labels, 10)
log(f"Навчальна вибірка: {len(idx_tr)}, тестова: {len(idx_te)}")


def build_cnn():
    """Архітектура з методичних вказівок; padding="same" - бо зображення лише 16x16, dropout - проти перенавчання."""
    model = tf.keras.models.Sequential([
        tf.keras.layers.Input(shape=(16, 16, 1)),
        tf.keras.layers.Conv2D(32, kernel_size=(3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Conv2D(64, kernel_size=(3, 3), activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    return model


cnn = build_cnn()
summary = []
cnn.summary(print_fn=lambda s, **kw: summary.append(s))
log("\n".join(summary))
cnn_epochs = 40
hist = cnn.fit(X01[idx_tr], Y_cat[idx_tr], batch_size=32, epochs=cnn_epochs, validation_split=0.1, verbose=0)
for e in list(range(0, cnn_epochs, 5)) + [cnn_epochs - 1]:
    log(f"Epoch {e + 1}/{cnn_epochs} - accuracy: {hist.history['accuracy'][e]:.4f} - loss: "
        f"{hist.history['loss'][e]:.4f} - val_accuracy: {hist.history['val_accuracy'][e]:.4f} - "
        f"val_loss: {hist.history['val_loss'][e]:.4f}")
train_loss, train_acc = cnn.evaluate(X01[idx_tr], Y_cat[idx_tr], verbose=0)
test_loss, test_acc = cnn.evaluate(X01[idx_te], Y_cat[idx_te], verbose=0)
cnn_pred = cnn.predict(X01[idx_te], verbose=0).argmax(axis=1)
cm = confusion_matrix(labels[idx_te], cnn_pred)
log(f"Accuracy (навчальна): {train_acc:.4f}; Accuracy (тестова): {test_acc:.4f}")
log("Матриця невідповідностей (рядки - справжня цифра, стовпці - розпізнана):")
log(cm)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(hist.history["accuracy"], label="навчальна")
ax[0].plot(hist.history["val_accuracy"], label="валідаційна")
ax[0].set_xlabel("епоха")
ax[0].set_ylabel("accuracy")
ax[0].legend()
ax[0].grid(alpha=0.3)
ax[1].plot(hist.history["loss"], label="навчальна")
ax[1].plot(hist.history["val_loss"], label="валідаційна")
ax[1].set_xlabel("епоха")
ax[1].set_ylabel("loss (categorical crossentropy)")
ax[1].legend()
ax[1].grid(alpha=0.3)
savefig("fig15_cnn_history.png")

plt.figure(figsize=(5.5, 4.8))
plt.imshow(cm, cmap="Blues")
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > 30 else "black")
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel("розпізнана цифра")
plt.ylabel("справжня цифра")
plt.title("CNN: матриця невідповідностей (тестова вибірка)")
savefig("fig16_cnn_confusion.png")

# Друга CNN навчається на розширеній вибірці: до кожного навчального зразка додано 2 спотворені копії
# (інвертовано випадкову частку пікселів від 0 до 30 %)
r_aug = np.random.default_rng(SEED)
aug_x = [S[i] for i in idx_tr] + [distort(S[i], r_aug.uniform(0, 0.3), r_aug) for i in idx_tr for _ in range(2)]
aug_y = np.concatenate([labels[idx_tr], np.repeat(labels[idx_tr], 2)])  # копії йдуть парами
X_aug = ((np.array(aug_x) + 1) / 2).reshape(-1, 16, 16, 1).astype("float32")
tf.keras.utils.set_random_seed(SEED)
cnn_aug = build_cnn()
cnn_aug.fit(X_aug, tf.keras.utils.to_categorical(aug_y, 10), batch_size=32, epochs=cnn_epochs, verbose=0)
aug_test_acc = cnn_aug.evaluate(X01[idx_te], Y_cat[idx_te], verbose=0)[1]
log(f"\nCNN, навчена на спотворених зразках ({len(aug_y)} образів): Accuracy (тестова) {aug_test_acc:.4f}")

if HAS_PHOTO:
    log("\nВласноруч написана цифра (фото) у форматі Semeion 16x16")
    # Зображення зменшуємо до 16x16; чорний піксель -> +1, білий -> -1
    my16 = np.where(np.array(Image.open(MY_SEMEION).convert("L").resize((16, 16))) < 128, 1.0, -1.0).ravel()
    my16_01 = ((my16 + 1) / 2).reshape(1, 16, 16, 1).astype("float32")
    p_cnn = cnn.predict(my16_01, verbose=0)[0]
    p_aug = cnn_aug.predict(my16_01, verbose=0)[0]
    hop_state, hop_steps = hop_pinv.run(my16)
    hop_my = attractor_class(hop_pinv, P, my16)
    near_my = nearest_class(P, my16)
    bam_y = bam_pinv.run(my16)[1]
    bam_my = next((k for k in range(10) if np.array_equal(bam_y, G[k])), -1)
    log(f"CNN: {int(p_cnn.argmax())} (ймовірність {p_cnn.max():.3f}); CNN зі спотвореннями: {int(p_aug.argmax())} "
        f"({p_aug.max():.3f}); Хопфілд: {hop_my if hop_my >= 0 else 'хибний стан'} (кроків {hop_steps}); "
        f"BAM: {bam_my if bam_my >= 0 else 'код не відповідає жодній цифрі'}; найближчий еталон: {near_my}")
    log(f"Відмінність від еталона «{MY_DIGIT_LABEL}»: {100 * (my16 != P[MY_DIGIT_LABEL]).mean():.1f} % пікселів")
    RESULTS["my_digit_semeion"] = {"cnn": int(p_cnn.argmax()), "cnn_p": float(p_cnn.max()),
                                   "cnn_aug": int(p_aug.argmax()), "cnn_aug_p": float(p_aug.max()),
                                   "hopfield": int(hop_my), "hopfield_steps": int(hop_steps), "bam": int(bam_my),
                                   "nearest": near_my, "dist": float((my16 != P[MY_DIGIT_LABEL]).mean()),
                                   "label": MY_DIGIT_LABEL}
    fig, ax = plt.subplots(1, 5, figsize=(13, 3))
    panels = [(my16, "фото → 16×16"), (P[MY_DIGIT_LABEL], f"еталон «{MY_DIGIT_LABEL}»"),
              (hop_state, f"Хопфілд → {hop_my if hop_my >= 0 else 'хибний'}"), (bam_y, f"BAM → {bam_my}")]
    for a, (im, t) in zip(ax, panels):
        a.imshow(np.asarray(im).reshape((7, 5) if np.size(im) == 35 else (16, 16)), cmap="gray_r", vmin=-1, vmax=1)
        a.set_title(t, fontsize=10)
        a.axis("off")
    ax[4].bar(range(10), p_cnn, color=["tab:red" if d == p_cnn.argmax() else "tab:gray" for d in range(10)])
    ax[4].set_xticks(range(10))
    ax[4].set_ylim(0, 1)
    ax[4].set_title(f"CNN → {int(p_cnn.argmax())}", fontsize=10)
    savefig("fig18_my_digit_semeion.png")

# Порівняння методів на тестовій вибірці при різному спотворенні рукописних зразків
log("\nВ.6. Порівняння на спотворених рукописних зразках тестової вибірки (інвертовано частку пікселів)")
r = np.random.default_rng(SEED)
compare = []
for frac in NOISE_LEVELS:
    noisy = np.array([distort(S[i], frac, r) for i in idx_te])
    y_true = labels[idx_te]
    noisy01 = ((noisy + 1) / 2).reshape(-1, 16, 16, 1).astype("float32")
    c_pred = cnn.predict(noisy01, verbose=0).argmax(axis=1)
    a_pred = cnn_aug.predict(noisy01, verbose=0).argmax(axis=1)
    h_pred = np.array([attractor_class(hop_pinv, P, x) for x in noisy])
    n_pred = np.array([nearest_class(P, x) for x in noisy])
    compare.append({"noise": frac, "cnn": float((c_pred == y_true).mean()), "cnn_aug": float((a_pred == y_true).mean()),
                    "hopfield": float((h_pred == y_true).mean()),
                    "hopfield_spurious": float((h_pred == -1).mean()), "nearest": float((n_pred == y_true).mean())})
    a = compare[-1]
    log(f"шум {100 * frac:4.0f} %: CNN {100 * a['cnn']:5.1f} % | CNN зі спотвореннями {100 * a['cnn_aug']:5.1f} % | Хопфілд {100 * a['hopfield']:5.1f} % "
        f"(хибних станів {100 * a['hopfield_spurious']:4.1f} %) | найближчий еталон {100 * a['nearest']:5.1f} %")
RESULTS["cnn"] = {"history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
                  "train_acc": float(train_acc), "test_acc": float(test_acc), "confusion": cm.tolist(),
                  "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)), "params": int(cnn.count_params()),
                  "per_digit": [float(cm[d, d] / cm[d].sum()) for d in range(10)], "aug_test_acc": float(aug_test_acc),
                  "aug_n": int(len(aug_y))}
RESULTS["compare"] = compare

plt.figure(figsize=(8, 4.5))
x = [100 * a["noise"] for a in compare]
plt.plot(x, [100 * a["cnn"] for a in compare], "o-", label="CNN")
plt.plot(x, [100 * a["cnn_aug"] for a in compare], "o--", label="CNN, навчена на спотворених зразках")
plt.plot(x, [100 * a["hopfield"] for a in compare], "s-", label="мережа Хопфілда (проекційне правило)")
plt.plot(x, [100 * a["nearest"] for a in compare], "^-", label="найближчий еталон (Хеммінг)")
plt.axhline(10, color="gray", ls=":", label="випадкове вгадування")
plt.xlabel("додатково спотворено пікселів, %")
plt.ylabel("точність розпізнавання, %")
plt.title("Розпізнавання рукописних цифр Semeion (тестова вибірка)")
plt.grid(alpha=0.3)
plt.legend()
savefig("fig17_compare_noise.png")

# =============================================================================== В.7
# Сучасна (неперервна) мережа Хопфілда з пакета hopfield-layers (PyTorch).
# Оновлення стану: xi_new = X^T softmax(beta * X xi), X - збережені образи (рядки), beta - «різкість» вибору.
import torch
from hflayers import Hopfield as HopfieldLayer


class ModernHopfield:
    """Сучасна мережа Хопфілда як асоціативна пам'ять: шар Hopfield без навчуваних проекцій і нормалізацій."""

    def __init__(self, patterns, beta):
        self.X = torch.tensor(np.asarray(patterns), dtype=torch.float32).unsqueeze(0)  # (1, p, n)
        self.layer = HopfieldLayer(
            input_size=self.X.shape[2], scaling=beta, update_steps_max=0,  # один крок оновлення за виклик
            normalize_stored_pattern=False, normalize_stored_pattern_affine=False,
            normalize_state_pattern=False, normalize_state_pattern_affine=False,
            normalize_pattern_projection=False, normalize_pattern_projection_affine=False,
            stored_pattern_as_static=True, state_pattern_as_static=True, pattern_projection_as_static=True,
            disable_out_projection=True)

    def step(self, states):
        """Один крок для пакета станів (k x n): неперервний результат переводимо в +-1 (при 0 - попередній стан)."""
        q = torch.tensor(states, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out = self.layer((self.X, q, self.X)).squeeze(0).numpy().astype(float)
        new = np.sign(out)
        new[new == 0] = states[new == 0]
        return new

    def run_batch(self, states, max_steps=20):
        s = np.atleast_2d(np.asarray(states, dtype=float)).copy()
        for _ in range(max_steps):
            new = self.step(s)
            if np.array_equal(new, s):
                break
            s = new
        return s

    def run(self, x, max_steps=20):
        """Той самий інтерфейс, що й у класичної мережі: стан і кількість кроків до стійкого стану."""
        s = np.asarray(x, dtype=float)[None, :].copy()
        for step in range(1, max_steps + 1):
            new = self.step(s)
            if np.array_equal(new, s):
                return s[0], step
            s = new
        return s[0], max_steps


def memory_classes(net, stored, stored_labels, states):
    """Подає образи в мережу; якщо стан збігся з одним зі збережених образів - повертає його мітку, інакше -1."""
    res = net.run_batch(states)
    index = {row.tobytes(): lab for row, lab in zip(stored.astype(float), stored_labels)}
    return np.array([index.get(x.tobytes(), -1) for x in res])


torch.manual_seed(SEED)
log("\nВ.7. Сучасна мережа Хопфілда (пакет hopfield-layers, PyTorch", torch.__version__ + ")")
modern3 = ModernHopfield(numbers, beta=1.0)
m3 = [bool(np.array_equal(modern3.run(x)[0], x)) for x in numbers]
m3_bad, m3_steps = modern3.run(test_numbers)
log("Контрольний приклад 5x3: еталони «1», «2», «3» стійкі:", m3,
    "| спотворена «3» відновлена:", bool(np.array_equal(m3_bad, numbers[2])), f"(кроків {m3_steps})")

MODERN_BETAS = [0.01, 0.02, 0.05, 0.1, 1.0]
modern_beta = []
for beta in MODERN_BETAS:
    mh = ModernHopfield(P, beta)
    stable = int(sum(np.array_equal(mh.run(p)[0], p) for p in P))
    hw = memory_classes(mh, P, np.arange(10), S[idx_te])
    modern_beta.append({"beta": beta, "stable": stable, "handwritten_acc": float((hw == labels[idx_te]).mean()),
                        "handwritten_spurious": float((hw == -1).mean())})
    log(f"beta = {beta:<5}: стійких еталонів {stable}/10 | рукописні (тест): "
        f"{100 * modern_beta[-1]['handwritten_acc']:.1f} % (хибних станів {100 * modern_beta[-1]['handwritten_spurious']:.1f} %)")

MODERN_BETA = 1.0
modern10 = ModernHopfield(P, MODERN_BETA)
nc_modern = noise_curve(modern10, P)
log(f"\nВідновлення спотворених еталонів (beta = {MODERN_BETA}), 40 спроб на еталон: "
    "шум | сучасна: вірно / інший еталон / хибний стан | класична (проекційне): вірно")
for a, b in zip(nc_modern, nc_pinv):
    log(f"{100 * a['noise']:4.0f}% | {100 * a['correct']:6.1f} {100 * a['other_pattern']:6.1f} "
        f"{100 * a['spurious']:6.1f} | {100 * b['correct']:6.1f}")

# Пам'ять з усіх навчальних зразків: класична мережа на 256 нейронах вмістила б лише ~35 некорельованих образів
modern_all = ModernHopfield(S[idx_tr], MODERN_BETA)
all_stable = int((modern_all.run_batch(S[idx_tr]) == S[idx_tr]).all(axis=1).sum())
log(f"\nПам'ять з усіх {len(idx_tr)} навчальних зразків: стійких станів {all_stable} з {len(idx_tr)}")
r = np.random.default_rng(SEED)
modern_cmp = []
for frac in NOISE_LEVELS:
    noisy = np.array([distort(S[i], frac, r) for i in idx_te])
    p10 = memory_classes(modern10, P, np.arange(10), noisy)
    pall = memory_classes(modern_all, S[idx_tr], labels[idx_tr], noisy)
    modern_cmp.append({"noise": frac, "modern10": float((p10 == labels[idx_te]).mean()),
                       "modern_all": float((pall == labels[idx_te]).mean()),
                       "modern_all_spurious": float((pall == -1).mean())})
    a, c = modern_cmp[-1], next(x for x in compare if x["noise"] == frac)
    log(f"шум {100 * frac:4.0f} %: сучасна, 10 еталонів {100 * a['modern10']:5.1f} % | сучасна, {len(idx_tr)} зразків "
        f"{100 * a['modern_all']:5.1f} % | класична {100 * c['hopfield']:5.1f} % | CNN зі спотвореннями "
        f"{100 * c['cnn_aug']:5.1f} %")
RESULTS["modern"] = {"example": {"stable": m3, "defaced": bool(np.array_equal(m3_bad, numbers[2])),
                                 "defaced_steps": int(m3_steps)},
                     "beta": modern_beta, "beta_main": MODERN_BETA, "noise": nc_modern,
                     "all_stable": all_stable, "n_train": int(len(idx_tr)), "compare": modern_cmp}

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
x = [100 * a["noise"] for a in nc_pinv]
ax[0].plot(x, [100 * a["correct"] for a in nc_pinv], "o-", label="класична, проекційне правило")
ax[0].plot(x, [100 * a["correct"] for a in nc_modern], "s-", label=f"сучасна, beta = {MODERN_BETA}")
ax[0].set_title("Відновлення спотворених еталонів (10 цифр)")
x = [100 * a["noise"] for a in compare]
ax[1].plot(x, [100 * a["hopfield"] for a in compare], "o-", label="класична, 10 еталонів")
ax[1].plot(x, [100 * a["modern10"] for a in modern_cmp], "s-", label="сучасна, 10 еталонів")
ax[1].plot(x, [100 * a["modern_all"] for a in modern_cmp], "^-", label=f"сучасна, {len(idx_tr)} зразків")
ax[1].plot(x, [100 * a["cnn_aug"] for a in compare], "--", color="gray", label="CNN зі спотвореннями")
ax[1].set_title("Розпізнавання рукописних цифр (тестова вибірка)")
for a in ax:
    a.set_xlabel("спотворено пікселів, %")
    a.set_ylabel("точність, %")
    a.grid(alpha=0.3)
    a.legend()
savefig("fig19_modern_hopfield.png")

(OUT / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")
log("\nРезультати збережено в", OUT)
