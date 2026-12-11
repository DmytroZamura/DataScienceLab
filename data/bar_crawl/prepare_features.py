"""Підготовка ознак з набору UCI «Bar Crawl: Detecting Heavy Drinking» (варіант 1, ЛР 5 і ЛР 6).

Сирий файл акселерометра має 14 млн рядків (632 МБ), тому в репозиторії зберігається лише результат —
таблиця ознак features.csv. Цей скрипт показує, як її отримано, і дозволяє відтворити результат.

Запуск (з кореня проєкту):
    1) завантажити архів https://archive.ics.uci.edu/static/public/515/bar+crawl+detecting+heavy+drinking.zip
       і розпакувати його (всередині ще один архів data.zip);
    2) python data/bar_crawl/prepare_features.py <шлях до розпакованої папки data>

Що робить скрипт:
    - ріже сигнал акселерометра кожного учасника на вікна по 10 секунд (як у статті авторів набору);
    - для кожного вікна рахує 11 числових ознак руху;
    - додає мітку класу: 1 - учасник сп'янілий (TAC >= 0,08), 0 - тверезий (TAC < 0,08);
    - залишає вікна, де телефон рухався, і зберігає збалансовану випадкову вибірку.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WINDOW_MS = 10_000  # довжина вікна, мс
MIN_SAMPLES = 200  # мінімум вимірювань у вікні (частота ~40 Гц, тобто в нормі ~400)
TAC_LIMIT = 0.08  # поріг сп'яніння
MOVING_STD = 0.02  # вікно вважається «рухомим», якщо СКВ модуля прискорення більше за цей поріг (g)
MAX_G = 10  # більші значення модуля прискорення - збій датчика, а не рух людини
PER_CLASS = 750 # скільки вікон кожного класу залишити
G = 9.80665  # Android віддає прискорення в м/с², iPhone - в одиницях g
OUT = Path(__file__).resolve().parent / "features.csv"

FEATURES = ["std_x", "std_y", "std_z", "mean_mag", "std_mag", "min_mag", "max_mag", "jerk", "zcr", "skew_mag",
            "kurt_mag"]


def window_features(w: pd.DataFrame) -> dict:
    """11 ознак одного 10-секундного вікна."""
    # Віднімаємо середнє кожної осі: так зникає стала складова (сила тяжіння, яку частина телефонів
    # включає у вимірювання), і лишається тільки рух самої людини.
    x, y, z = (w[c].values - w[c].values.mean() for c in "xyz")
    mag = np.sqrt(x ** 2 + y ** 2 + z ** 2)  # модуль прискорення руху
    centered = mag - mag.mean()
    std = mag.std()
    return {
        "std_x": w["x"].std(ddof=0),  # розмах коливань за кожною віссю
        "std_y": w["y"].std(ddof=0),
        "std_z": w["z"].std(ddof=0),
        "mean_mag": mag.mean(),  # середня інтенсивність руху
        "std_mag": std,  # мінливість інтенсивності
        "min_mag": mag.min(),
        "max_mag": mag.max(),
        "jerk": np.abs(np.diff(mag)).mean(),  # середня різкість (зміна прискорення між сусідніми вимірами)
        "zcr": np.mean(centered[:-1] * centered[1:] < 0),  # частка змін знаку: наскільки часті коливання
        "skew_mag": np.mean(centered ** 3) / std ** 3 if std > 0 else 0.0,  # асиметрія розподілу
        "kurt_mag": np.mean(centered ** 4) / std ** 4 - 3 if std > 0 else 0.0,  # ексцес («гостроверхість»)
    }


def main(raw_dir: Path):
    acc = pd.read_csv(raw_dir / "all_accelerometer_data_pids_13.csv")
    acc = acc[acc["time"] > 0]
    phones = pd.read_csv(raw_dir / "phone_types.csv").set_index("pid")["phonetype"]

    rows = []
    for pid, part in acc.groupby("pid"):
        part = part.sort_values("time")
        if phones[pid] == "Android":  # зводимо одиниці вимірювання до g
            part = part.assign(x=part["x"] / G, y=part["y"] / G, z=part["z"] / G)
        tac = pd.read_csv(raw_dir / "clean_tac" / f"{pid}_clean_TAC.csv")
        t_tac = tac["timestamp"].values * 1000  # секунди -> мілісекунди
        part = part[(part["time"] >= t_tac[0]) & (part["time"] <= t_tac[-1])]
        for win_id, w in part.groupby(part["time"] // WINDOW_MS):
            if len(w) < MIN_SAMPLES:
                continue
            feats = window_features(w)
            center = win_id * WINDOW_MS + WINDOW_MS / 2
            feats["tac"] = float(np.interp(center, t_tac, tac["TAC_Reading"].values))  # TAC на момент вікна
            feats["pid"] = pid
            rows.append(feats)
        print(pid, phones[pid], "вікон усього:", len(rows))

    df = pd.DataFrame(rows)
    df["class"] = (df["tac"] >= TAC_LIMIT).astype(int)
    print("Усього вікон:", len(df), " частка сп'янілих:", round(df["class"].mean(), 3))

    print(df.groupby("pid")[["mean_mag", "std_mag", "max_mag"]].median().round(3))
    df = df[df["max_mag"] < MAX_G]  # відкидаємо вікна зі збоями датчика (значення в мільйони g)
    moving = df[df["std_mag"] > MOVING_STD]
    print("Вікон з рухом:", len(moving), " частка сп'янілих:", round(moving["class"].mean(), 3))
    sample = (pd.concat([moving[moving["class"] == c].sample(PER_CLASS, random_state=42) for c in (0, 1)])
              .sample(frac=1, random_state=42)  # перемішуємо рядки
              .reset_index(drop=True))
    sample[FEATURES + ["tac", "pid", "class"]].round(6).to_csv(OUT, index=False)
    print("Збережено:", OUT, sample.shape)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
