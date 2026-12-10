from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid


COUNTRIES = (
    "US", "RU", "AU", "BR", "CA", "IN", "MX", "CN",
    "AR", "KZ", "TR", "CD", "NO", "ZA", "TH",
)


def main(data_dir: Path | None = None) -> None:
    # Загружаем эмбеддинги фотографий и выбираем метаданные для 15 стран.
    data_dir = Path.cwd() if data_dir is None else data_dir
    embeddings = np.load(data_dir / "embeddings_kt0_vit_b32.npy", mmap_mode="r")
    metadata = pq.read_table(
        data_dir / "metadata_kt0.parquet",
        columns=["id", "emb_idx", "country", "split"],
        filters=[("country", "in", COUNTRIES)],
    )
    # emb_idx указывает на строку массива признаков, country хранит правильный ответ.
    indices = metadata["emb_idx"].to_numpy()
    labels = metadata["country"].to_numpy()
    splits = metadata["split"].to_numpy()
    # Проверяем, что фотографии и индексы уникальны и каждый индекс ведёт к эмбеддингу.
    if (
        len(np.unique(indices)) != len(indices)
        or len(set(metadata["id"].to_pylist())) != len(indices)
        or np.any(indices < 0)
        or np.any(indices >= len(embeddings))
    ):
        raise ValueError("Invalid or duplicate image IDs or embedding indices")
    if set(splits) != {"train", "val", "test"}:
        raise ValueError("Expected train, val and test splits")

    # По готовому столбцу split собираем пары (признаки, страны) для каждой выборки.
    samples = {}
    for split in ("train", "val", "test"):
        mask = splits == split
        if set(labels[mask]) != set(COUNTRIES):
            raise ValueError(f"{split} does not cover all 15 countries")
        samples[split] = embeddings[indices[mask]], labels[mask]
        print(f"{split}: {mask.sum()}")

    # Сетка содержит все сочетания силы регуляризации alpha и её типа (0 — L2, 1 — L1).
    grid = ParameterGrid({
        "alpha": [1.0, 0.1, 0.03, 0.01, 0.003, 0.001],
        "l1_ratio": [0.0, 1.0],
    })
    # best_grid = ParameterGrid({
    #     "alpha": [0.03],
    #     "l1_ratio": [0.0],
    # })
    x_train, y_train = samples["train"]
    x_val, y_val = samples["val"]
    best_model = None
    best_val_errors = len(y_val) + 1
    print(f"{'penalty':>7} {'alpha':>8} {'train errors':>14} {'train accuracy':>15} {'val errors':>12} {'val accuracy':>13}")
    for params in grid:
        # Каждый вариант учится только на train. Решатель подбирается по типу регуляризации.
        model = LogisticRegression(**params, max_iter=2000, tol=1e-6, random_state=42)
        model.fit(x_train, y_train)

        # Смотрим, сколько фото модель перепутала при обучении и на отдельной валидации.
        train_errors = np.count_nonzero(model.predict(x_train) != y_train)
        val_errors = np.count_nonzero(model.predict(x_val) != y_val)
        train_accuracy = 1 - train_errors / len(y_train)
        val_accuracy = 1 - val_errors / len(y_val)
        penalty = "L2" if model.l1_ratio == 0 else "L1"
        print(f"{penalty:>7} {model.alpha:8g} {train_errors:14d} {train_accuracy:15.2%} "
              f"{val_errors:12d} {val_accuracy:13.2%}")

        # Выбираем минимум ошибок на val. При равенстве сохраняем первый вариант в сетке.
        if val_errors < best_val_errors:
            best_model = model
            best_val_errors = val_errors

    # Для выбранной модели выводим сводку. Тестовые предсказания получаем только здесь.
    print(f"Selected alpha={best_model.alpha:g}, l1_ratio={best_model.l1_ratio:g}")
    print(f"{'split':<5} {'accuracy':>9} {'macro-F1':>9} {'balanced accuracy':>18}")
    for split in ("train", "val", "test"):
        features, actual = samples[split]
        predicted = best_model.predict(features)
        accuracy = accuracy_score(actual, predicted)
        macro_f1 = f1_score(actual, predicted, average="macro")
        balanced_accuracy = balanced_accuracy_score(actual, predicted)
        print(f"{split:<5} {accuracy:9.2%} {macro_f1:9.2%} {balanced_accuracy:18.2%}")
