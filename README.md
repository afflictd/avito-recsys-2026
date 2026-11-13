# Avito ML Cup 2026 — персональное ранжирование

Приватный проект решения: https://ods.ai/competitions/avitotechrecsys2026

## Статус

Разработаны общий пайплайн и шесть исследовательских направлений. Полный датасет
не скачан; удалённо проверена схема небольших реальных фрагментов. Качество на
соревновании не измерялось. Проверки на искусственных данных служат проверкой
кода и не характеризуют качество рекомендаций.

Код сохранён в приватном репозитории: https://github.com/afflictd/avito-recsys-2026.
Локальный Windows-пайплайн проверен, вход Kaggle CLI настроен.
Приватный smoke history-attention на двух Tesla T4 завершён успешно;
GPU-чекпойнт загружен и проверен на CPU. [Журнал проверки](docs/experiments/2026-11-13-setup.md).
Инструкции для Windows и T4 ×2: [docs/windows.md](docs/windows.md).

## Установка на компьютере

Python 3.11+. Выполняйте команды в корне проекта:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -e '.[tabular,dev]'
# Для нейросетей отдельно установите PyTorch для своего устройства:
# https://pytorch.org/get-started/locally/
python -m unittest discover -s tests -v
```

Данные распакуйте отдельно, например в `data/competition/`. Сам архив размером
19,2 GB; свободного места должно хватать также для распакованных данных и runs.
Путь должен содержать train/, val/, test/, sample_submission.parquet.
Данные, модели, предсказания и секреты исключены из Git.

## Общие команды

```sh
avito-recsys audit --data data/competition --max-feeds 1000 --output runs/audit.json
avito-recsys train --model tabular --data data/competition --config configs/tabular_pilot.json --output runs/tabular-001
avito-recsys predict --model tabular --data data/competition --model-dir runs/tabular-001 --output runs/tabular-001/test_predictions.parquet
avito-recsys submission --predictions runs/tabular-001/test_predictions.parquet --sample data/competition/sample_submission.parquet --output runs/tabular-001/submission.parquet
```

`evaluate` принимает плоскую таблицу меток feed_id/item_id/target, а не исходные
массивы impressions. Обучающие команды сами формируют val-предсказания и метрики.
`blend` объединяет совпадающие наборы кандидатов; подбор весов — только на val.

## Направления

| Направление | Модуль | Детали |
|---|---|---|
| Аудит | audit.py | docs/data-audit.md |
| CatBoost | models/tabular.py | docs/tabular.md |
| Признаки истории | features/history.py | docs/history.md |
| Attention по истории | models/history_attention.py | docs/history-attention.md |
| Transformer по ленте | models/slate_transformer.py | docs/slate-transformer.md |
| Статистики ID | features/collaborative.py | docs/collaborative.md |

Для исторических признаков включите use_history в конфигурации CatBoost.
ID-статистики пока отдельный модуль; обучение требует глобального временного порядка,
которого порядок файлов Parquet не гарантирует. Нельзя безусловно соединять его с
потоком iter_feeds: сначала нужна внешняя сортировка по timestamp.

## Вычисления и валидация

Компьютер владельца: Windows 11, i5-12400F, 16 GB RAM, GTX 1050 Ti 4 GB.
Локально проверены все три модели на CPU и небольших искусственных данных.
Тяжёлое обучение — в Kaggle с T4 ×2. См. [docs/windows.md](docs/windows.md).

Используется официальный временной val. Метрики считаются по feed_id с одинаковым
весом лент и pessimistic ties. Отдельно сохраняются NDCG, NDCG@10, NDCG@30:
на странице соревнования есть неоднозначность с отсечкой @30. Основная настройка
выбора нейросетевых checkpoint пока ndcg; перед настоящими экспериментами уточните
целевую отсечку и сравнивайте все три метрики.

Табличные модели и slate Dataset материализуют выбранные признаки в RAM;
эмбеддинги остаются memmap. Начинайте с ограниченных целых лент, измеряйте память.
History-attention читает ленты потоком; её CUDA, AMP и DataParallel проверены
на T4 ×2 с маленькими синтетическими данными. GPU-запуски slate-transformer
и CatBoost пока не проверены. Полный запуск на реальных данных не выполнялся.

См. docs/contracts.md и docs/compute.md, notebooks/kaggle_train.ipynb.
