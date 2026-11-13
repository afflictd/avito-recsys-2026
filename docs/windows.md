# Windows: локальные проверки и Kaggle

Проверено 13.11.2026: Windows 11 Pro, i5-12400F (6 ядер / 12 потоков),
16 GB RAM, GTX 1050 Ti 4 GB. В момент настройки свободно около 5.4 GiB RAM.
Тяжёлое обучение выполняется на Kaggle T4 ×2. Локально установлен CPU PyTorch.

## Изолированное окружение

Команды PowerShell из корня Git-репозитория (активация окружения не обязательна):

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e '.[tabular,dev,local]'
uv pip install --python .venv\Scripts\python.exe 'torch>=2.3,<3' --index-url https://download.pytorch.org/whl/cpu
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:POLARS_MAX_THREADS = '2'
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe scripts/smoke_local.py --output runs/local-smoke-001
```

`smoke_local.py` создаёт 6 train / 3 val / 2 test ленты, запускает все три модели,
загружает веса заново, сравнивает val-предсказания, проверяет `evaluate`, `blend`
и `submission`. На одну CLI-команду: 300 секунд и наблюдаемый RSS до 2048 MiB;
проверка лимита опрашивается каждые 50 ms и не является жёсткой квотой ОС.
Пик относится к процессу команды и его дочерним процессам, не ко всему компьютеру.
Существующие каталоги запусков не перезаписываются. Данные и веса остаются в `runs/`.
Синтетические метрики не оценивают качество на соревновании.
Проверенные версии основных пакетов: requirements-windows-tested.txt;
полный снимок окружения: docs/experiments/windows-environment-20261113.json.

Тест символьных ссылок отдельно пропускается при Windows error 1314.
Остальные проверки упаковки работают без Developer Mode/прав администратора.

## Проверка реальной схемы без полного скачивания

```powershell
.venv\Scripts\python.exe scripts/audit_remote_sample.py --max-feeds 8 --output runs/remote-schema.json
```

Читаются оглавление ZIP, один Parquet-фрагмент каждой части и `data.meta`.
Проверяются выравнивание массивов, поля target/pos, размерности и границы индексов.
Таблицы эмбеддингов не скачиваются, их значения не проверяются. Префикс одного
фрагмента не является репрезентативной выборкой val. Лимит трафика — 128 MiB,
одного ответа — 32 MiB; игнорирование HTTP Range сервером приводит к остановке.

## Авторизация Kaggle

```powershell
.\scripts\kaggle.ps1 auth login
.\scripts\kaggle.ps1 kernels list --mine --page-size 1
.\scripts\kaggle.ps1 quota --format json
```

Обёртка нормализует `-p/--path` в абсолютный Windows-путь: Kaggle CLI 2.2.5
некорректно создаёт upload-state при относительном пути с `/`.
Вход завершается в браузере владельцем аккаунта. Kaggle CLI сохраняет OAuth в
`%USERPROFILE%\.kaggle\credentials.json`; конфигурация этого проекта задаётся через
`KAGGLE_CONFIG_DIR` в игнорируемой `.kaggle/`. Токены не нужно копировать в чат,
Git или ячейки ноутбука. Не используйте команды печати access token для диагностики.

## Приватный запуск на T4 ×2

```powershell
.venv\Scripts\python.exe scripts/prepare_kaggle_job.py --owner slavapuzin --output artifacts/kaggle-smoke-001
.\scripts\kaggle.ps1 datasets create -p artifacts/kaggle-smoke-001/code-dataset
# Дождитесь готовности dataset; default create — private, не добавляйте --public.
.\scripts\kaggle.ps1 kernels push -p artifacts/kaggle-smoke-001/kernel --accelerator NvidiaTeslaT4 --timeout 1200
.\scripts\kaggle.ps1 kernels status slavapuzin/avito-history-attention-smoke
.\scripts\kaggle.ps1 kernels output slavapuzin/avito-history-attention-smoke -p runs/kaggle-smoke-output
```

Подготовка выполняется локально и ничего не загружает. При обновлении существующего
code dataset используйте `datasets version -p ... -m "описание версии"`.
Код упакован в ZIP с расширением `.bundle`: Kaggle автоматически распаковывает
обычные `.zip` при загрузке dataset, поэтому это расширение сохраняет контейнер
для проверки SHA256 и безопасной распаковки внутри ноутбука.
По умолчанию ноутбук генерирует синтетические данные на Kaggle и проверяет CUDA,
AMP и два GPU. Метаданные явно задают private и `NvidiaTeslaT4`; ноутбук проверяет
число и названия GPU. Сохраняются environment, SHA256 кода и manifest версии.

Для реальных запусков сначала подготовьте приватный Kaggle Dataset с распакованной
папкой `competition`, затем передайте `--data-source owner/dataset-slug`.
Если папка лежит глубже, используйте `--data-subdir путь/competition`.
Исходный архив: https://storage.yandexcloud.net/avitotech-mlcup-2026/competition.zip
(19,246,962,474 байт на дату проверки). Полная train-таблица эмбеддингов —
10,439,416,832 байт; даже малой выборке нужны корректные эмбеддинги своей части.
Полное обучение начинается после smoke и оценки памяти/времени на реальных данных.

Официальная документация:
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels_metadata.md

## Результат настройки

13.11.2026: 116 тестов, 115 прошли, один тест символьных ссылок пропущен.
Все 18 CLI-этапов CPU smoke выполнены; максимальный наблюдаемый RSS — 333.6 MiB.
Kaggle history-attention smoke v2 завершён на двух Tesla T4 с AMP/DataParallel;
скачанный checkpoint успешно загружен для CPU-инференса и сабмита на 11
синтетических кандидатах. Журнал: docs/experiments/2026-11-13-setup.md.
