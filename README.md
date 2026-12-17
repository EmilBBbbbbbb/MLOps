# MLOps Basics

## Homework

* [x] **Создание git репозитория**  
  Инициализировал репозиторий, настроил структуру проекта, `.gitignore` и окружение через `uv`.

* [x] **Базовый бранчинг, коммиты и слияние изменения через PR**  
  Создал ветку `dev`, написал функции валидации email и форматирования имени, влил изменения в `main` через PR.

* [x] **Работа с dvc**  
  Подключил DVC, добавил трекинг данных (`data.dvc`), написал скрипт очистки (`process.py`) и оформил пайплайн в `dvc.yaml`.

* [x] **Тестирование пайплайна (unit, property-based, integration, smoke, e2e)**  
  Реализовал модель, даталоадер и метрики. Покрыл пайплайн тестами на `pytest` и `hypothesis`: unit, property-based, integration, smoke и e2e.

* [x] **Работа с mlflow**  
  Интегрировал трекинг экспериментов в MLflow: логирование параметров, метрик обучения и валидации по эпохам, сохранение артефактов моделей. Запустил серию сравнительных прогонов.

  ![MLflow UI](docs/images/mlflow.png)

* [x] **Объединение DVC + MLflow в Docker и эксперименты через DVC**  
  Настроил совместный запуск MLflow-сервера и DVC-пайплайна в контейнерах через `Dockerfile` и `docker-compose.yaml`. Параметры модели, данных и обучения вынесены в `params.yaml` и подключены к `dvc.yaml` (`process_data`, `train`, `profile`), метрики сохраняются в `output/metrics.json` и логируются в MLflow. Проведены сравнительные эксперименты через `dvc exp run`.

* [x] **Профилирование PyTorch и трассировка для Perfetto**  
  Реализовал профилирование шагов обучения на базе `torch.profiler` (`src/mlops/profiler.py`) с разметкой этапов (`data_prep`, `forward`, `loss`, `backward`, `optimizer_step`) и экспортом Chrome Trace в `output/profiler/perfetto_trace.json` (открывается в [ui.perfetto.dev](https://ui.perfetto.dev)) и таблицы сводки в `output/profiler/summary.txt`.

  <!-- Поместите скриншот из https://ui.perfetto.dev в docs/images/perfetto.png -->
  ![Perfetto UI](docs/images/perfetto.png)

* [x] **Работа 7: MLflow Model Registry и экспорт в ONNX**  
  Добавил регистрацию моделей в MLflow Model Registry (`mnist-cnn` в `src/mlops/train.py` и `params.yaml`), экспорт модели в `models/model.onnx` (`src/mlops/model2onnx.py`) и загрузку с проверкой инференса через `onnxruntime` (`src/mlops/predict.py`).

  ![MLflow Model Registry](docs/images/registry.png)

  ![ONNX в Netron](docs/images/onnx_in_netron.png)

* [x] **Работа 8: Обновление Dockerfile под актуальные стандарты**  
  Перевёл `Dockerfile` на multi-stage сборку (`builder` + `runtime`) с зафиксированной версией `uv:0.12.22`, BuildKit cache/bind mounts и воспроизводимой установкой зависимостей через `uv sync --locked` в `/opt/venv` (`UV_COMPILE_BYTECODE=1`, `UV_NO_DEV=1`). Настроил в `pyproject.toml` и `uv.lock` CPU-индекс PyTorch для Linux, чтобы исключить установку лишних CUDA-пакетов в образ.

* [x] **Работа 9: Работа с Docker Compose**  
  Настроил оркестрацию сервисов `mlflow` и `dvc` в `docker-compose.yaml`: ожидание готовности MLflow-сервера через `healthcheck` (`service_healthy`), проброс портов и томов (`./mlruns`, `mlflow_db`, `.:/app`), передачу `MLFLOW_TRACKING_URI`, а также сохранение логов `dvc repro` в `output/logs/dvc.log` с использованием `bash -o pipefail` и `tee`.

* [x] **Работа 10: Сохранение модели в volume и FastAPI serve**  
  Добавил этап `export_onnx` в `dvc.yaml` и именованный volume `models_data` в `docker-compose.yaml` (`models_data:/app/models`) для сохранения `best_model.pt` и `model.onnx`. Реализовал лёгкий сервис инференса на FastAPI и `onnxruntime` (`src/mlops/serve.py`, `Dockerfile.serve`, группа зависимостей `serve` в `pyproject.toml`) с эндпоинтами `/health`, `/predict` и `/predict/image`, подключённый к `models_data:/app/models:ro`.

* [x] **Работа 11: Базовый деплой FastAPI-сервиса в Kubernetes (kind)**  
  Добавил конфигурацию локального кластера `kind` (`kind-config.yaml`) и базовые манифесты Kubernetes (`k8s/pod.yaml`, `k8s/service.yaml`) для запуска инференс-сервиса `mlops-serve` в кластере с публикацией через `NodePort` (`http://localhost:30080`).

* [x] **Работа 12: Настройка ConfigMap, Secret, Deployment и PersistentVolumeClaim**  
  Перевёл запуск `mlops-serve` с одиночного `Pod` и `emptyDir` на `Deployment` (`k8s/deployment.yaml`) с пробами `readinessProbe`/`livenessProbe` и лимитами ресурсов. Вынес несекретные настройки (`MODEL_PATH`, `APP_ENV`, `LOG_LEVEL`) в `ConfigMap` (`k8s/configmap.yaml`), добавил `Secret` (`k8s/secret.yaml`) с `API_KEY` и опциональную проверку заголовка `X-API-Key` в `src/mlops/serve.py`, а хранение ONNX-модели перенёс в `PersistentVolumeClaim` (`k8s/pvc.yaml`).

* [x] **Работа 13: Добавление CI**  
  Настроил GitHub Actions workflow в `.github/workflows/ci.yml` для автоматического запуска тестов (`pytest -v`) при `push` и `pull_request` в ветки `main` и `dev`, а также вручную через `workflow_dispatch`. Конфигурация использует `uv` с кэшированием по `uv.lock`, Python 3.14 из `.python-version`, воспроизводимую установку зависимостей (`uv sync --locked --group dev`) и отмену устаревших запусков через `concurrency`.

* [x] **Работа 14: Интеграция Helm chart**  
  Упаковал Kubernetes-манифесты сервиса инференса (`Deployment`, `Service`, `ConfigMap`, `Secret`, `PersistentVolumeClaim`) в Helm-чарт `charts/mlops-serve` (`Chart.yaml`, `values.yaml`, `templates/`) с параметризацией количества реплик и образа контейнера. Настроил установку и обновление релиза через `helm upgrade --install` в локальный кластер `kind`.

* [x] **Работа 15: Простой ETL-пайплайн в Apache Airflow**  
  Реализовал DAG `simple_titanic_etl` на TaskFlow API (`airflow/dags/simple_etl.py`) с тремя этапами: `extract` (копирование `data/input.csv` в staging), `transform` (удаление дубликатов, заполнение пропусков медианой/`"unknown"`, расчёт сводной статистики) и `load` (сохранение `output/airflow/titanic_clean.csv` и `output/airflow/summary.json`). Настроил локальный запуск Airflow в Docker Compose (`airflow/docker-compose.yaml`) и добавил unit-тесты (`tests/test_airflow_etl.py`).

  ![Airflow UI](docs/images/airflow.png)

## Запуск в Docker

```bash
# Сборка и запуск MLflow UI (http://localhost:5000) + воспроизведение DVC-пайплайна и FastAPI serve (http://localhost:8000)
docker compose up --build

# Запуск только сервиса инференса (Swagger UI: http://localhost:8000/docs)
docker compose up -d --build serve

# Запуск DVC-экспериментов с изменением параметров модели и обучения
docker compose up -d mlflow
docker compose run --rm dvc dvc exp run -S train.lr=0.01 -S model.hidden_dim=64
docker compose run --rm dvc dvc exp show
```

Чтобы посмотреть профиль обучения, откройте [ui.perfetto.dev](https://ui.perfetto.dev) и загрузите файл `output/profiler/perfetto_trace.json`.

## Запуск в Kubernetes (kind)

```bash
# 1. Создать локальный кластер kind с пробросом NodePort 30080
kind create cluster --name mlops --config kind-config.yaml

# 2. Собрать образ сервиса инференса и загрузить его в kind
docker build -f Dockerfile.serve -t mlops-serve:local .
kind load docker-image mlops-serve:local --name mlops

# 3. Применить манифесты (ConfigMap, Secret, PVC, Deployment, Service)
kubectl apply -f k8s/

# 4. Скопировать ONNX-модель в PVC через под Deployment (выполняется один раз)
POD=$(kubectl get pod -l app=mlops-serve -o jsonpath='{.items[0].metadata.name}')
kubectl cp models/model.onnx "${POD}:/app/models/model.onnx"

# 5. Проверить статус ресурсов и доступность (Swagger UI: http://localhost:30080/docs)
kubectl get deploy,pods,svc,pvc,cm,secret
curl http://localhost:30080/health
```

## Запуск и остановка через Helm

```bash
# Проверка и установка/обновление релиза в кластер kind
helm lint charts/mlops-serve
helm upgrade --install mlops-serve charts/mlops-serve

# Удаление релиза (кластер остаётся работать)
helm uninstall mlops-serve

# Временная остановка кластера kind без потери данных (запуск: docker start mlops-control-plane)
docker stop mlops-control-plane

# Полное удаление кластера kind
kind delete cluster --name mlops
```

## Запуск Apache Airflow

```bash
# Запуск Airflow UI (http://localhost:8080, логин/пароль: admin/admin)
docker compose -f airflow/docker-compose.yaml up

# Остановка и удаление контейнера
docker compose -f airflow/docker-compose.yaml down
```
