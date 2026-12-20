# Multi-Building Cooling Load Forecasting

[![CI](https://github.com/Tynab/full-project-design/actions/workflows/ci.yml/badge.svg)](https://github.com/Tynab/full-project-design/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

Dự án production-oriented dựa trên **Global AI Challenge for Building E&M Facilities 2025**: dự báo tải làm mát liên tục cho nhiều tòa nhà, với forecast horizon mặc định 3 giờ.

Notebook là nơi điều phối và trình bày thí nghiệm. Toàn bộ logic có thể tái sử dụng, kiểm thử và phục vụ API nằm trong `src/cooling_load`.

## Kiến trúc

```text
S3/local raw data
      │
      ▼
ingestion + manifest + checksum
      │
      ▼
schema validation → time-aware preprocessing
      │
      ▼
lag/rolling/HVAC features
      │
      ├── K-Means operating regimes (fit on train only)
      ▼
temporal CV → chọn họ model tốt nhất → tuning đúng họ model đã chọn
      │
      ▼
promotion gate: thắng seasonal baseline và champion hiện tại?
      │
      ▼
versioned model bundle
      │
      ├── FastAPI / Docker
      └── drift and performance monitoring
```

## Cấu trúc thư mục

```text
configs/                 Cấu hình nguồn dữ liệu và pipeline
data/                    raw, interim, processed và ingestion manifests
notebooks/               Entry point chạy pipeline theo thứ tự 00–06
src/cooling_load/        Logic production
  ingestion/             S3/local adapter, checksum và manifest
  api/                   HTTP schemas, inference service và FastAPI app
analysis_functions/      Module EDA có sẵn được tái sử dụng
processing_functions/    Module preprocessing có sẵn được bảo toàn
models/                  Model bundle triển khai
reports/                 Metrics và hình ảnh
tests/                   Unit/integration tests
```

## Chạy từ một bản clone mới, không cần AWS

Yêu cầu: Git, GNU Make và Python 3.11, 3.12 hoặc 3.13 (scikit-learn 1.9 không còn hỗ trợ 3.10).

```bash
git clone https://github.com/Tynab/full-project-design.git
cd full-project-design
make setup
make verify
```

`make setup` tự tạo `.venv` và cài toàn bộ dependency, kể cả `ruff`. `make verify` chạy lint, test, sau đó thực thi tuần tự bảy notebook (khoảng 1 phút trên máy 4 nhân). Vì cấu hình mặc định là `ingestion.mode: local`, notebook đầu tiên tự tạo dữ liệu synthetic khi `data/raw/cooling_load.csv` chưa tồn tại. Không cần AWS account để xác minh repository.

Các lệnh thường dùng:

```bash
make lint       # ruff check + ruff format --check
make format     # tự sửa lint và format
make test       # unit và integration tests
make pipeline   # chạy 00–06, lưu notebook đã chạy vào reports/
make sample     # chỉ tạo dữ liệu synthetic vào data/raw/cooling_load.csv
make notebooks  # mở JupyterLab
make api        # chạy FastAPI tại http://127.0.0.1:8000 sau khi model đã được train
make lock       # cập nhật requirements-api.lock sau khi sửa requirements-api.txt
```

Không dùng Make (ví dụ trên Windows không có GNU Make):

```bash
python -m venv .venv
.venv/bin/pip install -e '.[aws,api,notebooks,test,dev]'   # Windows: .venv\Scripts\pip
.venv/bin/python -m pytest
.venv/bin/python scripts/run_notebooks.py
```

Pipeline chạy notebook theo thứ tự:

1. `00_ingestion.ipynb`
2. `01_eda.ipynb`
3. `02_preprocessing.ipynb`
4. `03_clustering_features.ipynb`
5. `04_training_tuning.ipynb`
6. `05_evaluation_inference.ipynb`
7. `06_monitoring.ipynb`

Notebook `01_eda.ipynb` luôn lưu bộ chart chuẩn vào `reports/figures/eda/` và summary dạng JSON vào `reports/eda_summary.json`. Notebook hiển thị lại chính các file đã lưu, vì vậy chart xem trong notebook và chart dùng cho báo cáo là cùng một artifact.

## Ingest từ S3

Đổi `ingestion.mode` trong `configs/base.yaml` thành `s3`, sau đó cấu hình:

```yaml
ingestion:
  mode: s3
  s3:
    bucket: your-ml-data-bucket
    prefix: cooling-load/raw/
    profile: default
```

Credentials không được ghi vào repository. Local dùng AWS profile; production dùng IAM role với quyền tối thiểu `s3:ListBucket` và `s3:GetObject` cho đúng prefix.

Ingestion giữ nguyên raw data, tải qua file `.partial`, xác minh kích thước, so sánh ETag, tính SHA-256 và ghi `data/manifests/ingestion_manifest.json`. Chạy lại sẽ bỏ qua object local có cùng ETag và kích thước.

## Data contract

Dataset canonical gồm:

```text
timestamp, building_id, cooling_load_kwh,
outdoor_temperature_c, relative_humidity_pct,
chilled_water_supply_c, chilled_water_return_c,
chilled_water_flow_m3h, active_chillers, occupancy_proxy
```

Nếu dữ liệu challenge có tên cột khác, thực hiện mapping ở adapter ingestion; không sửa logic model theo tên cột nguồn.

## Chống leakage

- Split theo timestamp, không random split.
- Model chỉ dùng feature đã biết tại thời điểm dự báo: lag/rolling của target, sensor lag đúng bằng forecast horizon, feature lịch, one-hot tòa nhà và regime. `model_feature_columns` là allow-list, nên cột sensor gốc của cùng giờ (và mọi cột lạ trong dữ liệu nguồn) không bao giờ thành feature. `tests/test_leakage.py` so sánh điểm offline với dự báo thật qua `ForecastService` để giữ điều này.
- Rolling feature được tính sau khi shift.
- Ngưỡng clip sensor chỉ được học trên phần train của timeline (`1 - validation_fraction - test_fraction`), lưu vào model bundle và được API áp dụng y hệt.
- Feature giờ, thứ, cuối tuần tính theo `features.calendar_timezone` (giờ địa phương của tòa nhà); sắp xếp và lag vẫn theo UTC.
- K-Means chỉ fit trên training set rồi mới transform validation/test.
- Test set chỉ được đánh giá sau khi chọn và tune model.
- Giờ không có ground truth vẫn được giữ để tính lag cho các giờ sau, nhưng bị loại khỏi tập train/validation/test.
- API đưa lịch sử về cùng lưới giờ như lúc train (`align_to_frequency`) rồi gọi lại đúng `CoolingLoadFeatureBuilder`, nên lag 3 luôn là đúng 3 giờ kể cả khi request thiếu vài giờ.

## API

Sau khi notebook training tạo `models/champion.joblib`:

```bash
make api
```

Endpoints:

- `GET /health/live`
- `GET /health/ready`
- `GET /model-info`
- `POST /forecast`
- `GET /docs`

`POST /forecast` nhận lịch sử của đúng một tòa nhà, từ 24 đến 1.344 quan sát, và khoảng thời gian từ quan sát đầu đến cuối không quá 1.344 giờ (8 tuần); request trải dài hơn trả `422`. Nên gửi ít nhất 168 giờ để đầy đủ lag/rolling feature; model vẫn có imputer để xử lý những history ngắn hơn. Timestamp không có múi giờ được hiểu là UTC; các quan sát lệch giờ (ví dụ 10:10) được gộp vào giờ chứa nó như lúc train.

Tòa nhà phải nằm trong số tòa nhà model đã học; tòa nhà lạ trả về `422` thay vì một dự báo không có cơ sở. Kết quả là tải làm mát tại `forecast_timestamp` = giờ cuối cùng trong request + horizon.

Ví dụ gửi 200 giờ lịch sử của tòa nhà `A` (sau khi đã chạy `make pipeline` và `make api`):

```bash
.venv/bin/python - <<'PY'
import httpx, pandas as pd

history = pd.read_csv("data/interim/cooling_load_clean.csv")
history = history[history.building_id == "A"].tail(200)
rows = history.astype(object).where(history.notna(), None).to_dict("records")
print(httpx.post("http://127.0.0.1:8000/forecast", json={"observations": rows}).json())
PY
```

Cũng có thể thử trên `http://127.0.0.1:8000/docs`, hoặc xem notebook `05_evaluation_inference.ipynb` gọi cùng service bằng 200 giờ lịch sử.

## Lưu model bundle lên S3

Với scikit-learn, artifact cần triển khai không chỉ là trọng số. File `champion.joblib` chứa estimator, imputer, K-Means clusterer, feature schema, ngưỡng clip sensor, config snapshot, metrics và phiên bản Python/numpy/pandas/scikit-learn lúc train. API từ chối khởi động nếu scikit-learn khác phiên bản hoặc numpy/pandas khác major.minor, vì bundle là pickle.

### Promotion gate

Mỗi lần train, model mới chỉ thay `models/champion.joblib` (và `latest.json` trên S3) khi RMSE trên test period thấp hơn cả hai seasonal baseline (giá trị 24 giờ và 168 giờ trước) và không tệ hơn champion hiện tại. Champion cũ được chấm như API thấy nó: cột sensor cùng giờ bị để trống. Nếu không đạt, model được lưu ở `models/candidate.joblib` và lý do nằm trong `reports/metrics.json` → `promotion`. Cấu hình ở mục `promotion` của `configs/base.yaml`.

### Bật model registry

Bật model registry trong `configs/base.yaml`:

```yaml
model_registry:
  enabled: true
  bucket: your-model-bucket
  prefix: cooling-load/models
  profile: cooling-load-dev
  server_side_encryption: AES256
```

Khi model qua promotion gate, notebook training ghi model local bằng atomic replace trước, rồi publish:

```text
s3://your-model-bucket/cooling-load/models/
├── <created-at>-<model-name>/
│   ├── champion.joblib
│   └── metadata.json
└── latest.json
```

Mỗi version key là bất biến; `latest.json` là con trỏ có thể thay đổi, chứa URI, SHA-256, kích thước, metrics và thời điểm tạo. Production nên deploy bằng URI version cụ thể thay vì đọc `latest.json` trực tiếp.

FastAPI có thể tải model về local cache khi startup:

```bash
export MODEL_S3_URI=s3://your-model-bucket/cooling-load/models/<version>/champion.joblib
export MODEL_SHA256=<sha256-from-metadata>
export MODEL_PATH=models/champion.joblib
make api
```

`MODEL_SHA256` là bắt buộc khi đặt `MODEL_S3_URI`: file `.joblib` là pickle, nạp nó là chạy code, nên API từ chối khởi động nếu không có checksum để đối chiếu. Checksum sai thì file tải về bị xóa và model cũ (nếu có) giữ nguyên.

Local dùng AWS profile. Trên ECS, EKS hoặc EC2, để `AWS_PROFILE` trống và cấp IAM role có `s3:GetObject` cho model prefix. Role dùng để training cần thêm `s3:PutObject`; bucket nên bật versioning và chặn public access.

## Biến môi trường

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `MODEL_PATH` | `models/champion.joblib` | Model bundle local mà API nạp khi startup. |
| `MODEL_S3_URI` | trống | Nếu đặt, API tải model từ S3 trước khi nạp. |
| `MODEL_SHA256` | trống | SHA-256 trong `metadata.json`; bắt buộc khi có `MODEL_S3_URI`. |
| `MODEL_CACHE_PATH` | bằng `MODEL_PATH` | Nơi lưu file tải từ S3. Docker Compose đặt `/tmp/model-cache/...` vì `models/` mount read-only. |
| `AWS_PROFILE` | trống | Profile AWS khi chạy local; để trống trên ECS/EKS/EC2 để dùng IAM role. |

Sao chép `.env.example` thành `.env` để Docker Compose tự đọc. Với `make api`, export biến trong shell.

## Docker

```bash
make pipeline            # hoặc chạy notebook 04 để có models/champion.joblib
docker compose up --build
curl http://127.0.0.1:8000/health/ready
```

Image cài dependency từ `requirements-api.lock` (phiên bản chính xác kèm hash, `pip --require-hashes`) trên base image ghim digest. Container chạy bằng non-root user, filesystem read-only (chỉ `/tmp` ghi được) và chỉ mở cổng trên `127.0.0.1`. Model được mount read-only để có thể thay artifact mà không rebuild source image. Muốn mở API ra mạng LAN, sửa `ports` trong `docker-compose.yaml` thành `"8000:8000"` và đặt API sau reverse proxy có xác thực: API không có lớp xác thực riêng.

## CI

GitHub Actions (`.github/workflows/ci.yml`) chạy trên mỗi pull request và mỗi lần push lên `main`:

- `lint`: `ruff check` và `ruff format --check`.
- `tests`: pytest kèm coverage trên Python 3.11, 3.12 và 3.13.
- `notebook-pipeline`: chạy cả bảy notebook từ dữ liệu synthetic; nếu lỗi thì tải `reports/` lên làm artifact.
- `docker`: kiểm tra `requirements-api.lock` khớp `requirements-api.txt`, build image và kiểm tra `/health/live` trả 200, `/health/ready` trả 503 khi chưa có model.

Action được ghim theo commit SHA. Dependabot (`.github/dependabot.yml`) mở PR cập nhật pip, GitHub Actions và Docker base image mỗi Chủ nhật. Khi PR của Dependabot đổi `requirements-api.txt`, chạy `make lock` để cập nhật lock file.

## Bảo trì model

- Theo dõi PSI của feature và phân phối `operating_regime`.
- Khi có ground truth, tính MAE/RMSE/WAPE theo tòa nhà và regime.
- Cảnh báo khi PSI ≥ 0.1; cân nhắc retrain khi PSI ≥ 0.25.
- Lưu `model_name`, `created_at`, metrics và config snapshot trong model bundle.
- Promotion gate trong `run_training` chỉ promote model mới khi vượt seasonal baseline và champion hiện tại trên temporal holdout.

## Lưu ý dữ liệu

File do `make sample` (hoặc notebook 00) tạo là dữ liệu synthetic để toàn bộ repository chạy được ngay. Nó không phải dữ liệu chính thức của cuộc thi, nên các metric trong `reports/metrics.json` chỉ chứng minh pipeline chạy đúng chứ không phản ánh chất lượng trên dữ liệu thật. Khi dùng dữ liệu thật, giữ nguyên schema canonical và thay nguồn trong cấu hình.

`analysis_functions/` và `processing_functions/` là code EDA/preprocessing cũ được giữ nguyên để tham khảo; pipeline chính không phụ thuộc vào chúng (trừ `DataInspector` trong notebook 01) và lint bỏ qua hai thư mục này.

## License

[MIT](LICENSE).
