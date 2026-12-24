# Sổ tay lệnh

Mọi lệnh đã học, xếp theo lộ trình. Tất cả chạy trong WSL, tại thư mục gốc của project:

```sh
cd /mnt/d/Workspace/stock-prediction
```

Hai điều cần nhớ:

- **Lệnh của project luôn bắt đầu bằng `uv run`.** Nó chạy chương trình trong môi trường riêng của project. Thiếu nó sẽ gặp `command not found`.
- **Quên tham số thì thêm `--help`**, ví dụ `uv run stock-prediction train --help`.

## Tra nhanh

| Tôi muốn... | Lệnh |
|---|---|
| Lấy giá mới nhất | `uv run stock-prediction ingest` |
| Chạy lại toàn bộ pipeline | `uv run dvc repro` |
| Xem điểm thay đổi thế nào | `uv run dvc metrics diff` |
| Train và đăng ký một version | `uv run stock-prediction train` |
| Chọn version để dùng, hoặc rollback | `uv run stock-prediction promote --version N` |
| Dự đoán 5 phiên tới | `uv run stock-prediction predict` |
| Mở giao diện MLflow | `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1` |
| Lấy lại file dữ liệu lỡ xóa | `uv run dvc checkout` |
| Lưu dữ liệu lên R2, hoặc lấy về | `uv run dvc push`, `uv run dvc pull` |
| Bỏ những gì vừa sửa thử | `git restore <file>` |

## Các bước nối với nhau thế nào

```
ingest ──> validate ──> features ──> evaluate        train ──> promote ──> predict
  │        └────────── dvc repro ─────────┘            │          │           │
  v                                                    v          v           v
data/raw                                          version mới   alias     data/predictions
(chụp lại bằng dvc add)                           trong MLflow  champion
```

## 1. Môi trường và chất lượng code (Phase 0)

| Lệnh | Làm gì | Khi nào dùng |
|---|---|---|
| `uv sync` | Cài đúng các thư viện ghi trong `uv.lock` | Sau khi clone. `uv run` cũng tự làm việc này |
| `uv add <gói>` | Thêm thư viện. Thêm `--dev` nếu chỉ dùng lúc phát triển | Xem lại phiên bản được chọn sau khi chạy |
| `uv run pre-commit install` | Tự kiểm tra code và quét secret trước mỗi commit | Một lần, sau khi clone |
| `uv run pytest` | Chạy toàn bộ test | Trước khi mở pull request |
| `uv run pytest -q --no-cov tests/test_features.py` | Chỉ chạy một file test, in gọn | Khi đang sửa đúng phần đó |
| `uv run ruff check` | Tìm lỗi và code viết chưa tốt | CI cũng chạy |
| `uv run ruff format` | Tự định dạng lại code | CI cũng kiểm tra |
| `uv run mypy` | Kiểm tra kiểu dữ liệu | CI cũng chạy |

## 2. Dữ liệu (Phase 1)

| Lệnh | Làm gì | Kết quả nằm ở |
|---|---|---|
| `uv run stock-prediction ingest` | Tải giá từ API chính thức của DNSE, từ 2016 đến phiên gần nhất. Tự đọc key trong `~/.config/stock-prediction/dnse.env` | `data/raw/prices_dnse.parquet` |
| `uv run stock-prediction ingest --source yahoo` | Tải giá từ Yahoo, chỉ để đối chiếu | `data/raw/prices_yahoo.parquet` |
| `uv run stock-prediction compare` | Đếm chỗ lệch nhau giữa hai nguồn | In ra màn hình |
| `uv run stock-prediction validate` | Sửa lỗi nhỏ về giá cao/thấp, rồi kiểm tra bằng Pandera. Dữ liệu sai thì báo lỗi và dừng | `data/validated/prices.parquet` |

Muốn biết lệnh vừa chạy thành công hay không: `echo "exit code: $?"`. Số 0 là thành công. Pipeline cũng dựa vào số này để quyết định chạy tiếp hay dừng.

Ghi chú chi tiết: [pandera.md](pandera.md).

## 3. Feature và đánh giá (Phase 1)

| Lệnh | Làm gì | Kết quả nằm ở |
|---|---|---|
| `uv run stock-prediction features` | Tính 18 feature và target | `data/features/` |
| `uv run stock-prediction evaluate` | Chấm điểm các model qua 16 vòng thi | `metrics.json`, `data/evaluation/`, MLflow |

Ghi chú chi tiết: [features-and-leakage.md](features-and-leakage.md), [evaluation.md](evaluation.md).

## 4. MLflow (Phase 1)

| Lệnh | Làm gì | Kết quả nằm ở |
|---|---|---|
| `uv run stock-prediction train` | Chấm điểm, train, rồi đăng ký thành version mới. Từ chối chạy nếu còn thay đổi chưa commit | MLflow registry |
| `uv run stock-prediction train --alpha 100000` | Như trên, với tham số khác | MLflow registry |
| `uv run stock-prediction promote --version 1` | Chuyển alias `champion` sang version 1. Rollback cũng là lệnh này | MLflow registry |
| `uv run stock-prediction predict` | Dự đoán 5 phiên tới cho rổ VN30 bằng champion | `data/predictions/<ngày>.parquet` |

Mở giao diện, đợi khoảng 20 giây rồi vào <http://localhost:5000>. Nhấn `Ctrl+C` để tắt.

```sh
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1
```

`evaluate` và `train` khác nhau: `evaluate` chỉ chấm điểm để so sánh, còn `train` tạo ra model dùng được.

Ghi chú chi tiết: [mlflow.md](mlflow.md).

## 5. DVC (Phase 1)

| Lệnh | Làm gì | Có thay đổi gì không |
|---|---|---|
| `uv run dvc status` | Có gì khác so với lần chạy gần nhất? | Không |
| `uv run dvc dag` | Vẽ sơ đồ pipeline. Nếu màn hình đứng lại thì nhấn `q` để thoát | Không |
| `uv run dvc metrics show` | Điểm hiện tại | Không |
| `uv run dvc metrics diff` | Điểm thay đổi so với commit gần nhất | Không |
| `uv run dvc list . data -R --dvc-only` | DVC đang quản những file nào | Không |
| `uv run dvc repro` | Chạy lại validate, features, evaluate, bỏ qua bước không có gì đổi | Ghi lại dữ liệu, `dvc.lock`, `metrics.json` |
| `uv run dvc add data/raw/prices_dnse.parquet` | Chụp lại phiên bản hiện tại của dữ liệu gốc | Ghi hash vào file `.dvc`, cất dữ liệu vào cache |
| `uv run dvc checkout` | Đưa dữ liệu về đúng phiên bản Git đang trỏ tới | **Ghi đè** các file DVC quản trong `data/` |
| `uv run dvc status -c` | Còn dữ liệu nào chưa có trên R2? | Không |
| `uv run dvc push` | Gửi dữ liệu trong cache lên R2 | Thêm file trên R2 |
| `uv run dvc pull` | Lấy dữ liệu từ R2 về cache, rồi làm như `checkout` | **Ghi đè** các file DVC quản trong `data/` |

Ghi chú chi tiết: [dvc.md](dvc.md).

## 6. Git, phần hay dùng cùng DVC

| Lệnh | Làm gì |
|---|---|
| `git status` | Đang ở nhánh nào, có gì chưa commit |
| `git diff` | Xem chính xác đã sửa gì |
| `git restore <file>` | Bỏ thay đổi chưa commit của file. **Không lấy lại được** |
| `git switch -c <nhánh>` | Tạo nhánh mới và chuyển sang |
| `git switch main` | Về `main`. Nhớ chạy `uv run dvc checkout` ngay sau đó |
| `git commit -am "..."` | Commit mọi file đã được Git theo dõi. File mới phải `git add` trước |
| `git show --stat <nhánh>` | Commit cuối của nhánh gồm những file nào |
| `git branch -D <nhánh>` | Xóa nhánh, kể cả khi chưa merge |
| `git pull` | Lấy code mới về, sau khi merge pull request |

## 7. Terraform, cho bucket R2

Chạy ở thư mục `/mnt/d/Workspace/stock-prediction-terraform`. `tf.sh` nạp key rồi gọi `terraform` trong thư mục `cloudflare/`.

| Lệnh | Làm gì | Có thay đổi gì không |
|---|---|---|
| `./tf.sh cloudflare init` | Tải provider, kết nối với state trên R2 | Không |
| `./tf.sh cloudflare plan` | Cho xem sẽ thay đổi gì. `No changes` nghĩa là Cloudflare khớp với code | Không |
| `./tf.sh cloudflare apply` | Thực hiện thay đổi, sau khi bạn gõ `yes` | **Thay đổi thật trên Cloudflare** |

## Quy trình thường gặp

**Train trên dữ liệu mới**

```sh
uv run stock-prediction ingest
uv run dvc add data/raw/prices_dnse.parquet
uv run dvc repro
uv run dvc metrics diff
git commit -am "data: cập nhật giá"
uv run dvc push
uv run stock-prediction train
uv run stock-prediction promote --version N   # N là số version mà train vừa in ra
uv run stock-prediction predict
```

**Model mới tệ, quay về version cũ**

```sh
uv run stock-prediction promote --version 1
uv run stock-prediction predict
```

**Sửa thử model rồi trả lại như cũ**

```sh
uv run dvc repro
uv run dvc metrics diff
git restore src metrics.json dvc.lock
uv run dvc checkout
```

**Cập nhật máy sau khi merge pull request**

```sh
git switch main
git pull
uv run dvc checkout
```

Nếu pull request đó có dữ liệu mới do người khác tạo thì dùng `dvc pull` thay cho `dvc checkout`.

## Thông báo hay gặp

| Thông báo | Nghĩa là gì | Cách xử lý |
|---|---|---|
| `stock-prediction: command not found` | Thiếu `uv run` | Thêm `uv run` ở đầu |
| `DNSE_API_KEY and DNSE_API_SECRET must be set...` | Không tìm thấy key DNSE | Kiểm tra file `~/.config/stock-prediction/dnse.env` |
| `API key not found in storage` | DNSE không nhận ra key | Lấy lại key trên trang DNSE, sửa trong file trên |
| `the code has uncommitted changes...` | `train` từ chối vì code chưa commit | `git status`, rồi commit hoặc `git restore` |
| `Experiment with name '...' does not exist. Creating a new experiment.` | Không phải lỗi, chỉ là lần chạy đầu | Bỏ qua |
| `didn't change, skipping` | Đầu vào không đổi nên DVC bỏ qua bước đó | Bỏ qua |
| `Unable to locate credentials` | DVC chưa biết key của R2 trên máy này | Làm phần "Remote trên Cloudflare R2" trong [dvc.md](dvc.md) |
