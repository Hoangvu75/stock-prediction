# MLflow

Hai phần: **tracking** (ghi lại mọi lần chạy) và **model registry** (quản lý phiên bản model).

# Phần 1: Tracking

## Nó giải quyết vấn đề gì

Bạn train 50 lần với tham số khác nhau. Một tuần sau có người hỏi: "bản tốt nhất dùng tham số gì, dữ liệu nào, code nào?" Không ghi lại thì không trả lời được. MLflow ghi lại hộ.

| MLflow | Tương tự trong DevOps |
|---|---|
| Experiment | Một job CI |
| Run | Một lần build |
| Parameter | Build argument |
| Metric | Kết quả test, nhưng là con số để so sánh |
| Artifact | File mà build tạo ra |
| Model registry (phần 2) | Container registry |

## Các thành phần

```
stock-prediction evaluate ──> kho metadata: tham số, metric, tag     (local: mlflow.db)
                          └─> kho artifact: file, model              (local: mlruns/)
                                      ^
trình duyệt ──> mlflow server ────────┘
```

Ở local, hai kho này là file trong thư mục project và không commit lên Git. Ở Phase 2, chúng thành PostgreSQL và một bucket Cloudflare R2. Code không phải sửa, chỉ cần đặt biến `MLFLOW_TRACKING_URI` trỏ tới server.

## Dùng trong project này

Mỗi lần chạy `stock-prediction evaluate`, mỗi model thành một run trong experiment `evaluation`. Code: [tracking.py](../../src/stock_prediction/tracking.py).

| Ghi lại | Để trả lời câu hỏi |
|---|---|
| Parameter: `alpha`, `horizon`, `first_test`, `last_test`... | Chạy với cấu hình nào, chấm trên giai đoạn nào? |
| Metric: `mae`, `direction`, `rank_ic`, và `fold_rank_ic` theo từng vòng thi | Kết quả ra sao? |
| Artifact: `folds.csv` | Chi tiết từng vòng? |
| Git commit (MLflow tự ghi) và tag `git_dirty` | Chạy bằng code nào? Có sửa gì chưa commit không? |
| Tag `features_md5`, `target_md5` | Chạy trên dữ liệu nào? |

**Vì sao tự tính MD5?** MLflow có sẵn mã nhận dạng dữ liệu, nhưng chỉ tính trên một phần số dòng. Sửa một giá trị ở dòng 15.000 thì mã đó không đổi. MD5 của cả file thì đổi, và DVC cũng nhận dạng file bằng MD5.

## Tự thực hành

**1. Chạy và xem kết quả**

```sh
uv run stock-prediction evaluate
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1
```

Đợi khoảng 20 giây, mở <http://localhost:5000> trên Windows:

- Bấm **Model training** ở góc trên bên trái (mặc định đang là GenAI).
- Vào **Experiments** → `evaluation`: mỗi lần `evaluate` thêm 4 run, mỗi model một run.
- Bấm vào run `ridge`, xem Metrics, Parameters, Tags. Tab **Model metrics** có biểu đồ `fold_rank_ic` qua 8 vòng thi. Tab **Artifacts** có `folds.csv`.

**2. Đổi tham số rồi so sánh**

Để server chạy, mở terminal thứ hai:

```sh
sed -i 's/alpha: .*/alpha: 1.0/' params.yaml
uv run stock-prediction evaluate
git restore params.yaml
```

Trên web, tick hai run `ridge` rồi bấm **Compare**.

- Bản nào có `rank_ic` cao hơn?
- Tag `git_dirty` của hai run khác nhau thế nào? Nếu bản mới được chọn để deploy thì có vấn đề gì?
- Làm sao chứng minh hai run dùng cùng một bộ dữ liệu?

Xong thì nhấn `Ctrl+C` để tắt server.

<details>
<summary>Đáp án</summary>

- Bản cũ, với `alpha` do Optuna chọn: 0,018 so với 0,012.
- Bản mới có `git_dirty = true`: nó chạy khi `params.yaml` đã sửa mà chưa commit, còn commit được ghi lại chứa `alpha` cũ. Checkout commit đó rồi chạy lại sẽ ra kết quả khác. Ở đây may mắn là `alpha` có trong Parameters, nhưng nếu sửa một dòng công thức thì không còn dấu vết. Vì vậy một model `git_dirty = true` không được phép lên production; quality gate ở Phase 3 sẽ chặn.
- `features_md5` và `target_md5` của hai run giống nhau.

</details>

# Phần 2: Model registry

## Nó giải quyết vấn đề gì

Tracking có hàng trăm run. Hệ thống dự đoán cần biết đúng một điều: **dùng model nào?** Registry trả lời câu đó.

| Registry | Tương tự trong DevOps |
|---|---|
| Registered model `vn30-return-5d` | Tên image |
| Version 1, 2, 3: không bao giờ bị ghi đè | Digest của image |
| Alias `champion`: trỏ vào một version, chuyển được | Tag di động như `stable` |

```
train ──> version 1
train ──> version 2 <── alias champion <── predict
```

`predict` chỉ biết tên `champion`, không biết số version. Vì vậy đổi model hay rollback chỉ là chuyển alias, không phải sửa code.

## Ba lệnh

| Lệnh | Làm gì |
|---|---|
| `uv run stock-prediction train` | Chấm điểm bằng walk-forward, train trên mọi dữ liệu trước 2026, đăng ký thành version mới. Mặc định là LightGBM; thêm `--model ridge` để train Ridge |
| `uv run stock-prediction promote --version 1` | Chuyển alias `champion` sang version 1 |
| `uv run stock-prediction predict` | Dự đoán 5 phiên tới cho rổ VN30 bằng champion, ghi vào `data/predictions/` |

Code: [registry.py](../../src/stock_prediction/registry.py). Có ba điểm đáng chú ý:

- **`train` từ chối chạy khi code chưa commit.** Đây là bài học ở phần 1 biến thành luật.
- **Tham số nằm trong [params.yaml](../../params.yaml)**, do lệnh `tune` ghi ra ([optuna.md](optuna.md)) và được commit. Nhờ vậy từ commit của một version là biết đúng tham số của nó.
- **Model đi kèm signature:** danh sách cột và kiểu dữ liệu nó cần. Dữ liệu thiếu cột hoặc sai kiểu sẽ bị từ chối thay vì cho ra dự đoán bậy.

## Tự thực hành

Tạo hai version. Mỗi lệnh in ra số version vừa tạo; dưới đây giả sử là 1 và 2:

```sh
uv run stock-prediction train --model ridge
uv run stock-prediction train --model lightgbm
uv run stock-prediction promote --version 1
uv run stock-prediction predict
```

Chuyển sang version 2 rồi rollback:

```sh
uv run stock-prediction promote --version 2
uv run stock-prediction predict
uv run stock-prediction promote --version 1
```

Khi server đang chạy, mở <http://localhost:5000/#/models/vn30-return-5d> để thấy nhãn `@champion` đang nằm ở version nào.

Thử train bằng code chưa commit:

```sh
echo "# thử" >> src/stock_prediction/models.py
uv run stock-prediction train; echo "exit code: $?"
git restore src/stock_prediction/models.py
```

1. Dự đoán của hai version khác nhau thế nào? Nhìn cột nào để biết version nào đã dự đoán?
2. Rollback có phải train lại không? Vì sao?
3. Trong thư mục `data/predictions` có mấy file sau hai lần `predict`? Vì sao như vậy là tốt cho một pipeline chạy hằng ngày?

<details>
<summary>Đáp án</summary>

1. Version 1 (Ridge) cho mỗi mã một con số riêng. Version 2 (LightGBM) có nhiều mã trùng số, vì các mã rơi vào cùng những nhánh cây thì nhận cùng dự đoán. `predict` không cần biết version nào là loại model nào. Cột `model_version` cho biết version đã dự đoán, nên về sau luôn truy được dự đoán nào do model nào tạo ra.
2. Không. Version 1 vẫn nằm nguyên trong registry, ta chỉ chuyển alias.
3. Một file cho mỗi phiên, lần chạy sau ghi đè lần trước. Pipeline lỗi giữa chừng thì cứ chạy lại, không sinh ra dữ liệu trùng (idempotent).

</details>

**Ở production thì khác một chút.** Ở đây bạn tự gõ `promote`. Từ Phase 4, version đang chạy được ghi trong repo GitOps và đổi bằng pull request; alias chỉ phản ánh lại điều đó.

# Lưu ý khi vận hành

- **RAM:** MLflow 3.19 mặc định chạy thêm nhiều tiến trình nền cho các tính năng LLM, tổng khoảng 2,6GB. Đặt `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` thì còn khoảng 0,5GB. Nhớ dùng khi deploy ở Phase 2.
- **Telemetry:** MLflow mặc định gửi thống kê sử dụng về nhà phát triển. Đặt `MLFLOW_DISABLE_TELEMETRY=true` để tắt.
- **File model** nằm trong `mlruns/` của thư mục hiện tại, kể cả khi `MLFLOW_TRACKING_URI` trỏ tới một file SQLite ở chỗ khác. Đi qua server thì không bị như vậy, vì server giữ cả hai kho.
- **Phiên bản:** khi cài, `uv` từng âm thầm chọn MLflow 1.26.1 của năm 2022. MLflow mới cần `pyarrow < 27` trong khi project ghi `pyarrow >= 27`, nên `uv` lùi về bản cũ không ghi giới hạn này. Luôn xem lại phiên bản được chọn sau khi `uv add`.
