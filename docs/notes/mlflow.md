# MLflow, phần 1: ghi lại mọi lần chạy (tracking)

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

Ở local, hai kho này là file trong thư mục project và không commit lên Git. Ở Phase 2, chúng thành PostgreSQL và SeaweedFS. Code không phải sửa, chỉ cần đặt biến `MLFLOW_TRACKING_URI` trỏ tới server.

## Dùng trong project này

Mỗi lần chạy `stock-prediction evaluate`, mỗi model thành một run trong experiment `walk-forward`. Code: [tracking.py](../../src/stock_prediction/tracking.py).

| Ghi lại | Để trả lời câu hỏi |
|---|---|
| Parameter: `alpha`, `horizon`, `holdout_start`... | Chạy với cấu hình nào? |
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
- Vào **Experiments** → `walk-forward`: có 3 run.
- Bấm vào run `ridge`, xem Metrics, Parameters, Tags. Tab **Model metrics** có biểu đồ `fold_rank_ic` qua 16 vòng thi. Tab **Artifacts** có `folds.csv`.

**2. Đổi tham số rồi so sánh**

Để server chạy, mở terminal thứ hai:

```sh
sed -i 's/alpha: float = 1.0/alpha: float = 100000.0/' src/stock_prediction/models.py
uv run stock-prediction evaluate
git restore src/stock_prediction/models.py
```

Trên web, tick hai run `ridge` rồi bấm **Compare**.

- Bản nào có `rank_ic` cao hơn?
- Tag `git_dirty` của hai run khác nhau thế nào? Nếu bản mới được chọn để deploy thì có vấn đề gì?
- Làm sao chứng minh hai run dùng cùng một bộ dữ liệu?

Xong thì nhấn `Ctrl+C` để tắt server.

<details>
<summary>Đáp án</summary>

- Bản `alpha = 100000`: 0,039 so với 0,034.
- Bản mới có `git_dirty = true`: nó chạy bằng code đã sửa mà chưa commit, còn commit được ghi lại chứa `alpha = 1.0`. Checkout commit đó rồi chạy lại sẽ ra kết quả khác. Ở đây may mắn là `alpha` có trong Parameters, nhưng nếu sửa một dòng công thức thì không còn dấu vết. Vì vậy một model `git_dirty = true` không được phép lên production; quality gate ở Phase 3 sẽ chặn.
- `features_md5` và `target_md5` của hai run giống nhau.

</details>

## Lưu ý khi vận hành

- **RAM:** MLflow 3.19 mặc định chạy thêm nhiều tiến trình nền cho các tính năng LLM, tổng khoảng 2,6GB. Đặt `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` thì còn khoảng 0,5GB. Nhớ dùng khi deploy ở Phase 2.
- **Telemetry:** MLflow mặc định gửi thống kê sử dụng về nhà phát triển. Đặt `MLFLOW_DISABLE_TELEMETRY=true` để tắt.
- **Phiên bản:** khi cài, `uv` từng âm thầm chọn MLflow 1.26.1 của năm 2022. MLflow mới cần `pyarrow < 27` trong khi project ghi `pyarrow >= 27`, nên `uv` lùi về bản cũ không ghi giới hạn này. Luôn xem lại phiên bản được chọn sau khi `uv add`.
