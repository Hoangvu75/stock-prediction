# LightGBM và Optuna

- **LightGBM** là một model, cùng vai trò với Ridge: nhận feature, đưa ra dự đoán.
- **Optuna** không phải model. Nó thử nhiều bộ cấu hình cho model và giữ lại bộ tốt nhất.

# Phần 1: LightGBM

## Một cây quyết định

Là chuỗi if/else, giống rule trong Alertmanager, nhưng máy tự tìm ra điều kiện từ dữ liệu. Cây dưới đây học từ 36.640 dòng dữ liệu của project, đến cuối 2021:

```
Hôm nay cả rổ VN30 tăng quá 1,62%?
├─ Không → 20 phiên qua mã này tăng quá 9,3%?
│          ├─ Không → đoán +0,30%
│          └─ Có    → đoán +1,07%
└─ Có    → đang từ tháng 1 đến tháng 5?
           ├─ Có    → đoán +2,77%
           └─ Không → đoán +0,89%
```

FPT ngày 1/3/2022: cả rổ tăng 0,26% (Không), FPT 20 phiên qua tăng 8,0% (Không), nên cây đoán +0,30%. Con số ở cuối mỗi nhánh là mức tăng trung bình của các dòng rơi vào nhánh đó.

## Nhiều cây nối tiếp nhau

Cây sau học phần mà các cây trước còn đoán sai. Ví dụ minh họa, đoán RAM cho một service cần 800Mi:

| Cây | Nó học gì | Tổng dự đoán |
|---|---|---|
| 1 | Đoán 500 | 500 (thiếu 300) |
| 2 | Học phần thiếu, cộng 200 | 700 (thiếu 100) |
| 3 | Học phần còn thiếu, cộng 70 | 770 |

Nhờ vậy nó học được quan hệ có điều kiện, như "chỉ khi thị trường tăng mạnh và đang đầu năm". Ridge chỉ cộng trừ các feature nên không học được.

## Điểm yếu: học vẹt

| Cấu hình | Sai số trên dữ liệu đã học | Sai số trên nửa đầu 2022, chưa từng thấy |
|---|---|---|
| 100 cây nhỏ | 3,38% | 4,37% |
| 100 cây vừa | 2,79% | 4,37% |
| 300 cây rất to | **0,71%** | **4,54%** |

Model to nhất gần như thuộc lòng quá khứ nhưng đoán tương lai tệ nhất. Vì vậy phải chọn cấu hình cẩn thận.

# Phần 2: Optuna

## Nó giải quyết vấn đề gì

**Hyperparameter** là những thứ phải đặt trước khi train, giống `replicas` hay `requests/limits`: hệ thống không tự biết, bạn phải chọn.

| Hyperparameter | Nghĩa |
|---|---|
| `n_estimators` | Số cây |
| `num_leaves` | Mỗi cây có tối đa bao nhiêu nhánh cuối |
| `learning_rate` | Mỗi cây được sửa mạnh hay nhẹ |
| `min_child_samples` | Mỗi nhánh cuối phải có ít nhất bao nhiêu dòng dữ liệu. Càng lớn càng khó học vẹt |
| `colsample_bytree` | Mỗi cây được nhìn bao nhiêu phần trăm số feature |
| `reg_lambda` | Kéo dự đoán về gần 0, giống `alpha` của Ridge |

Sáu cái, mỗi cái thử 5 giá trị là 15.625 tổ hợp, không thử hết được. Optuna chỉ cần vài chục lần thử, vì lần sau học từ các lần trước.

## Bốn khái niệm

| Optuna | Nghĩa | Tương tự trong DevOps |
|---|---|---|
| **Trial** | Một lần thử một bộ cấu hình | Một lần chạy pipeline |
| **Study** | Cả đợt thử | Lịch sử các lần chạy |
| **Sampler** | Chọn bộ tiếp theo. Mười lần đầu chọn ngẫu nhiên, sau đó thử nhiều hơn ở quanh những chỗ đang có điểm tốt | Người có kinh nghiệm chỉnh tiếp quanh chỗ đang chạy tốt |
| **Pruner** | Dừng sớm lần thử đang kém hơn quá nửa số lần trước | Fail fast trong CI |

Trích từ đợt chạy thật, mỗi trial được chấm lần lượt qua 8 kỳ:

```
trial-000  num_leaves=20  → 0,0444
trial-012  num_leaves=9   → dừng sau 3 kỳ, vì điểm thấp hơn các trial trước ở cùng thời điểm
trial-032  num_leaves=5   → 0,0551  (tốt nhất)
```

Trong 50 trial có 28 trial bị dừng sớm, nên cả đợt chỉ mất khoảng nửa phút.

## Dùng trong project này

```
tune ──> params.yaml ──> evaluate (dvc repro) ──> metrics.json
              └────────> train ──> version mới
```

| Lệnh | Làm gì |
|---|---|
| `uv run stock-prediction tune` | Dò tham số cho LightGBM, ghi bộ tốt nhất vào [params.yaml](../../params.yaml) |
| `uv run stock-prediction tune --model ridge` | Như trên, cho Ridge |
| `uv run stock-prediction tune --trials 20` | Thử ít lần hơn |

- `params.yaml` nằm trong Git, nên thấy được tham số đã đổi thế nào và quay về được.
- `tune` không nằm trong `dvc.yaml`. Dò lại tham số là quyết định của người, không phải việc chạy mỗi khi có giá mới.
- Mỗi trial là một run trong experiment `tuning` của MLflow, nằm bên trong run của cả đợt.
- Kết quả lặp lại được: cùng dữ liệu và cùng code thì ra đúng bộ tham số cũ.

Code: [tuning.py](../../src/stock_prediction/tuning.py).

## Luật quan trọng nhất: không tune trên đề thi

Thử 50 bộ rồi lấy bộ cao điểm nhất thì điểm đó luôn đẹp hơn thực lực, vì có phần ăn may. Muốn biết thực lực phải thi trên dữ liệu khác. Vì vậy lịch sử chia làm ba:

| Giai đoạn | Dùng để | Tương tự |
|---|---|---|
| 2018–2021 | Optuna thử thoải mái | Dev |
| 2022–2025 | So các model với nhau | Staging |
| Từ 2026 | Kiểm tra một lần, khi đã chọn xong | Production |

Kết quả thật (Rank IC, càng cao càng tốt):

| Model | Lúc tune, 2018–2021 | Lúc thi, 2022–2025 |
|---|---|---|
| Ridge | **0,062** | 0,018 |
| LightGBM | 0,055 | **0,042** |

Nếu chọn theo điểm lúc tune thì Ridge thắng, và ta đã chọn nhầm.

# Tự thực hành

Bắt đầu khi `git status` báo sạch.

**1. Chạy một đợt tune ngắn**

```sh
uv run stock-prediction tune --trials 20
git diff params.yaml
```

- Bộ tham số mới khác bộ cũ ở đâu? Điểm lúc tune cao hơn hay thấp hơn 0,0551?

Chạy lại đúng lệnh `tune` đó lần nữa: `git diff` có đổi không? Xong thì `git restore params.yaml`.

**2. Xem các trial trên MLflow**

```sh
MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false uv run mlflow server --workers 1
```

Mở <http://localhost:5000> (hoặc <http://mlflow.localhost> nếu dùng server trên cluster, khi đó khỏi chạy lệnh trên), chọn **Model training**, vào **Experiments** → `tuning`. Gõ vào ô tìm kiếm:

```
tags.state = "pruned"
```

Bấm dấu `+` cạnh `lightgbm` để hiện các trial.

- Mở một trial bị dừng, tab **Model metrics**: nó đi được mấy kỳ?

**3. Cố tình gian lận**

Cho Optuna dò thẳng trên giai đoạn thi:

```sh
sed -i 's/, FIRST_TUNING, FIRST_TEST)/, FIRST_TEST)/' src/stock_prediction/tuning.py
uv run stock-prediction tune
uv run dvc repro
uv run dvc metrics diff
```

- `lightgbm.rank_ic` tăng hay giảm? Model có giỏi hơn không?
- Trên MLflow, so run này với run ở bài 1. Vì sao không so `best_rank_ic` của chúng với nhau được?

Trả lại như cũ:

```sh
git restore src params.yaml metrics.json backtest.json dvc.lock
uv run dvc checkout
```

<details>
<summary>Đáp án</summary>

1. Với cùng dữ liệu như lúc viết ghi chú, 20 trial cho 0,0546, thấp hơn một chút. Chạy lại ra đúng bộ đó, vì sampler dùng seed cố định và LightGBM chạy ở chế độ deterministic. Không lặp lại được thì không review được: người khác chạy ra số khác sẽ không biết ai đúng.
2. Ít nhất 3 kỳ. Pruner được cấu hình không dừng ai trước đó, vì một hai kỳ đầu chưa nói lên điều gì.
3. Tăng từ 0,042 lên 0,046. Con số đẹp hơn nhưng không nói gì về thực lực: ta đã xem đề rồi mới chọn bộ tham số hợp với đề. Nguy hiểm ở chỗ không có lỗi nào hiện ra, và mọi lần so sánh về sau trên giai đoạn này đều mất giá trị. Trong project, một test sẽ đỏ nếu `tune` nhìn vào giai đoạn thi. Hai `best_rank_ic` không so được vì chấm trên hai đề khác nhau: xem `first_tuning` và `last_tuning` của mỗi run.

</details>

# Lưu ý khi vận hành

- **Optuna đuổi theo điểm số, không theo ý định của bạn.** Trong lúc làm phần này, một trial có điểm cao bất thường. Hóa ra ở 424 trên 1.000 ngày nó đoán mọi mã giống hệt nhau, và code chấm điểm bỏ qua những ngày đó. Giờ những ngày như vậy tính 0 điểm. Thấy điểm đẹp bất thường thì kiểm tra cách chấm trước.
- **Tune lại khi nào?** Khi thêm feature, đổi target, hoặc model xuống phong độ. Tune mỗi ngày chỉ làm tham số nhảy theo nhiễu.
- **LightGBM cần thư viện hệ thống `libgomp1`.** Thiếu thì báo `libgomp.so.1: cannot open shared object file`. Image container ở các phase sau phải cài gói này.
- **Model được lưu ở định dạng text của LightGBM** (`model.lgb`), không phải pickle. File pickle có thể chạy code lạ khi mở ra, còn file text thì không.
