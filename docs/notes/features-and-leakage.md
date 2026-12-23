# Feature, target và leakage

## Ba điều cần nhớ

1. **Feature** là các con số tóm tắt những gì đã biết vào tối ngày T. **Target** là con số cần đoán, ở đây là mức tăng/giảm sau 5 phiên.
2. **Leakage** là khi feature chứa thông tin của tương lai. Điểm lúc train rất đẹp, chạy thật thì sai, và không có lỗi nào hiện ra. Test trong CI là thứ chặn nó.
3. Feature lúc train và lúc chạy thật phải được tính **giống hệt nhau**. Lệch nhau thì gọi là **training/serving skew**.

## Leakage trông như thế nào

Cùng một ý tưởng, "giá so với trung bình khoảng 20 phiên", đo trên dữ liệu thật. Cả hai dòng đều đoán theo cùng một quy tắc: giá dưới trung bình thì sẽ tăng, trên trung bình thì sẽ giảm.

| Cách viết | Trung bình lấy từ | Rank IC | Đoán đúng chiều |
|---|---|---|---|
| `rolling(21)` | hôm nay và 20 phiên trước | 0,007 | 47,9% |
| `rolling(21, center=True)` | 10 phiên trước, hôm nay, **10 phiên sau** | −0,614 | **72,1%** |

Rank IC đo việc xếp hạng các mã trong cùng một ngày: 0 là đoán mò, ±1 là hoàn hảo.

Lỗi không nằm ở số 21 mà ở `center=True`. Nếu giá sắp tăng, 10 phiên sau kéo trung bình lên cao hơn giá hôm nay, nên "giá thấp hơn trung bình" trở thành đáp án có sẵn.

**Câu hỏi để tự kiểm tra một feature:** tối ngày T, sau khi thị trường đóng cửa, đã có đủ số liệu để tính nó chưa?

## Dùng trong project này

Lệnh `stock-prediction features` đọc `data/validated` và ghi hai file riêng vào `data/features`:

| File | Code | Ai được đọc |
|---|---|---|
| `features.parquet` | [features.py](../../src/stock_prediction/features.py) | Train, dự đoán hằng ngày, API |
| `target.parquet` | [target.py](../../src/stock_prediction/target.py) | Chỉ train và đánh giá |

Tách target ra riêng để code dự đoán không thể vô tình đọc đáp án.

| Test, áp lên mọi feature cùng lúc | Chặn được gì |
|---|---|
| Cắt bỏ dữ liệu sau ngày T, feature đến ngày T không đổi | Leakage |
| Thay dữ liệu sau ngày T bằng số bậy, feature đến ngày T không đổi | Leakage |
| Chỉ nạp 61 phiên gần nhất, kết quả vẫn như nạp toàn bộ | Training/serving skew |
| Nhân giá với 0,37 và volume với 3, feature không đổi | Dùng giá thô, trong khi giá quá khứ bị tính lại sau mỗi lần chia cổ tức |

Hai test đầu đã được thử với 5 kiểu leakage cài sẵn và bắt được cả 5.

**Cổ phiếu tạm ngừng giao dịch.** Trước khi chuyển sang HOSE, một mã thường nghỉ vài phiên (LPB nghỉ 10 phiên cuối năm 2020). Nếu đếm theo dòng thì "5 dòng trước" có thể là 15 phiên trước. Vì vậy giá được xếp lên lịch phiên chung trước, và mã đó không có feature cho đến khi đủ 61 phiên liên tục. Việc này bỏ đi 540 dòng, khoảng 0,7%.

## Tự thực hành

**1. Xem feature và target của FPT**

```sh
uv run stock-prediction features
uv run python - <<'P'
import pandas as pd

x = pd.read_parquet("data/features/features.parquet")
y = pd.read_parquet("data/features/target.parquet")
fpt = x[x.symbol == "FPT"].merge(y, on=["symbol", "date"], how="left")
print(fpt[["date", "ret_5", "rsi_14", "volume_ratio_20", "target"]].tail(8))
P
```

Vì sao 5 dòng cuối có target là `NaN`? So `target` của một ngày với `ret_5` của 5 phiên sau đó, bạn thấy gì?

**2. Tự cài leakage rồi xem cái gì bắt được nó**

```sh
sed -i 's/rolling(n)\.mean/rolling(n, center=True).mean/' src/stock_prediction/features.py
git diff
uv run stock-prediction features --output-dir /tmp/lab; echo "exit code: $?"
uv run pytest -q --no-cov tests/test_features.py
git restore src/stock_prediction/features.py
```

Lệnh `features` có báo lỗi không? Ngày cuối cùng của feature là ngày nào, và vì sao?

**3. Một kiểu leakage khó thấy hơn**

```sh
sed -i '/ret_1 = features\["ret_1"\]/a\    features["ret_20"] -= features["ret_20"].mean()' src/stock_prediction/features.py
git diff
uv run pytest -q --no-cov tests/test_features.py
git restore src/stock_prediction/features.py
```

Dòng này chỉ trừ đi giá trị trung bình, không có `shift` hay `center`. Vì sao vẫn là leakage?

<details>
<summary>Đáp án</summary>

1. Giá của 5 phiên tới chưa tồn tại. `target` của ngày T bằng đúng `ret_5` của ngày T+5: cùng một mức thay đổi, một bên nhìn tới, một bên nhìn lại.
2. Không: exit code là 0 và schema vẫn đạt, vì các con số đều hợp lệ. Chỉ test phát hiện ra. Feature dừng ở khoảng 30 phiên trước phiên mới nhất, vì trung bình 60 phiên đặt ở giữa cần thêm khoảng 30 phiên tương lai. Chạy thật thì sẽ không có gì để dự đoán cho hôm nay.
3. Trung bình được tính trên toàn bộ lịch sử, nên feature của năm 2017 chứa cả thông tin của năm 2026. Lỗi này hay gặp khi chuẩn hoá dữ liệu trước rồi mới chia train/test.

</details>

## Tra cứu: các feature

Không cần thuộc bảng này.

| Feature | Ý nghĩa |
|---|---|
| `ret_1`, `ret_5`, `ret_10`, `ret_20`, `ret_60` | Mức tăng/giảm trong n phiên qua |
| `volatility_20` | Độ dao động của mức tăng/giảm hằng ngày |
| `range_20` | Khoảng cách trung bình giữa giá cao nhất và thấp nhất trong phiên |
| `close_to_ma_20`, `close_to_ma_60` | Giá so với trung bình n phiên |
| `rsi_14` | Tỉ trọng tăng so với giảm trong 14 phiên, từ 0 đến 100 |
| `volume_ratio_20` | Volume hôm nay so với trung bình 20 phiên |
| `market_ret_1`, `market_ret_5`, `market_ret_20` | Mức tăng/giảm trung bình của các mã trong project, dùng thay VN-Index vì chuỗi VN-Index của DNSE thiếu phiên |
| `excess_ret_5`, `excess_ret_20` | Mã này hơn hay kém thị trường bao nhiêu |
| `day_of_week`, `month` | Thứ và tháng |

Đứng riêng lẻ, các feature khác nhau giữa các mã có Rank IC từ −0,016 đến 0,021, tức là gần như không dự đoán được gì. Đó là điều bình thường với giá cổ phiếu, và cũng là dấu hiệu không có leakage.
