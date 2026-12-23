# Pandera

## Nó giải quyết vấn đề gì

Code lỗi thì chương trình dừng. Dữ liệu lỗi thì không có gì dừng cả: model vẫn train và vẫn ra dự đoán, chỉ là dự đoán sai. Pandera cho phép viết ra "dữ liệu đúng trông thế nào" (schema) và chặn mọi thứ không khớp.

So với Kubernetes: schema giống CRD schema, còn `Check` giống luật của admission webhook hay Kyverno.

## Khái niệm chính

| Khái niệm | Ý nghĩa |
|---|---|
| `DataFrameSchema` | Mô tả cả bảng: cột nào, kiểu gì, luật gì |
| `Column` | Một cột: kiểu dữ liệu và luật riêng. Mặc định không cho giá trị rỗng |
| `Check` trong `Column` | Luật trên một cột, như `gt(0)` là phải lớn hơn 0 |
| `Check` ở cấp bảng | Luật cần nhiều cột hoặc nhiều dòng, như biên độ giá theo ngày |
| `strict=True` | Không chấp nhận cột lạ |
| `coerce=False` | Sai kiểu thì báo lỗi, không tự ép kiểu |
| `unique=[...]` | Không cho trùng, ở đây là cặp (mã, ngày) |
| `lazy=True` | Gom mọi lỗi rồi báo một lần, thay vì dừng ở lỗi đầu tiên |

## Dùng trong project này

Lệnh `stock-prediction validate`, code ở [validate.py](../../src/stock_prediction/data/validate.py):

```
data/raw  ──>  sửa khoảng thấp-cao  ──>  kiểm tra schema  ──>  data/validated
                                              │
                                              └── sai: in báo cáo, exit 1, không ghi gì
```

File trong `data/raw` không bao giờ bị sửa. Mọi bước sau chỉ đọc từ `data/validated`.

| Luật | Bắt được gì |
|---|---|
| Kiểu dữ liệu, giá > 0, không rỗng, không trùng | Nguồn đổi định dạng |
| `ohlc_order` | Giá mở/đóng cửa nằm ngoài khoảng thấp-cao |
| `daily_limit` | Thay đổi vượt biên độ của sàn mà mã đó giao dịch tại thời điểm đó |
| `all_symbols_present` | Thiếu hoặc thừa mã so với rổ |
| `no_missing_sessions` | Thiếu phiên từ khi mã lên HOSE |

**Vì sao sửa 51 dòng thay vì từ chối?** Lỗi nhỏ (lệch tối đa 2,75%), nằm gần hết ở 2019-2020, và chỉ ở giá cao/thấp. Giá mở, đóng cửa và volume được giữ nguyên. Nếu hơn 0,5% số dòng cần sửa thì lệnh từ chối luôn.

## Thí nghiệm: phá dữ liệu thật theo 8 kiểu

| Kiểu phá | Kết quả |
|---|---|
| Quên điều chỉnh cổ tức 10% | Bắt được: `daily_limit`, nhưng có thể lọt nếu hôm đó giá tăng thật (xem bài 1) |
| Một mã mất một phiên | Bắt được: `no_missing_sessions` |
| Nguồn thiếu hẳn một mã | Bắt được: `all_symbols_present` |
| Volume đổi thành số thực | Bắt được: sai kiểu |
| Dùng dữ liệu Yahoo | Bắt được: 142 dòng vượt biên độ, 99 dòng thiếu |
| Quên điều chỉnh cổ tức 3% | **Lọt** |
| Giá một mã bị trễ một phiên | **Lọt** |
| Mọi mã cùng thiếu phiên mới nhất | **Lọt** |

**Bài học:** schema chỉ bắt được dữ liệu *không thể có*. Dữ liệu *có thể có nhưng sai* phải bắt bằng cách khác:

- Cổ tức nhỏ và giá trễ: đối chiếu với nguồn thứ hai (`stock-prediction compare`).
- Thiếu phiên mới nhất: so với lịch giao dịch độc lập. Sẽ làm ở Phase 3, khi pipeline chạy tự động.

## Tự thực hành

Tạo một bản dữ liệu hỏng ở `/tmp/lab`, không đụng dữ liệu thật:

```sh
mkdir -p /tmp/lab
uv run python - <<'P'
import pandas as pd

d = pd.read_parquet("data/raw/prices_dnse.parquet")
rows = (d.symbol == "FPT") & (d.date < "2026-06-04")
d.loc[rows, ["open", "high", "low", "close"]] *= 1.1  # như thể quên điều chỉnh cổ tức
d.to_parquet("/tmp/lab/prices_dnse.parquet", index=False)
P
uv run stock-prediction validate --raw-dir /tmp/lab --output /tmp/lab/out.parquet
echo "exit code: $?"
```

Lệnh phải báo `daily_limit` ở FPT ngày 2026-06-04 và trả về exit code 1. Thử tiếp:

1. Đổi ngày thành `2026-06-01`, giữ `1.1`. Vì sao lại lọt?
2. Quay về ngày `2026-06-04`, đổi `1.1` thành `1.03`. Vì sao lọt?
3. Đổi `FPT` thành `ACB` và ngày thành `2019-06-03`, giữ `1.1`. Vì sao mức thay đổi gần 10% lại được chấp nhận?
4. Thay hai dòng `rows = ...` và `d.loc[...]` bằng `d = d[d.date != "2026-06-01"]` để xóa một ngày của **mọi** mã. Vì sao luật `no_missing_sessions` không thấy?

<details>
<summary>Đáp án</summary>

1. Hôm đó FPT tăng thật 1,81%, che bớt cú giảm giả. Tổng lại chỉ còn −7,45%, vừa dưới ngưỡng 7,5%. Một luật bắt được lỗi hôm nay chưa chắc bắt được đúng lỗi đó vào ngày khác.
2. Thay đổi 3% nằm trong biên độ 7% của HOSE, nên trông như một phiên bình thường.
3. Năm 2019 ACB còn ở HNX, biên độ là 10%.
4. Lịch giao dịch được suy ra từ chính dữ liệu này. Nếu không mã nào có ngày đó thì chương trình coi như đó là ngày nghỉ.

</details>
