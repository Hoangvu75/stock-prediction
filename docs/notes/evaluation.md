# Baseline và cách đánh giá model

## Ba điều cần nhớ

| Ý | Tương tự trong DevOps |
|---|---|
| **Baseline:** model mới phải thắng cách đoán đơn giản nhất | Bản mới phải tốt hơn bản đang chạy thì mới deploy |
| **Walk-forward:** học trên quá khứ, thi trên tương lai | Staging phải giống production, nếu không test pass cũng vô nghĩa |
| **Quality gate:** không thắng mốc thì không được lên | CI đỏ thì không được merge |

Hai câu nên hỏi khi nhận một model: "chia train/test theo thời gian hay ngẫu nhiên?" và "so với baseline thì sao?"

## Dùng trong project này

```sh
uv run stock-prediction evaluate
```

- 16 vòng thi, mỗi vòng nửa năm, từ 2018H1 đến 2025H2. Mỗi vòng chỉ học những gì có trước nó.
- 5 phiên ngay trước mỗi kỳ thi bị bỏ, vì target của chúng nằm trong kỳ thi.
- Từ 2026 trở đi là **holdout**: để dành thi đúng một lần khi đã chọn xong model.

Code: [evaluation.py](../../src/stock_prediction/evaluation.py) và [models.py](../../src/stock_prediction/models.py).

## Kết quả baseline (2026-12-23)

| Model | Cách đoán | Sai số (MAE) | Đúng chiều | Rank IC |
|---|---|---|---|---|
| `zero` | Giá đứng yên | **3,51%** | không có | không có |
| `historical_mean` | Mức tăng trung bình trước đây của mã đó | 3,55% | 51,9% | 0,022 |
| `ridge` | Hồi quy tuyến tính trên 18 feature | 3,55% | 51,7% | 0,034 |

- Không model nào có sai số thấp hơn "giá đứng yên".
- Luôn đoán "tăng" đã đúng 52,1%, nên 51,7% không phải là thành tích.
- `ridge` chỉ hơn ở việc xếp hạng các mã, và mức hơn này rất yếu. Đây là mốc LightGBM phải vượt qua.

## Vì sao không chia ngẫu nhiên

Cùng một model cây quyết định, cùng dữ liệu, chỉ khác cách chia:

| Cách chia | Đúng chiều | Rank IC |
|---|---|---|
| Walk-forward | 50,4% | 0,032 |
| Trộn ngẫu nhiên | **72,1%** | 0,239 |

Các ngày cạnh nhau có target gần như trùng nhau. Khi trộn, model được học ngày thứ Hai và thứ Tư rồi mới thi ngày thứ Ba, nên chỉ việc chép lại. Feature không có leakage, nhưng cách chia thì có.
