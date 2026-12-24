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

- 8 vòng thi, mỗi vòng nửa năm, từ 2022H1 đến 2025H2. Mỗi vòng học mọi thứ có trước nó.
- 5 phiên ngay trước mỗi kỳ thi bị bỏ, vì target của chúng nằm trong kỳ thi.
- 2018–2021 dành cho việc dò tham số, xem [optuna.md](optuna.md). Không dùng để so các model.
- Từ 2026 trở đi là **holdout**: thi đúng một lần khi đã chọn xong model. Đã dùng ngày 2026-12-24, kết quả ở [backtest.md](backtest.md).
- Ngày nào model đoán mọi mã giống hệt nhau thì Rank IC của ngày đó là 0.

Code: [evaluation.py](../../src/stock_prediction/evaluation.py) và [models.py](../../src/stock_prediction/models.py).

## Kết quả (2026-12-24)

| Model | Cách đoán | Sai số (MAE) | Đúng chiều | Rank IC |
|---|---|---|---|---|
| `zero` | Giá đứng yên | **3,35%** | không có | 0 |
| `historical_mean` | Mức tăng trung bình trước đây của mã đó | 3,36% | 51,3% | 0,025 |
| `ridge` | Hồi quy tuyến tính trên 18 feature | 3,37% | 51,2% | 0,018 |
| `lightgbm` | Nhiều cây quyết định nối tiếp nhau | 3,37% | 50,8% | **0,042** |

- Không model nào có sai số thấp hơn "giá đứng yên".
- Luôn đoán "tăng" đã đúng 51,1%, nên 51,3% không phải là thành tích.
- `lightgbm` xếp hạng các mã tốt nhất, nhưng vẫn yếu: 2 trong 8 kỳ có Rank IC âm. Mua bán theo nó thì ra sao: xem [backtest.md](backtest.md).
- Trước 2026-12-24, điểm tính trên 2018–2025 (16 kỳ), nên không so trực tiếp được với bảng này.

## Vì sao không chia ngẫu nhiên

Cùng một model cây quyết định, cùng dữ liệu, chỉ khác cách chia (đo trên 2018–2025):

| Cách chia | Đúng chiều | Rank IC |
|---|---|---|
| Walk-forward | 50,4% | 0,032 |
| Trộn ngẫu nhiên | **72,1%** | 0,239 |

Các ngày cạnh nhau có target gần như trùng nhau. Khi trộn, model được học ngày thứ Hai và thứ Tư rồi mới thi ngày thứ Ba, nên chỉ việc chép lại. Feature không có leakage, nhưng cách chia thì có.
