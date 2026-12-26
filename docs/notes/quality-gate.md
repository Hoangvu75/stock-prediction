# Quality gate

## Nó giải quyết vấn đề gì

`train` in ra một version mới kèm điểm. Điểm đẹp thì đưa version đó vào dùng được chưa?

Chưa. Điểm chấm cho **công thức**, không chấm cho chính model đem dùng ([vì sao](evaluation.md#chấm-công-thức-nhưng-dùng-model-đã-học-hết)). Ví dụ có thật, làm lại được ở bài 6 của [sổ tay](commands.md#tự-thực-hành): từ đầu năm 2026, đáp án bị ghi nhầm đơn vị, tăng 5% thành tăng 500%.

| | Model khỏe | Model hỏng |
|---|---|---|
| `rank_ic` trên MLflow | 0,0417 | **0,0417** |
| Đoán thấp nhất và cao nhất | −2,8% đến +8,2% | **−232% đến +149%** |

Hai điểm giống hệt nhau, vì kỳ thi 2022–2025 không có dòng nào bị hỏng. Chỉ chạy thử chính model đó mới thấy.

Trong DevOps cũng vậy: unit test pass nói rằng code đúng, nhưng bạn vẫn cần smoke test trên chính image vừa build.

## Bảy điều gate kiểm tra

**Công thức có đủ tốt không?**

| Tên | Đạt khi |
|---|---|
| `beats baseline` | `rank_ic` cao hơn cách đoán đơn giản nhất, hiện là 0,0246 |
| `keeps up with champion` | `rank_ic` không thấp hơn `champion` quá 0,005 |

**Chính model này có bị hỏng không?**

| Tên | Đạt khi |
|---|---|
| `right columns` | Model cần đúng 18 feature mà code đang tính, đúng thứ tự |
| `remembers` | Làm lại đề **đã học** thì điểm không thấp hơn điểm thi của công thức |
| `possible predictions` | Mọi dự đoán nằm trong ±40,3%, tức 5 phiên trần liên tiếp trên HOSE |

**Có đủ mới và truy được nguồn gốc không?**

| Tên | Đạt khi |
|---|---|
| `as new as champion` | `train_end` không cũ hơn của `champion` |
| `traceable` | Train từ code đã commit, và biết đó là commit nào |

`remembers` giống cho học sinh làm lại đúng đề đã có lời giải. Điểm cao không chứng tỏ em đó giỏi, vì đã xem đáp án. Nhưng nếu đề đã xem mà điểm còn thấp hơn lúc thi thật thì chắc chắn có gì đó sai.

## Vì sao chọn những ngưỡng đó

- **0,005:** cùng công thức, chỉ đổi số ngẫu nhiên lúc train là điểm đã nhảy từ 0,038 đến 0,048. Chênh lệch nhỏ hơn mức này là may rủi, không phải model kém đi.
- **`remembers`:** 13 model khỏe, train ở các thời điểm khác nhau trong một năm qua, đạt 0,053 đến 0,066. Các model bị cố tình làm hỏng (xáo đáp án, đảo dấu, lệch cột) chỉ đạt −0,062 đến 0,036. Mốc 0,042 nằm giữa hai nhóm.

## Gate không nói gì về tương lai

Model đang dùng qua đủ bảy điều, nhưng [đã không đoán được gì ở năm 2026](backtest.md). Gate chỉ chặn model **kém hơn hoặc hỏng**. Muốn biết model đang chạy có còn đoán đúng không thì phải so dự đoán với thực tế mỗi ngày, đó là việc của Phase 5.

## Kết quả nằm ở đâu

Lệnh `stock-prediction gate --version N` in ra từng dòng `PASS` hoặc `FAIL`, và thoát với mã lỗi 1 nếu trượt để pipeline tự dừng. Kết quả được gắn lên version trong MLflow bằng tag `gate`. Version trượt có thêm tag `gate_failed`, ghi tên các điều bị trượt.

Version chưa đạt thì không lên được staging lẫn production. Đạt rồi thì còn một lần kiểm tra nữa, trên server thật: [promotion.md](promotion.md).

Code: [gate.py](../../src/stock_prediction/gate.py).
