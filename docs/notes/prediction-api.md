# API dự đoán và prediction log

Model server ở phần 1 đòi người gọi gửi đủ 18 feature. Không ai ngoài đời làm vậy. API này chỉ cần mã cổ phiếu, phần còn lại nó tự lo:

```sh
curl http://api.localhost/predictions/BSR
```

```json
{"symbol": "BSR", "session": "2026-12-25", "prediction": 0.0471, "horizon": 5, "model_version": 5}
```

Đọc là: dựa vào feature của phiên 25/12, version 5 đoán BSR tăng 4,71% sau 5 phiên.

## Một lượt hỏi đi qua đâu

| Bước | Làm gì | Hỏi ai |
|---|---|---|
| 1 | Lấy 18 feature của BSR, phiên mới nhất | Online store (PostgreSQL) |
| 2 | Gửi 18 feature đó, nhận dự đoán và số version | Model server |
| 3 | Ghi lại câu trả lời | Bảng `prediction_log` |
| 4 | Trả lời người gọi | |

Cả bốn bước mất khoảng 12 mili giây.

API **không tự tính feature**. Nó đọc đúng những con số pipeline đã tính. Nếu API tự viết lại công thức RSI, sớm muộn hai bên sẽ lệch nhau, và đó là skew.

## Tra bảng sẵn hay hỏi model ngay?

Bảng `predictions` đã có sẵn dự đoán của mọi mã. API đọc luôn bảng đó cũng được. Đây là hai cách phục vụ:

| | Tra bảng tính sẵn (batch) | Hỏi model ngay (online) |
|---|---|---|
| Model trả lời | Model của tối hôm đó | Model đang chạy bây giờ |
| Model server hỏng | Vẫn trả lời được | Không trả lời được |
| Đổi model | Phải chờ tối mới có số mới | Có ngay |
| Hợp khi | Feature đổi chậm, danh sách câu hỏi biết trước | Feature đổi liên tục, hoặc không biết trước ai sẽ hỏi gì |

Dự án này thuộc cột trái: giá theo ngày, 30 mã cố định. Ta vẫn hỏi model ngay để làm được [canary](canary.md), và vì những hệ thống như chống gian lận bắt buộc phải làm vậy.

## Prediction log: vì sao phải ghi lại

Một API thường mà hỏng thì có lỗi 500, có cảnh báo. **Model đoán sai thì không có lỗi nào.** Nó vẫn trả `200` kèm một con số trông bình thường.

Chỉ có một cách biết nó đúng hay sai: chờ đến khi có đáp án, tức 5 phiên sau, rồi so. Muốn so thì phải còn giữ lại đã đoán gì.

| Cột | Để làm gì |
|---|---|
| `symbol`, `session` | Tìm đáp án: giá của mã đó 5 phiên sau. Và tìm lại feature model đã nhận |
| `prediction` | So với đáp án |
| `model_version` | Biết **model nào** đoán. Hai version chạy cùng lúc thì chấm điểm riêng được từng bản |
| `answered_at` | Biết trả lời lúc nào |

Phase 5 sẽ đọc bảng này mỗi ngày để tính điểm thật của model.

Bảng này khác hai bảng `features` và `predictions` ở một điểm: nó là **bản gốc**, chưa có ở đâu khác. API có tài khoản riêng: đọc được mọi bảng, nhưng chỉ ghi được vào bảng log của mình.

## Khi nào API không trả lời

Không trả lời thì người gọi biết là không có dự đoán. Trả lời bằng số cũ hay số sai thì họ không biết. Vì vậy:

| Trả về | Nghĩa là gì |
|---|---|
| `404` | Mã không có trong phiên mới nhất. Ví dụ một mã đã rời rổ VN30: feature cũ của nó vẫn nằm trong bảng, nhưng API không dùng để đoán |
| `502` | Model server từ chối feature. Thường là model và feature không khớp nhau, ví dụ vừa đổi tên một feature |
| `503` | PostgreSQL hoặc model server không trả lời |

`session` luôn có trong câu trả lời. Nếu pipeline hỏng ba ngày liền, API vẫn chạy bình thường và vẫn trả `200`, chỉ có `session` là đứng yên ở ba ngày trước. Đây lại là một kiểu hỏng không có lỗi, và Phase 5 sẽ canh nó.

Tự thử: [bài 12 của sổ tay](commands.md#tự-thực-hành).
