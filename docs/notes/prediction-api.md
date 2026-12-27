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

Mỗi tối, pipeline tính lại từng câu trong bảng này để kiểm tra API có nói đúng lời model không: [skew.md](skew.md).

Bảng này khác hai bảng `features` và `predictions` ở một điểm: nó là **bản gốc**, nên mỗi tối được chép sang R2. API có tài khoản riêng: đọc được mọi bảng, nhưng chỉ ghi được vào bảng log của mình.

## Model chỉ học tới 18/12, sao vẫn đoán được hôm nay?

Vì dữ liệu model **đã học** và dữ liệu **đưa cho nó lúc hỏi** là hai thứ khác nhau. Lúc học, model rút ra quy luật. Lúc hỏi, API đưa nó 18 feature của phiên mới nhất, và nó áp quy luật vào đó. Giống học sinh học xong sách rồi làm đề chưa gặp.

Model cũng không đoán "ngày mai". Nó đoán giá thay đổi bao nhiêu **trong 5 phiên, tính từ phiên của feature**. Vì vậy điều quan trọng là feature mới đến đâu:

| Trong PostgreSQL | API trả lời |
|---|---|
| Có feature tới 25/12 | Đoán cho 5 phiên sau 25/12. Model học tới 18/12 không sao cả |
| Chỉ có tới 18/12, vì pipeline hỏng cả tuần | Vẫn `200`, nhưng đoán cho 5 phiên sau 18/12, tức là tới 25/12, ngày đã qua. Chỉ dòng `session` cho biết điều đó |
| Mã khác có tới 25/12, riêng FPT tới 18/12 | `404` cho FPT |

Model không biết mình đang thiếu dữ liệu và không tự điền chỗ thiếu.

## Khi nào API không trả lời

Không trả lời thì người gọi biết là không có dự đoán. Trả lời bằng số cũ hay số sai thì họ không biết. Vì vậy:

| Trả về | Nghĩa là gì |
|---|---|
| `404` | Mã không có trong phiên mới nhất. Ví dụ một mã đã rời rổ VN30: feature cũ của nó vẫn nằm trong bảng, nhưng API không dùng để đoán |
| `502` | Model server từ chối feature. Thường là model và feature không khớp nhau, ví dụ vừa đổi tên một feature |
| `503` | PostgreSQL hoặc model server không trả lời |

`session` luôn có trong câu trả lời. Nếu pipeline hỏng ba ngày liền, API vẫn chạy bình thường và vẫn trả `200`, chỉ có `session` là đứng yên ở ba ngày trước. Đây lại là một kiểu hỏng không có lỗi, và Phase 5 sẽ canh nó.

Tự thử: [bài 12 của sổ tay](commands.md#tự-thực-hành).
