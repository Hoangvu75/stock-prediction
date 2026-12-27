# API có nói đúng lời model không?

Hệ thống có hai nơi tính dự đoán:

| | Pipeline | API |
|---|---|---|
| Chạy lúc nào | 19:00 mỗi tối | Mỗi khi có người hỏi |
| Lấy feature từ | File gốc trên R2 | Bản sao trong PostgreSQL |

**Cùng mã, cùng phiên, cùng version thì hai bên phải ra cùng một số.** Model không ngẫu nhiên: đưa vào 18 con số giống nhau thì luôn ra một đáp số. Hai số khác nhau nghĩa là feature đưa vào đã khác nhau. Trong nghề, chuyện này gọi là **training-serving skew**.

## Ví dụ có thật

Ngày 26/12/2026, API trả lời về FPT 146 lần, đều là phiên 25/12 và version 5:

- 145 lần: +0,43%
- 1 lần, lúc 21:24: **+2,57%**

Lần đó có người đang làm bài 12 và đã sửa `ret_60` của FPT trong PostgreSQL. API vẫn trả `200`, không có lỗi nào.

## Kiểm tra bằng cách nào

Mỗi tối, bước `check-answers` đọc lại mọi câu API đã trả lời. Với từng câu, nó lấy feature của phiên đó **trên R2**, đưa cho **đúng version đã trả lời**, rồi so hai con số.

Nó không dùng `champion` hiện tại để so, vì hai version khác nhau thì vốn đã đoán khác nhau.

## Khác gì với chấm điểm

| | [Chấm điểm](scoring.md) | Kiểm tra này |
|---|---|---|
| Câu hỏi | Model đoán có đúng không? | API có nói đúng lời model không? |
| So với | Giá thật | Số tính lại từ R2 |
| Biết khi nào | Sau 5 phiên | Ngay tối đó |
| Một lần lệch | Bình thường | **Luôn có nguyên nhân** |

Điểm số có may rủi nên phải chờ nhiều phiên. Ở đây không có may rủi, nên lệch một lần cũng phải đi tìm lý do.

## Đọc trang Grafana

<http://grafana.localhost/d/model>

| Ô | Cho biết |
|---|---|
| **Answers of the API** | Số câu đã kiểm tra, của 5 phiên gần nhất |
| **Different answers** | Bao nhiêu câu bị lệch. Bình thường là 0 |
| **Where the API and the pipeline disagree** | Mã nào, version nào, lệch mấy câu, từ lúc nào đến lúc nào. Cột **Pipeline** là số đúng |

Hãy nhìn **ai bị lệch** và **từ lúc nào** để đoán nguyên nhân:

| Bạn thấy | Thường là vì |
|---|---|
| Một mã, trong một khoảng ngắn | Dòng của mã đó trong PostgreSQL bị sửa hoặc ghi hỏng |
| Mọi mã, từ một thời điểm trở đi | Code mới ở API, model server hoặc bước `materialize` |
| Chỉ những câu trước lúc bạn chạy lại một phiên | Không phải lỗi. Chạy lại thì giá được tải lại, và feature trên R2 đổi theo |

Cách sửa dữ liệu trong PostgreSQL luôn là chép lại từ R2: [mục 11 của sổ tay](commands.md#11-tra-một-mã-trong-online-store). Các câu đã trả lời sai thì vẫn nằm trong bảng, vì chúng đã đến tay người hỏi.

## Điều mà nó không thấy

Nếu feature **sai ngay từ gốc**, ví dụ code tính `ret_60` bị nhầm, thì R2 cũng sai theo. Hai bên cùng nhận một con số sai nên vẫn khớp nhau, và ô **Different answers** vẫn hiện 0.

Vì vậy không có một phép kiểm tra nào đủ cả. Mỗi chỗ hỏng có người canh riêng:

| Hỏng ở đâu | Ai bắt được | Khi nào |
|---|---|---|
| Giá tải về vô lý | `validate` | Trước khi dự đoán |
| Model mới đoán vô lý | `gate` | Trước khi lên staging |
| Model server cho số khác model gốc | `smoke-test` | Trước khi lên production |
| API nhận feature khác với R2 | `check-answers` | Tối hôm đó |
| Đầu vào khác hẳn lúc model học | [`check-drift`](drift.md) | Tối hôm đó |
| Model đoán kém đi | `score` | Sau vài tháng |

## Cất các câu trả lời lên R2

Bảng `prediction_log` là bản gốc duy nhất của những gì API đã nói, mà PostgreSQL ở đây không có backup. Vì vậy mỗi tối bước `save-answers` chép nó sang `stock-prediction-daily/prediction-log/`, mỗi ngày (giờ UTC) một file.

Bước này chỉ thêm dòng, không bao giờ bớt. Nếu database bị xóa rồi dựng lại, các câu cũ trên R2 vẫn còn. Chỉ mất những câu trả lời từ lần chép gần nhất đến lúc database bị xóa.

Tự thử: [bài 17 của sổ tay](commands.md#tự-thực-hành). Code: [answers.py](../../src/stock_prediction/answers.py).
