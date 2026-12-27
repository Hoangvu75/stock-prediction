# Offline store và online store

Mỗi tối, feature và dự đoán được ghi vào R2. Từ phần 2 của Phase 4, chúng được chép thêm sang PostgreSQL. Cùng một con số nằm ở hai nơi, vì hai nơi trả lời hai kiểu câu hỏi khác nhau.

| | Offline store (R2) | Online store (PostgreSQL) |
|---|---|---|
| Câu hỏi | "Cho tôi toàn bộ lịch sử của mọi mã" | "Cho tôi BSR, phiên mới nhất" |
| Số dòng mỗi lần đọc | Khoảng 78.000 | 1 |
| Ai dùng | `train`, `evaluate`, tra cứu lại | API ở phần 3 |
| Đọc một dòng BSR mất | Khoảng 1,4 giây | Khoảng 0,3 mili giây |

R2 chậm không phải vì nó dở. File trên R2 được xếp để đọc cả bảng, và nằm ngoài internet. PostgreSQL có index theo mã, nên đi thẳng đến đúng dòng.

Kho hàng và quầy bán lẻ cũng vậy: kho đủ mọi thứ nhưng lấy một món thì lâu, quầy chỉ bày thứ hay được hỏi và đưa ra ngay.

## Quy tắc: chỉ chép một chiều

Hai nơi cùng giữ một con số thì sớm muộn sẽ lệch nhau, nếu cả hai đều được sửa. Vì vậy:

- **R2 là bản gốc.** Pipeline tính xong thì ghi vào đây trước.
- **PostgreSQL là bản sao.** Chỉ được chép từ R2 sang, không ai tính hay sửa trực tiếp trong đó.

Quy tắc chỉ viết ra giấy thì sẽ có ngày bị quên, nên có thêm hai lớp canh. Database **từ chối** một dòng `features` không có dự đoán đi kèm. Và nếu hai bảng vẫn lệch nhau thì cảnh báo [StoreTablesDiffer](alerts.md#storetablesdiffer) kêu. Cả hai ra đời từ [một sự cố](incidents.md#1-api-đọc-một-phiên-không-có-thật).

Việc chép từ offline sang online có tên riêng là **materialize**. Trong pipeline hằng ngày, đó là bước `materialize`.

Bước này chép phiên hôm nay trước. Sau đó nó so hai bên và chép **mọi phiên có trên R2 mà PostgreSQL chưa có**. Nhờ vậy:

- PostgreSQL hỏng vào tối thứ Hai thì tối thứ Ba tự chép bù.
- Xóa cả database thì lần chạy sau dựng lại từ đầu. Vì thế nó không cần backup.

Đây là cùng một ý với chạy bù: so cái đang có với cái phải có, rồi làm phần còn thiếu.

## Trong đó có gì

| Bảng | Mỗi dòng là | Các cột |
|---|---|---|
| `features` | Một mã, một phiên | `symbol`, `session`, `features` (18 con số, dạng JSON) |
| `predictions` | Một mã, một phiên | `symbol`, `session`, `prediction`, `model_version` |
| `outcomes` | Một mã, một phiên đã có đáp án | `symbol`, `session`, `actual`: giá thật sự đã tăng hay giảm bao nhiêu |
| `scores` | Một phiên, một version | `rank_ic`, `mae` và vài con số khác: [scoring.md](scoring.md) |
| `answer_checks` | Một mã, một phiên, một version | API đã trả lời mấy câu, mấy câu khác với pipeline: [skew.md](skew.md) |

Database này còn có bảng `prediction_log`, do API ghi. Nó không phải bản sao mà là bản gốc: [prediction-api.md](prediction-api.md#prediction-log-vì-sao-phải-ghi-lại).

Con số được chép **chính xác từng bit**. Nghe có vẻ cầu kỳ, nhưng chỉ cần làm tròn khác đi, một cây quyết định có thể rẽ sang nhánh khác. Khi đó API và pipeline cho ra hai dự đoán khác nhau cho cùng một mã, cùng một phiên. Đó cũng là skew.

## Feast là gì?

Tài liệu MLOps hay nhắc đến **feature store**, và Feast là một công cụ như vậy. Nó làm đúng ba việc ở trên: giữ offline store, giữ online store, và `materialize` giữa hai bên. Ta tự làm trước để hiểu nó giải quyết chuyện gì, rồi Phase 7 thử thay bằng Feast và so sánh.

## Dự đoán trong PostgreSQL có thể khác model server

Bảng `predictions` ghi version đã dự đoán **tối hôm đó**. Model server chạy version được chọn **bây giờ**. Hai version khác nhau thì hai con số khác nhau, và không bên nào sai. Vì vậy mỗi dự đoán luôn được lưu kèm `model_version`.

Tự thử: [bài 11 của sổ tay](commands.md#tự-thực-hành).
