# Biên bản sự cố

Xử lý xong một sự cố thì viết lại, để lần sau không mất công tìm lại từ đầu. Nghề vận hành gọi đó là **postmortem**. Nó không hỏi *ai làm sai*, mà hỏi *vì sao hệ thống để chuyện đó xảy ra, và vì sao không ai biết sớm hơn*.

Các sự cố ở đây là bài tập ở phần 6 của Phase 5: có người cố ý gây ra, và người xử lý chỉ được biết triệu chứng.

## 1. API đọc một phiên không có thật

**2026-12-27, 21:09 đến khoảng 21:40.**

**Triệu chứng.** Một khách hàng báo số của FPT thay đổi giữa Chủ nhật, từ +0,43% lên +2,32%. BSR từ +4,71% xuống +2,00%. Không có cảnh báo nào, và mọi thứ trên Argo CD đều xanh.

**Nguyên nhân.** Có người ghi thẳng vào bảng `features` 30 dòng cho phiên 26/12/2026, một ngày thứ Bảy. API luôn lấy phiên mới nhất trong bảng đó, nên nó dùng 30 dòng này. Model không đổi và không sai: đầu vào khác thì đầu ra khác.

**Tìm ra như thế nào.**

1. Version trong câu trả lời vẫn là 8, và cùng đầu vào thì model luôn ra cùng một số. Vậy đầu vào đã đổi.
2. `session` trong câu trả lời là 26/12, trong khi phiên giao dịch gần nhất là 25/12.

`session` nằm ngay trong câu trả lời đầu tiên. Lần sau, đọc hết câu trả lời của API trước khi chạy bất cứ lệnh nào.

**Sửa.** Xóa phiên 26/12 khỏi `features`. `materialize` không sửa được: nó chép những phiên R2 có, chứ không xóa phiên mà R2 không có. Sau đó hỏi lại vài mã để chắc là số đã về như cũ.

**Vì sao không ai biết sớm hơn.** Cảnh báo canh một nơi, còn API đọc nơi khác:

| Phép kiểm tra | Nó nhìn vào | Thứ API đọc |
|---|---|---|
| `FeaturesTooOld` | Bảng `predictions` | Bảng `features` |
| Drift | Feature trên R2 | Bảng `features` |

Các con số giả lại được chép từ một phiên thật hồi tháng 4, nên có đo drift ngay trên bảng `features` cũng không thấy lạ.

**Đã làm để không lặp lại.**

- **Ngăn chặn:** database từ chối feature của một phiên mà pipeline chưa dự đoán.
- **Phát hiện:** cảnh báo [StoreTablesDiffer](alerts.md#storetablesdiffer) kêu khi hai bảng lệch nhau. `FeaturesTooOld` cũng chuyển sang đọc bảng `features`.

**Vẫn còn hở.** Hai cách trên không thấy khi có người *sửa con số* trong một dòng đang có, vì hai bảng vẫn khớp nhau. Chuyện đó đến tối mới lộ ra, khi `check-answers` [tính lại từng câu trả lời](skew.md).
