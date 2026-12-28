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

## 2. Bản tin và app nói ngược nhau

**2026-12-28, 19:03 đến 19:30.**

**Triệu chứng.** Nhóm viết bản tin lấy số trong bảng `predictions`, còn app hỏi API. Cùng phiên 28/12, bảng ghi VNM −0,04%, API trả lời +0,14%. FPT và GAS cũng lệch. Pipeline tối đó xanh cả 16 bước, và không có cảnh báo nào.

**Nguyên nhân.** Lúc 18:16 có người đổi nhãn `champion` trong MLflow từ version 8 sang version 3. Pipeline đoán bằng `champion`, nên nó dùng version 3. API chạy theo Git, nên nó vẫn dùng version 8.

**Tìm ra như thế nào.**

1. Lấy cùng giá, cùng feature của phiên 28/12 rồi chạy `predict` bằng version 3: ra đúng bộ số của bản tin.
2. Đổi sang version 8, không đổi gì khác: ra đúng bộ số của app.

Hai bộ số chỉ khác nhau ở version, vậy dữ liệu không có lỗi. Đây là cách tách nguyên nhân đáng nhớ: **mỗi lần chỉ đổi một thứ**.

Có một đường ngắn hơn: bảng `predictions` có cột `model_version`, và API cũng trả về `model_version`. Đặt hai con số đó cạnh nhau là thấy ngay 3 và 8.

**Số nào đúng?** Số của version 8. Không phải vì nó mới hơn, mà vì nó là **bản đã được duyệt**: `prod.yaml` ghi 8, qua một pull request có người merge. Version 3 lên làm `champion` mà không ai duyệt.

**Sửa.**

1. Bấm **Sync** ở `model-prod` trên Argo CD. Job `promote` chạy lại và đưa `champion` về version 8. Không sửa tay trong MLflow, vì sửa tay chính là cách sự cố bắt đầu.
2. Chạy lại `daily` cho phiên 28/12. Bước này dễ quên: sửa xong nguyên nhân thì **số sai vẫn nằm trong bảng**, và khách vẫn đang đọc nó.
3. So cả 30 mã giữa bảng và API: khớp hết.

Phiên 25/12 trong bảng cũng ghi version 3, và **không sửa**. Tối hôm đó version 3 đúng là `champion`. Bảng này ghi lại điều đã nói với khách, sửa nó là sửa lịch sử, và sau này version 8 sẽ bị chấm điểm cho những con số nó không đoán.

**Vì sao không ai biết sớm hơn.** "Đang dùng version nào" được ghi ở hai nơi, Git và MLflow. Argo CD chỉ canh Git. MLflow thì không có đăng nhập, và không lưu lại ai đã đổi nhãn. Cả tám cảnh báo đều hỏi về dữ liệu, tốc độ và lỗi, không cái nào hỏi về version.

**Đã làm để không lặp lại.** Trước khi đoán, pipeline so `champion` với version trong `prod.yaml`. Khác nhau thì nó dừng, không ghi gì, và cảnh báo `PipelineFailed` kêu:

```
predicted nothing: the champion is version 3, but the approved version is 8
```

Có một cách khác là vẫn ghi số rồi mới báo động. Không chọn cách đó, vì **gửi đi số sai tệ hơn là chưa có số để gửi**: chưa có thì khách chờ, còn số sai thì khách đã dùng mất rồi.

**Vẫn còn hở.** Ai mở được MLflow vẫn đổi được nhãn, chỉ là giờ pipeline không tin nhãn đó nữa. Giới hạn ai gọi được MLflow là việc của Phase 6.
