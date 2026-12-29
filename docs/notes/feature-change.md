# Đổi feature mà không làm hỏng model đang chạy

Đồng nghiệp mở pull request bỏ feature `day_of_week`. Lý do hợp lý, điểm không đổi, bạn merge. Tối nay lúc 19:00 chuyện gì xảy ra?

## Model nhớ đúng những câu hỏi nó đã học

Hãy hình dung model là một bác sĩ chỉ biết khám theo một tờ phiếu 18 ô. Version 8 học bằng phiếu 18 ô, nên khám bệnh nhân nào nó cũng cần đủ 18 ô đó.

`features.py` là nơi in phiếu. Đổi `features.py` thì tối nay phiếu mới được dùng ngay, nhưng bác sĩ vẫn là version 8. Version mới chỉ có sau khi train, qua gate, rồi được bạn duyệt, có khi vài ngày sau.

**Code đổi ngay, model đổi sau.** Khoảng giữa đó là lúc hỏng.

## Vì sao thiếu một ô là hỏng cả phiếu?

Trong tối đó, từng bước chạy như sau:

1. `ingest`, `validate`: chỉ đụng tới giá. Xanh.
2. `features`: code mới tính 17 cột rồi ghi ra bảng. Code nói 17, bảng có 17, khớp nhau nên cũng **xanh**.
3. `predict`: lấy version 8 từ MLflow. Version 8 mang theo danh sách 18 cột của nó, đối chiếu với bảng và thấy thiếu. **Đỏ.**

Lạ ở chỗ: không cây nào của version 8 hỏi tới `day_of_week`. Vậy sao không cho qua? Vì bên trong, LightGBM đọc theo **số thứ tự ô**, không theo tên. `day_of_week` là ô 17, `month` là ô 18. Bỏ `day_of_week` thì `month` trượt xuống ô 17, và mọi câu hỏi về ô 18 đều gặp ô trống.

Ép nó chạy với 17 cột, phiên 25/12:

| Mã | Đủ 18 cột | Ép chạy với 17 cột |
|---|---|---|
| BSR | +4,71% | +5,10% |
| TCX | +1,74% | +2,68% |
| FPT | +0,43% | +1,13% |

Mã nào cũng ra số sai, mà không có lỗi nào hiện lên. Dừng lại và báo lỗi tốt hơn nhiều.

## Bỏ và thêm hỏng theo hai cách khác nhau

Thử thật trên code cũ của project:

| Đổi gì | Pipeline tối nay | API |
|---|---|---|
| Bỏ `day_of_week` | Đỏ ở bước `predict` | Vẫn trả số của hôm trước |
| Thêm `ret_3` | **Xanh hết** | **Lỗi ở mọi lượt gọi** |

Bỏ thì phiếu thiếu một ô, model không khám được. Dễ thấy vì pipeline đỏ.

Thêm thì nguy hiểm hơn. Pipeline tự bỏ qua ô thừa nên vẫn xanh, còn server model lại từ chối phiếu có ô lạ. Hai nơi cùng dùng một model mà xử lý khác nhau.

## Cách sửa: hỏi model, đừng hỏi code

Khi train, MLflow lưu kèm model danh sách cột nó cần, gọi là **signature**. Bạn đã thấy nó trên trang của mỗi version. Giờ mọi nơi trong project đều đọc danh sách đó: lấy đúng cột model cần, bỏ qua cột thừa, và báo rõ tên nếu thiếu.

## Thêm trước, bỏ sau

**Thêm một feature:**

1. Merge code tính thêm cột. Version cũ bỏ qua nó, không ai thấy gì khác.
2. Train version mới. Nó học cả cột mới.
3. Gate, staging, prod như mọi khi.

**Bỏ một feature:**

1. Chuyển tên nó từ `FEATURES` sang `RETIRED`. Cột **vẫn được tính** cho version cũ, nhưng version mới không học nó nữa.
2. Train version mới, đưa lên prod.
3. Khi không còn version nào cần nó, **kể cả version để quay về**, mới xóa hẳn.

Bước 3 hay bị quên nhất. Xóa sớm thì prod vẫn chạy, nhưng hôm nào phải quay về version 8 thì version 8 không chạy được nữa. Bạn mất đường lui mà không hay biết.

## Đổi cách tính mà giữ nguyên tên

Ví dụ `ret_5` đổi từ 5 phiên thành 6 phiên. Tên vẫn đúng, số cột vẫn đủ, không chỗ nào báo lỗi, nhưng version cũ nhận một con số nó chưa từng học. Đây là kiểu nguy hiểm nhất.

Cách an toàn: coi nó là **một feature mới** với tên mới (`ret_6`), rồi làm theo hai danh sách ở trên.
