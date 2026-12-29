# Feast và feature store

Bạn đã có một feature store tự làm: bảng feature trên R2, bản sao trong PostgreSQL, và bước `materialize` ở giữa. Feast là công cụ mã nguồn mở làm đúng những việc đó. Bài này cho 18 feature của project chạy qua Feast trên máy bạn, rồi so với bản tự làm.

Góc thực hành nằm ở [feature_store/](../../feature_store/definitions.py). Cluster không dùng nó.

## Tên gọi trong Feast

| Trong Feast | Là gì | Trong project |
|---|---|---|
| Entity | Feature này nói về ai | Mã cổ phiếu |
| Feature view | Một bảng feature, kèm cột "biết từ lúc nào" | `features.parquet` |
| Offline store | Toàn bộ lịch sử, để train | R2 |
| Online store | Giá trị mới nhất, để API hỏi | PostgreSQL |
| `materialize` | Chép từ offline sang online | Bước `materialize` của `daily` |
| Feature service | Danh sách feature mà một model cần | Signature của mỗi version |

Bạn khai báo tất cả trong một file, `definitions.py`, rồi chạy `feast apply`. Từ đó ai cần feature thì hỏi Feast theo tên, không cần biết file nằm đâu.

## Ghép đúng thời điểm

Đây là lý do lớn nhất để các công ty dùng feature store.

Một công ty làm ăn quý 3 bị lỗ. Quý 3 kết thúc ngày 30/9, nhưng báo cáo đến **28/10** mới công bố. Bạn muốn thêm feature "lợi nhuận tăng bao nhiêu" và phải ghép báo cáo vào từng ngày trong quá khứ:

| Tối ngày | Ghép theo ngày công bố | Ghép theo ngày hết quý |
|---|---|---|
| 01/10 | +5% (báo cáo quý 2) | **−30%** |
| 27/10 | +5% (báo cáo quý 2) | **−30%** |
| 28/10 | −30% | −30% |

Cột bên phải là leakage. Tối 27/10 chưa ai biết công ty lỗ, vậy mà model được học như thể đã biết. Điểm lúc chấm sẽ rất đẹp, còn khi chạy thật thì tệ, vì ngoài đời không ai có báo cáo sớm một tháng.

Feast tránh lỗi này bằng một quy tắc: với mỗi dòng cần ghép, chỉ lấy giá trị mới nhất **đã biết tính đến lúc đó**. Cách ghép này tên là **point-in-time join**.

Feast không tự biết lúc nào là "đã biết". Bạn phải khai đúng cột. Khai nhầm cột ngày hết quý thì Feast vẫn chạy bình thường và cho ra cột bên phải.

**Vì sao project này chưa gặp lỗi đó?** Vì mọi feature đều tính từ giá, và giá của phiên nào thì biết ngay chiều hôm đó. Ghép theo ngày là đủ. Khi có thêm báo cáo tài chính, tin tức hay khối ngoại, mỗi thứ biết vào một giờ khác nhau, chuyện này mới khó.

## Giá trị cũ dùng được bao lâu?

"Mới nhất đã biết" có thể là từ rất lâu rồi. Feast có một giới hạn tuổi, gọi là **TTL** (time to live). Giá trị già hơn TTL thì coi như không có.

Ví dụ thật: ACB đổi sàn, nghỉ giao dịch từ 02/12 đến 08/12/2020. Ngày 09/12 giao dịch lại.

- Bản tự làm để **trống** feature của ACB, vì chưa đủ 60 phiên liền nhau để tính.
- Feast với TTL 14 ngày lấy feature của **01/12** điền vào 09/12. Bảng nhìn đầy đủ, nhưng con số là của tuần trước.

Trên toàn bộ dữ liệu có 31 dòng như vậy. Đổi TTL xuống 1 ngày thì còn 0. TTL nên bằng nhịp có số mới, cộng một khoảng trễ chấp nhận được: giá là 1 ngày, báo cáo quý là khoảng 120 ngày.

## Hai chỗ dễ hỏng ở online store

Cả hai đều thử thật với Feast 0.69, online store là SQLite.

**1. Quá hạn mà vẫn có số.** Lúc train, giá trị quá TTL thành ô trống. Lúc API hỏi thì khác: Feast **vẫn trả con số cũ**, chỉ ghi kèm trạng thái `OUTSIDE_MAX_AGE`. Code gọi Feast mà không đọc trạng thái thì model dự đoán bằng feature cũ, và không có lỗi nào hiện ra.

**2. Chép lại dữ liệu cũ thì đè mất dữ liệu mới.** Online store của Feast chỉ giữ một dòng cho mỗi mã. Chạy `materialize` cho tuần trước, ví dụ khi chạy bù, thì cả 33 mã quay về số của tuần trước.

Bản tự làm không bị chuyện thứ hai: PostgreSQL giữ mỗi phiên một dòng, và API luôn lấy phiên mới nhất.

## Feature service

Mỗi model khai danh sách feature của riêng nó. `model_v8` cần 18, `model_next` cần 17. Hai model cùng chạy, mỗi model nhận đúng phần của mình. Đây là cùng một ý với [hỏi model, đừng hỏi code](feature-change.md#cách-sửa-hỏi-model-đừng-hỏi-code), chỉ khác là danh sách nằm ở một chỗ chung cho cả công ty xem được.

## Khi nào đáng dùng?

| Đáng dùng khi | Chưa cần khi |
|---|---|
| Nhiều nhóm cùng dùng một feature | Một người, một model |
| Dữ liệu đến vào nhiều giờ khác nhau: giá, báo cáo, tin tức | Mọi thứ đến cùng lúc, mỗi ngày một lần |
| Nhiều model, mỗi model một danh sách feature | Danh sách feature ngắn, ít đổi |

Cái giá phải trả: thêm một hệ thống phải nuôi. Ở project này, Feast 0.69 còn đòi pandas cũ hơn bản đang dùng, nên phải tách ra một môi trường riêng.

Con số thì không khác: 75.593 dòng mà cả hai cùng có, chênh lệch lớn nhất là 0. Vậy câu hỏi không phải "cái nào đúng hơn", mà là "có đáng nuôi thêm không".

## Kết luận cho project này

**Không chuyển sang Feast.** Chỉ có một nguồn dữ liệu, đến mỗi ngày một lần, và một model dùng nó. Bản tự làm cho ra cùng con số, lại giữ được mọi phiên trong online store nên chạy bù không đè mất số mới.

Giữ lại hai thói quen học được từ Feast:

- Mỗi nguồn dữ liệu mới phải có cột "biết từ lúc nào", và `validate` phải kiểm tra cột đó.
- Mỗi feature phải có hạn dùng, và quá hạn thì không được im lặng.

Xét lại khi có thêm nguồn công bố vào giờ khác, như báo cáo tài chính, hoặc có thêm nhóm khác dùng chung feature.

Tự thử: [bài 25 của sổ tay](commands.md#tự-thực-hành).
