# Model mới có hơn thật không?

Đồng nghiệp mở pull request thêm một feature và viết: *"Chấm trên 20 phiên gần nhất: model mới được 0,09, model cũ 0,04. Hơn gấp đôi, merge nhé!"* Merge không?

## Chấm bao nhiêu phiên thì đủ?

Đội bóng mạnh hơn vẫn có thể thua một trận. Mỗi phiên là một trận, `rank_ic` là tỉ số. Thử trên điểm thật từng phiên 2018–2025: model B **tốt hơn thật** (A được 0,04, B được 0,06), nhưng chỉ nhìn vài phiên thì bao nhiêu lần B trông tệ hơn?

| Chấm trên | B trông tệ hơn A |
|---|---|
| 20 phiên (1 tháng) | 34% |
| 60 phiên (3 tháng) | 28% |
| 180 phiên (9 tháng) | 17% |
| 1000 phiên (4 năm) | 2% |

Vì vậy `evaluate` chấm trên 4 năm.

## Đừng đọc ngược con số đó

34% nghĩa là: *nếu đã biết B tốt hơn thật*, thì 34% số lần nó trông tệ hơn. Trong pull request ta chưa biết điều đó. Câu cần hỏi là ngược lại: *thấy B trông tốt hơn, thì nó tốt thật bao nhiêu phần?*

Trên 20 phiên, một feature **vô dụng** vẫn trông hơn ít nhất 0,05 ở 23% số lần, chỉ do may. Feature có ích thật (hơn 0,02) thì 33%. Giả sử nhóm thử 10 feature và 1 cái có ích:

- 9 cái vô dụng cho ra khoảng 2 kết quả đẹp như vậy.
- 1 cái có ích cho ra khoảng 0,3.

Vậy trong 7 pull request đẹp như của đồng nghiệp, chỉ khoảng 1 cái là thật. Nên luôn hỏi thêm: **đã thử bao nhiêu feature trước cái này?**

## "Merge đi, có vấn đề thì revert"

Với code thường thì ổn: deploy hỏng thì vài phút sau có lỗi 500. Model không giỏi hơn thì **không có gì báo cả**: API vẫn trả `200`, Grafana vẫn xanh. Muốn biết phải chấm vài trăm phiên. Trong lúc đó bạn nuôi thêm một nguồn dữ liệu có thể hỏng bất cứ tối nào.

Với code, revert là lưới an toàn. Với model, lưới an toàn nằm **trước** khi merge.

## Chấm đủ 4 năm rồi thì tin được chưa?

Chưa hẳn. Thử như thử một cái cân: đặt cùng một vật lên nhiều lần, xem số tự nhảy bao nhiêu.

Cùng dữ liệu, cùng feature, cùng thuật toán, chỉ đổi **seed**. LightGBM có bốc thăm khi học: mỗi cây chỉ được xem 7 trong 18 feature, và seed quyết định lượt bốc thăm. Train 21 lần như vậy, đều chấm trên 2022–2025:

| Lần train | `rank_ic` |
|---|---|
| Thấp nhất | 0,038 |
| Model hiện tại | 0,042 |
| Cao nhất | 0,048 |

Không cải tiến gì mà điểm tự nhảy từ 0,038 đến 0,048. Vậy "0,042 lên 0,044" không nói lên điều gì.

## Điểm là nhiễu thì quyết định bằng lý do

| Pull request | Điểm 4 năm | Quyết định |
|---|---|---|
| Sửa lỗi: `ret_5` đang tính nhầm thành 6 phiên | 0,042 → 0,040 | **Merge.** Model đang học từ con số sai |
| Thêm một feature cho vui | 0,042 → 0,044 | **Đóng.** Không giỏi hơn, mà thêm thứ phải nuôi |

Hai thay đổi cùng cỡ 0,002, đều là nhiễu, mà quyết định ngược nhau.

## Bảng điểm trong pull request

Không ai nên phải tự train 20 lần để duyệt một pull request. Khi pull request đụng tới feature, tham số, dữ liệu hay thư viện, CI làm việc đó: train `main` 10 lần, train bản mới 10 lần với cùng 10 seed, rồi ghi kết quả thành một bình luận. Ví dụ khi bỏ một feature:

| | main | this pull request |
|---|---|---|
| `rank_ic`, average of 10 trainings | 0.0428 | 0.0416 |
| Lowest and highest of the 10 | 0.0395 to 0.0482 | 0.0359 to 0.0437 |
| Sessions, predictions | 992, 30,707 | 992, 30,707 |

> **Nobody can tell.** The difference is -0.0012, and luck alone moves it anywhere between -0.0035 and +0.0009.

Đọc từ trên xuống:

1. **Trung bình 10 lần train.** Một lần train có thể gặp may, trung bình 10 lần thì ít hơn nhiều.
2. **Thấp nhất và cao nhất.** Hai khoảng chồng lên nhau nhiều thì chênh lệch trung bình khó có ý nghĩa.
3. **Số phiên và số dự đoán.** Đề có giống nhau không. Nếu một bên thiếu vài dòng, công cụ chỉ chấm trên phần chung và ghi rõ thiếu bao nhiêu.
4. **Câu in đậm.** Công cụ bốc thăm lại các phiên 10.000 lần để xem chênh lệch tự nhảy tới đâu. Khoảng đó có số 0 ở giữa thì chưa kết luận được gì.

| Câu in đậm | Nghĩa là | Việc của bạn |
|---|---|---|
| **Probably better** | Chênh lệch vượt quá mức may rủi | Hỏi đã thử bao nhiêu cách, đọc code, rồi mới merge |
| **Probably worse** | Tệ hơn, vượt quá mức may rủi | Đóng, trừ khi đang sửa một con số sai |
| **Nobody can tell** | Điểm không giúp được gì | Quyết định bằng lý do của thay đổi |
| **Too good to be true** | Trên 0,15, trong khi bài toán này chỉ tới khoảng 0,05 | Tìm chỗ feature nhìn thấy tương lai |
| **Exactly the same** | Từng phiên giống hệt nhau | Thay đổi không chạm tới model |
| **The scores cannot be compared** | Hai bên có đáp án khác nhau | Xem ai đã đổi `target` hoặc giá |

Công cụ chỉ thấy điểm. Nó **không đọc code**, nên không biết con số được tính có đúng không và lý do có hợp lý không. Hai việc đó là của người duyệt.

## Ba câu để hỏi khi thấy điểm cao hơn

1. Chấm trên bao nhiêu phiên, và hai bên có cùng một đề không?
2. Không đổi gì thì con số này tự nhảy bao nhiêu?
3. Đã thử bao nhiêu cách trước khi ra cách này?

Những lần thử thật của project và luật khi thử: [better-model.md](better-model.md).
