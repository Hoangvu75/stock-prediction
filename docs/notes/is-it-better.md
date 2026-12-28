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

## Ba câu để hỏi khi thấy điểm cao hơn

1. Chấm trên bao nhiêu phiên, và hai bên có cùng một đề không?
2. Không đổi gì thì con số này tự nhảy bao nhiêu?
3. Đã thử bao nhiêu cách trước khi ra cách này?

Những lần thử thật của project và luật khi thử: [better-model.md](better-model.md).
