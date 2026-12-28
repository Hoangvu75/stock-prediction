# Chấm điểm dự đoán khi đã có giá thật

Đến hết Phase 4, ta biết model **chạy đúng**. Phần này trả lời câu khác: nó **đoán đúng** không?

## Chấm bằng cách nào

Ví dụ có thật: tối 25/12/2026, pipeline đoán BSR tăng 4,47% sau 5 phiên.

| Ngày | Chuyện gì xảy ra |
|---|---|
| 25/12 | Giá đóng cửa 18.900. Dự đoán được lưu lại |
| 28/12 đến 31/12 | Chưa biết đúng hay sai |
| 04/01 | Đủ 5 phiên (01/01 nghỉ). Tối đó bước `score` so với giá thật |

Bước `score` đứng cuối pipeline hằng ngày. Mỗi tối nó chấm lại **mọi** phiên đã có đáp án, nên không sót phiên nào. Giá quá khứ bị sửa thì điểm cũng tự sửa theo.

Nó dùng đúng công thức của `evaluate`. Cho nó chấm lại 992 phiên của 2022–2025 như thể vừa đoán xong, `rank_ic` ra 0,041709, trùng tuyệt đối với `metrics.json`. Vì vậy điểm trên trang này so được với điểm lúc train.

## Một phiên không nói lên điều gì

`rank_ic` so bảng xếp hạng model đoán với bảng xếp hạng thực tế: 1 là cùng thứ tự, 0 là đoán mò. Trung bình model này được 0,04, chỉ hơn đoán mò một chút, nên điểm từng phiên nhảy rất mạnh:

| Lấy trung bình bao nhiêu phiên | Điểm thường nằm trong khoảng | Số lần ra điểm âm, dù model vẫn tốt |
|---|---|---|
| 1 | −0,40 đến +0,46 | 42% |
| 20 (1 tháng) | −0,14 đến +0,24 | 37% |
| 60 (3 tháng) | −0,06 đến +0,15 | 25% |
| 120 (nửa năm) | −0,02 đến +0,12 | 10% |
| 250 (1 năm) | +0,01 đến +0,08 | 0% |

Đo trên 2022–2025, "thường" là 90 trên 100 lần.

**Thấy một điểm số, hãy hỏi "tính trên bao nhiêu phiên?" trước khi hỏi "cao hay thấp?".** Cùng là −0,05: sau 20 phiên là bình thường, sau 120 phiên thì rất có thể có vấn đề.

## Đọc trang Grafana

<http://grafana.localhost/d/model>

| Ô | Cho biết |
|---|---|
| **Sessions scored** / **Sessions waiting** | Bao nhiêu phiên đã chấm được, bao nhiêu phiên còn chờ đáp án |
| **Average miss** và **Miss of "no change"** | Trung bình đoán lệch bao nhiêu, so với việc luôn nói "giá không đổi". Hai số gần bằng nhau là bình thường: model này dùng để **xếp hạng**, không phải để biết tăng bao nhiêu |
| **Is the score still as usual?** | Ô quan trọng nhất. Chưa đủ phiên thì nó ghi `too early`. Hãy đọc dòng dài nhất đã đủ phiên |
| **rank_ic by session** | Mỗi chấm là một phiên. Đường xanh là trung bình 60 phiên, chỉ hiện khi đã đủ 60 |
| **The latest session with an answer** | Từng mã: đoán gì, thực tế ra sao |

## Model có vấn đề thì thấy ở đâu?

Đừng lẫn hai con số: **dự đoán** là model nói giá sẽ tăng giảm bao nhiêu phần trăm, có ngay tối đó. **`rank_ic`** là model nói đúng đến đâu, 5 phiên sau mới có. Vì vậy có hai loại dấu hiệu, và cách phản ứng khác hẳn nhau:

| | Điểm thấp | Kết quả bất thường |
|---|---|---|
| Ví dụ | `rank_ic` trung bình −0,05 | Cả 30 mã cùng bị đoán giảm 8%, trong khi xưa nay chỉ từ −3% đến +8% |
| Bao lâu mới kết luận được | Cần nhiều phiên | Ngay trong tối đó |
| Việc đầu tiên | Xem tính trên bao nhiêu phiên | Cho version trước đoán trên **cùng dữ liệu** |

**Vì sao cho version trước đoán trên cùng dữ liệu?** Vì chỉ đổi một thứ nên biết ngay thủ phạm:

- Version trước đoán bình thường: lỗi ở version mới. Quay về version trước, rồi tìm nguyên nhân sau.
- Version trước cũng đoán lạ: lỗi ở dữ liệu. Quay về cũng vô ích, phải kiểm tra giá và feature.

**Hai version học từ dữ liệu khác nhau, so như vậy có công bằng không?** Có. Dữ liệu lúc học đã nằm trong model, nó chính là thứ ta muốn so. Thứ phải giống nhau là dữ liệu **đưa vào** tối nay, như hai học sinh học hai bộ sách nhưng làm cùng một đề. Học thêm một tuần chỉ làm dự đoán lệch chút ít: version 3 và 5 lệch nhau khoảng 0,2 điểm phần trăm.

Ngoại lệ là khi version mới **đổi cách tính feature**, ví dụ đổi `ret_60` từ tỉ lệ sang phần trăm. Đưa feature mới cho version cũ thì nó cũng đoán sai. Khi đó phải giữ giống nhau ở giá gốc, rồi để mỗi version tính feature bằng code của chính nó: tìm commit theo [mục 7 của sổ tay](commands.md#7-model-này-là-gì-từ-đâu-ra). Nguyên tắc chung là mỗi lần chỉ đổi một thứ.

Quay về version cũ chỉ giúp khi version mới là nguyên nhân. Nếu thị trường thay đổi thì version cũ cũng đoán kém, có khi kém hơn, vì nó biết ít hơn.

## Phiên nào không được chấm

Phiên mà model có thể **đã học đáp án**. Ví dụ dùng model học đến 25/12 để đoán phiên 21/12: đáp án của 21/12 là giá ngày 28/12, còn model đã học những đáp án kéo dài đến 04/01. Điểm sẽ đẹp giả tạo. `score` bỏ phiên đó và ghi cảnh báo `may have seen the answer`. Chạy bình thường thì không bao giờ gặp, vì [pipeline bù luôn chọn đúng version của tối hôm đó](daily-pipeline.md#chạy-bù-backfill).

## Vì sao điểm thôi thì chưa đủ

Điểm đến quá muộn. Model hỏng hôm nay thì 5 phiên nữa mới có điểm đầu tiên, và vài tháng sau điểm mới đủ tin. Trong thời gian đó phải canh thứ có ngay mỗi ngày: dữ liệu đầu vào. Đó là [drift](drift.md).

Code: [scoring.py](../../src/stock_prediction/scoring.py). Hai bảng kết quả, `outcomes` và `scores`, nằm trong [online store](online-store.md).
