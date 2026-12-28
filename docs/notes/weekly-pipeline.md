# Pipeline hằng tuần

9:00 sáng thứ Bảy, cluster train một model mới. Nó làm đúng những gì bạn vẫn gõ khi có giá mới và muốn ra model mới:

| Bước | Lệnh bạn từng gõ | Làm gì |
|---|---|---|
| `checkout` | `git pull` | Lấy code của project |
| `ingest` | `ingest` | Tải giá |
| `prepare` | `dvc add`, `dvc repro` | Kiểm tra giá, tính feature, chấm điểm, mua bán thử |
| `snapshot` | `git commit`, `dvc push`, `git push` | Cất đúng bộ dữ liệu này lại |
| `train` | `train` | Ra một version mới trên MLflow, kèm bản data nó đã học để sau này [so drift](drift.md) |
| `gate` | `gate` | Kiểm tra version đó |
| `propose` | sửa `staging.yaml` và `prod.yaml`, mở pull request | Mở pull request, viết sẵn phần so sánh với `champion` |

Pipeline chỉ **đề xuất**. Merge hay đóng pull request đó là việc của bạn, và nó không tự merge được.

## Vì sao phải train lại, khi điểm không tăng?

Model không tự học thêm. `champion` học đến ngày nào thì kiến thức dừng ở ngày đó, còn thị trường thì đi tiếp. Train lại là cho cùng một học trò học thêm những tuần vừa qua.

Đừng chờ `rank_ic` tăng lên. Điểm chấm cho cách học, trên cùng đề thi 2022–2025 ([vì sao](evaluation.md#chấm-công-thức-nhưng-dùng-model-đã-học-hết)), mà cách học thì không đổi. Điều đổi là model biết thêm những gì.

**Vì sao mỗi tuần, không phải mỗi ngày?** Đáp án của một phiên chỉ có sau 5 phiên, và mỗi ngày chỉ thêm khoảng 30 dòng vào hơn 78.000 dòng đã có. Train mỗi ngày tốn công hơn mà model gần như không khác. Dự đoán thì ngược lại: phải làm mỗi ngày, vì giá hôm nay là đầu vào.

## Bao lâu thì model cũ đi?

Thị trường đổi dần, nên về lý thuyết model để càng lâu càng đoán kém. Nhanh hay chậm thì mỗi bài toán một khác: model chống gian lận có thể kém đi sau vài tuần, model đọc chữ viết tay dùng được nhiều năm. Phải đo trên chính model của mình.

Cách đo: train một model cho mỗi tối của 2018–2025, khoảng 2000 model, mỗi cái chỉ biết những gì đã biết tối đó. Rồi cho model mới và model cũ đoán cùng những phiên của 2022–2025:

| Model | `rank_ic` |
|---|---|
| Vừa train tối đó | 0,036 |
| Cũ 1 tuần | 0,035 |
| Cũ 3 tháng | 0,044 |
| Cũ 1 năm | 0,043 |

Model cũ một năm không kém hơn. Nó nhỉnh hơn một chút, nhưng chênh lệch cỡ này là nhiễu, không có nghĩa là càng cũ càng tốt. Sau những đợt thị trường biến động mạnh cũng vậy: trong 5 lần cảnh báo [`MarketChanged`](alerts.md#marketchanged) sẽ kêu trước 2026, model đã học các phiên lạ tốt hơn 2 lần và kém hơn 3 lần.

Vì vậy project này **không** tự train khi có drift. Vậy sao vẫn train mỗi tuần? Vì nó rẻ, vài phút một lần, và giữ cho cả dây chuyền luôn chạy được. Đến ngày thật sự cần model mới, ta biết chắc là train được.

## Khi nào train ngay, không chờ thứ Bảy?

| Tình huống | Làm gì trước | Train ngay? |
|---|---|---|
| Model đang chạy đã lỡ học một feature sai | Quay về version cũ, sửa code | **Có**, sau khi sửa |
| Cố ý thêm feature hoặc đổi cách tính | Đưa image có code mới lên | **Có**, model cũ không hiểu feature mới |
| Version mới tệ | [Quay về version cũ](commands.md#4-model-mới-tệ-quay-về-bản-cũ), nửa phút | Không |
| Feature tối nay sai, model vẫn tốt | [Sửa nguồn, chạy lại `daily`](alerts.md#featureoutofrange) | Không |
| Thị trường đổi | Tin dự đoán ít hơn | Không gấp, để thứ Bảy |

Lệnh: [mục 9 của sổ tay](commands.md#9-duyệt-model-mới-mỗi-tuần).

## Vì sao điểm vẫn nhúc nhích một chút?

Ví dụ có thật: cùng một cách học, `rank_ic` là 0,0417 với giá tải chiều 25/12/2026, và 0,0398 với giá tải tối hôm đó.

Thứ duy nhất khác đi là [lịch sử giá SAB bị nhân với khoảng 0,93](daily-pipeline.md#3-phải-tải-lại-toàn-bộ-lịch-sử-không-chỉ-nối-thêm-ngày-mới) vì chia cổ tức. Mức tăng giảm mỗi ngày của SAB gần như y nguyên, chỉ lệch ở phần làm tròn. Nhưng LightGBM học bằng những câu hỏi kiểu "hôm qua tăng hơn 1,2% không?". Một dòng đang ở sát ngưỡng, lệch một chút là rơi sang nhánh khác, và cả cây phía sau khác theo.

Vì vậy đừng đọc `rank_ic` đến chữ số thứ ba. Thử 120 lần cho một đến ba mã chia cổ tức ngẫu nhiên, điểm dao động từ 0,037 đến 0,048 mà không model nào thật sự giỏi hay kém hơn. Gate cho phép thấp hơn `champion` 0,005 là để chừa chỗ cho phần nhiễu này. Thỉnh thoảng nó vẫn chặn nhầm, khoảng 2 lần trong 100, và khi đó `champion` cũ chạy tiếp thêm một tuần.

## Model này học từ dữ liệu nào?

Một model sinh ra từ **code và dữ liệu**. Muốn dựng lại model thì phải giữ được cả hai.

Khi bạn tự train, một commit giữ cả hai: code, và hash của dữ liệu trong file `.dvc` với `dvc.lock`. Bước `snapshot` tạo ra một commit y như vậy.

```
main        A ── B ── C                       C: code mà image được build từ đó
                       \
                        D  ← tag data-20261225-1495ac9
                             D: code của C, cộng hash của dữ liệu tuần này
```

- Commit D **không nằm trên `main`**, chỉ có tag trỏ tới. Nếu nằm trên `main` thì mỗi tuần có thêm một commit chẳng ai cần đọc.
- MLflow ghi commit D vào model. Vì vậy cách tìm nguồn gốc ở [mục 7 của sổ tay](commands.md#7-model-này-là-gì-từ-đâu-ra) vẫn đúng, không cần biết model do bạn hay do cluster train.
- Dữ liệu được đẩy lên R2 **trước**, tag được đẩy lên GitHub **sau**. Làm ngược lại mà hỏng giữa chừng thì sẽ có một tag trỏ tới dữ liệu không tồn tại.
- Cùng code và cùng dữ liệu thì luôn ra cùng một commit. Chạy lại bao nhiêu lần cũng không sinh thêm tag thừa.

Pipeline hằng ngày cũng cất dữ liệu, nhưng cho mục đích khác:

| | Hằng ngày | Hằng tuần |
|---|---|---|
| Trả lời câu hỏi | Tối hôm đó model đã thấy gì và đoán gì? | Model này học từ dữ liệu nào? |
| Cất ở đâu | Bucket `stock-prediction-daily`, mỗi phiên một thư mục | Bucket `stock-prediction-dvc`, tìm theo hash |
| Tìm bằng | Ngày | Commit hoặc tag |

## Đọc pull request

Pull request nằm ở [repo gitops](https://github.com/Hoangvu75/stock-prediction-gitops/pulls), do `hoangvu75-model-pipeline` mở. Nội dung của nó trả lời bốn câu hỏi, theo thứ tự nên đọc:

**1. Is it better? Model mới có tốt hơn không?** Thường câu trả lời là "không biết", và như vậy là bình thường. Nó so `rank_ic` của hai bản. Lệch dưới 0,005 là [phần nhiễu ở trên](#vì-sao-điểm-vẫn-nhúc-nhích-một-chút), cao hơn hay thấp hơn đều không nói lên gì.

**2. Do they agree? Hai model có nghĩ giống nhau không?** Cho cả hai xếp hạng 30 mã của phiên mới nhất, rồi đo xem hai bảng xếp hạng giống nhau bao nhiêu. Ví dụ với 4 mã:

| | Hạng 1 | Hạng 2 | Hạng 3 | Hạng 4 | Mức giống |
|---|---|---|---|---|---|
| `champion` | BSR | TCX | GVR | FPT | |
| Model mới, trường hợp A | BSR | TCX | FPT | GVR | 0,8: gần giống |
| Model mới, trường hợp B | FPT | GVR | TCX | BSR | -1: ngược hoàn toàn |

1 là cùng một thứ tự, 0 là không liên quan. Bao nhiêu là bình thường? Lấy 59 cặp model trong quá khứ, bản sau học thêm đúng một tuần:

| Mức giống | Có hay gặp không | Nghĩa là |
|---|---|---|
| Từ 0,9 trở lên | 5 trên 6 tuần, thường là 0,98 | Bình thường |
| 0,8 đến 0,9 | Thỉnh thoảng | Vẫn bình thường |
| Dưới 0,8 | 1 trên 20 tuần | Nên tìm hiểu lý do trước khi merge |
| Dưới 0,5 | Chưa từng, thấp nhất là 0,61 | Gần như chắc chắn dữ liệu hoặc code có vấn đề, **kể cả khi điểm vẫn đẹp** |

Vì sao học thêm có một tuần mà thứ tự vẫn xê dịch? Model này đơn giản, nên có hôm nó đoán cùng một con số cho hơn chục mã. Những mã đó gần như ngang hàng, chỉ cần lệch rất nhỏ là đổi chỗ cho nhau.

**3. What changed? Cái gì đã đổi?** Model sinh ra từ code và dữ liệu, nên chỉ có hai khả năng:

- Chỉ có giá mới: kết quả của câu 1 và 2 phải gần như cũ.
- Có cả code: đọc danh sách file. `features.py`, `params.yaml`, `uv.lock` đổi thì model có thể khác thật. Những file chỉ phục vụ API hay pipeline thì không ảnh hưởng gì. Danh sách chỉ hiện 10 file, những file ngoài `src/` như `uv.lock` đứng trước. Bấm **See every change** để xem hết.

**4. Learned until. Nó học đến ngày nào?** Phải mới hơn `champion`, nếu không thì merge cũng chẳng được gì.

### Merge hay đóng?

| Bạn thấy | Làm gì |
|---|---|
| Học đến ngày mới hơn, xếp hạng gần giống, chỉ có giá mới | Merge. Đây là trường hợp của gần như mọi tuần |
| Dự đoán giống hệt `champion` | Đóng. Vẫn là model cũ, merge không đổi gì |
| Có đổi code hoặc feature, `rank_ic` cao hơn | Merge, hoặc cho nó thử [trên 10% lượt gọi](canary.md) trước |
| Mức giống dưới 0,8 mà bạn không biết vì sao | Khoan merge. Tìm lý do ở câu 3 trước |

Không quyết định ngay cũng không sao, bản cũ vẫn chạy. Tuần sau có version mới thì pull request cũ tự đóng.

**Vì sao không để nó tự merge khi mọi thứ đều đẹp?** Gate chỉ bắt được những lỗi ta đã nghĩ ra trước. Người đọc bắt được thứ chưa ai viết thành luật, ví dụ xếp hạng khác hẳn tuần trước. Khi một quyết định đã lặp lại nhiều lần mà lần nào cũng giống nhau, lúc đó mới nên viết nó thành luật.

## Đọc kết quả

| Bước đỏ | Nghĩa là |
|---|---|
| `gate` | Có version mới nhưng không đạt. `champion` cũ vẫn chạy, nên không gấp. Đọc dòng `FAIL` rồi tra bảng ở [mục 3 của sổ tay](commands.md#3-ra-model-mới) |
| `propose` | Có version mới và nó đạt, nhưng chưa mở được pull request. Chạy lại bước này không sinh ra pull request thứ hai |
| Các bước khác | Không có version mới. Đọc log của bước đó, sửa rồi chạy lại |

Tất cả xanh thì có một pull request đang chờ bạn quyết định.

## Ví dụ: ứng viên đầu tiên

Lần chạy đầu tiên trên cluster, 26/12/2026, cho ra version 5. `champion` lúc đó là version 3.

| | Version 3 | Version 5 |
|---|---|---|
| Học đến | 18/12/2026 | 18/12/2026 |
| `rank_ic` | 0,0417 | 0,0398 |
| 5 mã đoán cao nhất | BSR, TCX, GVR, VJC, SAB | BSR, TCX, GVR, VJC, VPL |

- Điểm thấp hơn 0,0019 không có nghĩa là model kém hơn. Mức đó nằm trong phần nhiễu ở trên.
- Version 5 đoán mọi mã đều cao hơn khoảng 0,2 điểm phần trăm. Điều này không quan trọng, vì ta dùng model để **xếp hạng** các mã, và thứ tự gần giống nhau: 0,91 trên 1.
- Khác biệt thật nằm ở dữ liệu: version 5 học từ lịch sử giá SAB đã sửa, đúng loại giá mà pipeline hằng ngày sẽ đưa cho nó.

Khai báo của pipeline: [apps/pipeline/weekly.yaml](https://github.com/Hoangvu75/stock-prediction-gitops/blob/main/apps/pipeline/weekly.yaml). Bước `snapshot`: [scripts/snapshot.sh](../../scripts/snapshot.sh).
