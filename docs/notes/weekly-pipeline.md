# Pipeline hằng tuần

9:00 sáng thứ Bảy, cluster train một model mới. Nó làm đúng những gì bạn vẫn gõ khi có giá mới và muốn ra model mới:

| Bước | Lệnh bạn từng gõ | Làm gì |
|---|---|---|
| `checkout` | `git pull` | Lấy code của project |
| `ingest` | `ingest` | Tải giá |
| `prepare` | `dvc add`, `dvc repro` | Kiểm tra giá, tính feature, chấm điểm, mua bán thử |
| `snapshot` | `git commit`, `dvc push`, `git push` | Cất đúng bộ dữ liệu này lại |
| `train` | `train` | Ra một version mới trên MLflow |
| `gate` | `gate` | Kiểm tra version đó |

Không có bước `promote`. Pipeline chỉ đưa ra **ứng viên**. Cho nó làm `champion` hay không là việc của bạn.

## Vì sao phải train lại, khi điểm không tăng?

Model không tự học thêm. `champion` học đến ngày nào thì kiến thức dừng ở ngày đó, còn thị trường thì đi tiếp. Train lại là cho cùng một học trò học thêm những tuần vừa qua.

Đừng chờ `rank_ic` tăng lên. Điểm chấm cho cách học, trên cùng đề thi 2022–2025 ([vì sao](evaluation.md#chấm-công-thức-nhưng-dùng-model-đã-học-hết)), mà cách học thì không đổi. Điều đổi là model biết thêm những gì.

**Vì sao mỗi tuần, không phải mỗi ngày?** Đáp án của một phiên chỉ có sau 5 phiên, và mỗi ngày chỉ thêm khoảng 30 dòng vào hơn 78.000 dòng đã có. Train mỗi ngày tốn công hơn mà model gần như không khác. Dự đoán thì ngược lại: phải làm mỗi ngày, vì giá hôm nay là đầu vào.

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
- MLflow ghi commit D vào model. Vì vậy cách tìm nguồn gốc ở [mục 7 của sổ tay](commands.md#7-model-này-từ-đâu-ra) vẫn đúng, không cần biết model do bạn hay do cluster train.
- Dữ liệu được đẩy lên R2 **trước**, tag được đẩy lên GitHub **sau**. Làm ngược lại mà hỏng giữa chừng thì sẽ có một tag trỏ tới dữ liệu không tồn tại.
- Cùng code và cùng dữ liệu thì luôn ra cùng một commit. Chạy lại bao nhiêu lần cũng không sinh thêm tag thừa.

Pipeline hằng ngày cũng cất dữ liệu, nhưng cho mục đích khác:

| | Hằng ngày | Hằng tuần |
|---|---|---|
| Trả lời câu hỏi | Tối hôm đó model đã thấy gì và đoán gì? | Model này học từ dữ liệu nào? |
| Cất ở đâu | Bucket `stock-prediction-daily`, mỗi phiên một thư mục | Bucket `stock-prediction-dvc`, tìm theo hash |
| Tìm bằng | Ngày | Commit hoặc tag |

## Đọc kết quả

| Bước đỏ | Nghĩa là |
|---|---|
| `gate` | Có version mới nhưng không đạt. `champion` cũ vẫn chạy, nên không gấp. Đọc dòng `FAIL` rồi tra bảng ở [mục 3 của sổ tay](commands.md#3-ra-model-mới) |
| Các bước khác | Không có version mới. Đọc log của bước đó, sửa rồi chạy lại |

Tất cả xanh thì có một ứng viên đang chờ bạn quyết định.

## Ví dụ: ứng viên đầu tiên

Lần chạy đầu tiên trên cluster, 26/12/2026, cho ra version 5. `champion` lúc đó là version 3.

| | Version 3 | Version 5 |
|---|---|---|
| Học đến | 18/12/2026 | 18/12/2026 |
| `rank_ic` | 0,0417 | 0,0398 |
| 5 mã đoán cao nhất | BSR, TCX, PLX, GVR, VJC | BSR, TCX, PLX, GVR, VJC |

- Điểm thấp hơn 0,0019 không có nghĩa là model kém hơn. Mức đó nằm trong phần nhiễu ở trên.
- Version 5 đoán mọi mã đều cao hơn khoảng 0,2 điểm phần trăm. Điều này không quan trọng, vì ta dùng model để **xếp hạng** các mã, và thứ tự gần như không đổi.
- Khác biệt thật nằm ở dữ liệu: version 5 học từ lịch sử giá SAB đã sửa, đúng loại giá mà pipeline hằng ngày sẽ đưa cho nó.

Khai báo của pipeline: [apps/pipeline/weekly.yaml](https://github.com/Hoangvu75/stock-prediction-gitops/blob/main/apps/pipeline/weekly.yaml). Bước `snapshot`: [scripts/snapshot.sh](../../scripts/snapshot.sh).
