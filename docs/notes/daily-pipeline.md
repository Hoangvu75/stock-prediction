# Pipeline hằng ngày

19:00 mỗi ngày từ thứ Hai đến thứ Sáu, cluster tự chạy những lệnh bạn vẫn gõ ở Phase 1:

| Bước | Lệnh tương ứng | Làm gì |
|---|---|---|
| `trading-day` | không có | Hỏi DNSE hôm nay sàn có mở cửa không, và phiên kế tiếp là ngày nào. Hôm nay không mở thì dừng, và đó là một lần chạy thành công |
| `ingest` | `ingest` | Tải lại toàn bộ giá từ 2016 đến hôm nay |
| `validate` | `validate` | Kiểm tra giá |
| `features` | `features` | Tính feature |
| `predict` | `predict` | Lấy `champion` từ MLflow, dự đoán lợi suất 5 phiên tới |
| `publish` | không có | Cất giá, feature và dự đoán lên R2 |
| `materialize` | `materialize` | Chép feature và dự đoán từ R2 sang PostgreSQL, để tra một mã thật nhanh. Vì sao cần: [online-store.md](online-store.md). Ghi luôn phiên kế tiếp, để biết khi nào feature [hết hạn](alerts.md#featurestooold) |
| `published`, `backfill`, `publish-backfill`, `materialize-backfill` | `backfill` | Tìm các phiên trước đây chưa có dự đoán, dự đoán bù, cất lên R2 rồi chép sang PostgreSQL |
| `score` | `score` | So các dự đoán cũ với giá thật, khi đã đủ 5 phiên: [scoring.md](scoring.md) |
| `save-answers`, `check-answers` | `save-answers`, `check-answers` | Chép những gì API đã trả lời sang R2, và tính lại từng câu để so: [skew.md](skew.md) |
| `check-drift` | `check-drift` | So feature của phiên với data mà model đã học: [drift.md](drift.md) |
| `draw-drift` | không có | Vẽ hai bên thành báo cáo trên <http://evidently.localhost> |

Pipeline này **không train**. Nó dùng `champion` có sẵn. Train là việc của luồng hằng tuần.

Ở local, dữ liệu nằm lại trên máy bạn sau mỗi lệnh. Trong cluster, thư mục làm việc bị xóa khi chạy xong, nên phải có thêm bước `publish`.

## Bốn điều khác với khi tự gõ lệnh

Khi bạn tự gõ, bạn nhìn thấy điều bất thường và dừng lại. Khi máy tự chạy lúc không ai nhìn, mỗi điều đó phải thành một quy tắc.

### 1. Phải biết hôm nay có giao dịch không

Ngày lễ, DNSE vẫn trả lời bình thường, nhưng giá mới nhất là của phiên trước đó. Nếu không kiểm tra, pipeline sẽ dự đoán lại y như hôm trước và coi đó là dự đoán của hôm nay. Không có lỗi nào hiện ra.

### 2. Giá có thể về muộn

Nếu giá hôm nay chưa về, mọi bước sau vẫn chạy được, nhưng với dữ liệu của hôm qua. Vì vậy `ingest` đòi đủ giá hôm nay của **mọi mã**. Thiếu thì chờ 10 phút rồi thử lại, tối đa một tiếng rưỡi, sau đó báo lỗi.

Cả hai điều này là lỗi đặc trưng của ML: **chương trình không hỏng, chỉ có kết quả sai**. Với một API, dữ liệu sai thường gây ra lỗi 500. Với model, dữ liệu cũ vẫn cho ra một con số trông hợp lý.

### 3. Phải tải lại toàn bộ lịch sử, không chỉ nối thêm ngày mới

Ví dụ có thật, tối 25/12/2026. Tải giá SAB hai lần, cách nhau bốn tiếng:

| Giá đóng cửa của SAB | Tải lúc 18:17 | Tải lúc 22:16 |
|---|---|---|
| 24/12/2026 | 44.300 | 41.270 |
| 25/12/2026 | 43.900 | 40.900 |

Không ai mua bán gì trong bốn tiếng đó. DNSE đã nhân **cả 2.509 phiên** của SAB, từ năm 2016, với khoảng 0,93. Lý do: Sabeco chia cổ tức [3.000 đồng mỗi cổ phiếu](https://www.dnse.com.vn/senses/tin-tuc/sabeco-chot-ngay-chia-co-tuc-tien-mat-len-toi-gan-3848-ty-dong-35301492), và từ phiên 28/12 người mua không còn được nhận khoản này.

Đến ngày đó, giá tham chiếu của cổ phiếu giảm đúng bằng số tiền được chia. Người giữ cổ phiếu không mất gì, vì họ nhận được tiền. Nguồn giá hạ cả lịch sử xuống để biểu đồ không có một cú sập giả.

Nếu chỉ nối thêm ngày mới: thứ Sáu là 43.900 theo thang cũ, thứ Hai là khoảng 40.900 theo thang mới. Model thấy SAB **rơi 6,8% trong một ngày**, và `validate` cũng không chặn được, vì HOSE cho phép giảm đến 7%.

### 4. Chạy lại không được làm hỏng gì

Mỗi phiên có một thư mục riêng, tên file luôn giống nhau:

```
stock-prediction-daily/
  2026-12-25/
    prices.parquet         giá đã kiểm tra, như model thấy tối hôm đó
    features.parquet       feature model nhận vào
    predictions.parquet    dự đoán, và version của model đã dự đoán
```

Chạy lại phiên 25/12 thì ghi đè đúng ba file đó, không tạo thêm bản thứ hai. Vì vậy khi nghi ngờ, bạn cứ chạy lại.

Lưu cả giá và feature, không chỉ dự đoán, vì hai lý do:

- Một dự đoán trông lạ thì mở feature của đúng tối hôm đó ra xem. Tính lại sau này có thể ra số khác, như SAB ở trên.
- Phase 5 so dữ liệu mới với dữ liệu lúc train để biết thị trường đã đổi khác chưa.

## Khi nào thử lại, khi nào dừng

| Lỗi | Pipeline làm gì | Vì sao |
|---|---|---|
| DNSE, MLflow, R2 hoặc PostgreSQL không trả lời | Thử lại vài lần | Mạng thường tự hết lỗi |
| Giá hôm nay chưa đủ | Chờ 10 phút, thử lại | Giá sẽ về |
| `validate` thấy giá sai | Dừng ngay, không dự đoán | Thử lại vẫn là dữ liệu đó. Thà không có dự đoán còn hơn có dự đoán sai |

Khi dừng hẳn, cảnh báo `PipelineFailed` hiện trên Grafana cho đến khi có một lần chạy thành công. Cách xem và chạy lại: [mục 8 của sổ tay](commands.md#8-pipeline-hằng-ngày).

## Nếu máy tắt lúc 19:00

Bật máy trước 23:30 thì pipeline vẫn chạy trong tối đó. Muộn hơn thì phiên ấy bị bỏ lỡ, Grafana hiện cảnh báo `PipelineDidNotRun` rồi [`FeaturesTooOld`](alerts.md#featurestooold), và lần chạy kế tiếp sẽ tự bù. Bạn không phải làm gì.

## Chạy bù (backfill)

Backfill là làm lại cho những ngày đã qua phần việc mà pipeline đã bỏ lỡ.

**Thiếu 100 phiên cũng chỉ cần một lần chạy.** Mỗi lần `ingest` tải toàn bộ lịch sử, nên giá và feature của những ngày thiếu đã có sẵn trong lần tải mới nhất. Feature của một phiên chỉ dùng giá từ phiên đó trở về trước, nên tính hôm nay hay tính đúng tối hôm đó đều ra như nhau, trừ phần làm tròn khi có mã chia cổ tức. Chỉ có dự đoán là phải làm riêng cho từng phiên.

**Dự đoán cho ngày đã qua thì để làm gì?** Không phải để mua bán, mà để chấm điểm model. Năm phiên sau mỗi dự đoán, ta biết giá thật và so được. Phase 5 làm việc này mỗi ngày. Thiếu vài phiên thì điểm của những tuần đó tính trên ít dữ liệu hơn.

### Phải dùng model của tối hôm đó

Ví dụ: máy tắt cả tuần 21–25/12. Sáng thứ Bảy 26/12 bạn bật máy, train model mới và cho nó làm `champion`. Bây giờ cần bù phiên 21/12. Dùng model nào?

- Đáp án của phiên 21/12 là giá thay đổi bao nhiêu từ 21/12 đến 28/12.
- Model mới đã học đáp án của phiên 18/12, tức là giá thay đổi bao nhiêu từ 18/12 đến **25/12**.
- Vậy model mới đã thấy giá các ngày 21 đến 25/12, gần hết quãng thời gian mà nó phải đoán.

Đây là leakage, giống việc cho học sinh thi lại một đề đã xem gần hết đáp án. Điểm của phiên bù sẽ đẹp hơn khả năng thật, và không có lỗi nào hiện ra.

Vì vậy `backfill` dùng version đang là `champion` lúc 19:00 của đúng phiên đó, chứ không phải `champion` hôm nay. MLflow không lưu lịch sử của `champion`, nên mỗi lần `promote`, thời điểm được ghi vào tag `champion_since` của version. Nếu tối hôm đó chưa có `champion` nào, `backfill` từ chối.

Đã kiểm tra trên một cluster thử: thiếu bốn phiên, giữa chừng có đổi `champion`. Dự đoán bù giống hệt dự đoán tính từ dữ liệu bị cắt tại đúng từng phiên.

Khai báo của pipeline: [apps/pipeline/daily.yaml](https://github.com/Hoangvu75/stock-prediction-gitops/blob/main/apps/pipeline/daily.yaml).
