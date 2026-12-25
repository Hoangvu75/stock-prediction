# Pipeline hằng ngày

19:00 mỗi ngày từ thứ Hai đến thứ Sáu, cluster tự chạy những lệnh bạn vẫn gõ ở Phase 1:

| Bước | Lệnh tương ứng | Làm gì |
|---|---|---|
| `trading-day` | không có | Hỏi DNSE hôm nay sàn có mở cửa không. Không mở thì dừng, và đó là một lần chạy thành công |
| `ingest` | `ingest` | Tải lại toàn bộ giá từ 2016 đến hôm nay |
| `validate` | `validate` | Kiểm tra giá |
| `features` | `features` | Tính feature |
| `predict` | `predict` | Lấy `champion` từ MLflow, dự đoán lợi suất 5 phiên tới |
| `publish` | không có | Cất giá, feature và dự đoán lên R2 |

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
| DNSE, MLflow hoặc R2 không trả lời | Thử lại vài lần | Mạng thường tự hết lỗi |
| Giá hôm nay chưa đủ | Chờ 10 phút, thử lại | Giá sẽ về |
| `validate` thấy giá sai | Dừng ngay, không dự đoán | Thử lại vẫn là dữ liệu đó. Thà không có dự đoán còn hơn có dự đoán sai |

Khi dừng hẳn, cảnh báo `PipelineFailed` hiện trên Grafana cho đến khi có một lần chạy thành công. Cách xem và chạy lại: [mục 8 của sổ tay](commands.md#8-pipeline-hằng-ngày).

## Nếu máy tắt lúc 19:00

Bật máy trước 23:30 thì pipeline tự chạy bù trong tối đó. Sau đó thì ngày ấy bị bỏ lỡ, cho đến khi có phần chạy bù (phần 6 của Phase 3).

Khai báo của pipeline: [apps/pipeline/daily.yaml](https://github.com/Hoangvu75/stock-prediction-gitops/blob/main/apps/pipeline/daily.yaml).
