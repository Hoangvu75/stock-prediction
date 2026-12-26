# Model server

Trước đây model chỉ chạy mỗi tối một lần, rồi tắt. Giờ có thêm một bản **luôn chạy**: gửi feature vào, khoảng 6 mili giây sau nhận về dự đoán. Việc này gọi là **serving**, và chương trình làm việc đó gọi là **model server**.

| | Pipeline hằng ngày | Model server |
|---|---|---|
| Chạy khi nào | 19:00 các ngày giao dịch | Luôn chạy, chờ người gọi |
| Đầu vào | Cả bảng feature của phiên đó | Feature gửi kèm trong mỗi lượt gọi |
| Kết quả | File trên R2 | Trả lời ngay qua HTTP |
| Tên thường gặp | *Batch prediction* | *Online prediction* |

Hai cách không thay thế nhau. Với giá theo ngày, batch là đủ dùng. Ta làm thêm online vì phần lớn hệ thống ML ở công ty cần nó, ví dụ chấm gian lận ngay lúc quẹt thẻ.

## Một lượt gọi trông thế nào

Gửi đi:

```json
{"instances": [{"ret_1": 0.0134, "ret_5": -0.1409, "rsi_14": 23.78, "...": "đủ 18 feature"}]}
```

Nhận về:

```json
{"predictions": [0.0471], "model_version": 5}
```

Tức là: model version 5 đoán mã này (BSR, phiên 25/12/2026) tăng 4,71% sau 5 phiên. `instances` là một danh sách, nên gửi được nhiều mã cùng lúc.

`model_version` luôn đi kèm. Khi hai version cùng chạy (canary, phần 5), đây là cách biết con số nào do model nào nói.

## Lỗi đặc trưng: training/serving skew

Skew là khi lúc train và lúc phục vụ làm khác nhau một chút. Model không báo lỗi, vẫn trả về một con số trông hợp lý, chỉ là số sai. Ba nguồn gây skew hay gặp:

| Khác nhau ở đâu | Ví dụ | Ta chặn bằng cách nào |
|---|---|---|
| Phiên bản thư viện | Runtime có sẵn của KServe dùng LightGBM 4.6, ta train bằng 4.7 | Phục vụ bằng chính image đã train |
| Feature gửi vào | Đủ 18 feature nhưng sai thứ tự, hoặc `ret_60` bị để trống. LightGBM vẫn đoán | Đọc theo tên chứ không theo thứ tự. Thiếu, thừa, trống hoặc sai kiểu thì trả lỗi 422, ghi rõ tên feature |
| Cách tính feature | Lúc train tính trung bình 20 phiên, API tính 20 ngày lịch | Một package tính feature dùng cho mọi nơi |

LightGBM chỉ đếm **số cột**, không đọc tên cột. Thử với BSR, đưa thẳng vào LightGBM:

| Đưa vào | LightGBM trả về |
|---|---|
| Đúng 18 feature | +4,71% |
| Đủ 18, nhưng đảo ngược thứ tự | **+4,09%**, không báo lỗi |
| Đủ 18, nhưng `ret_60` để trống (NaN) | **+2,73%**, không báo lỗi |
| Bỏ hẳn cột `ret_60`, còn 17 | Báo lỗi vì thiếu cột |

Đã kiểm tra: dự đoán qua server trùng tuyệt đối với dự đoán của `predict`.

Server chỉ biết đầu vào có **đúng tên và đúng kiểu** hay không, không biết nó có **vô lý** hay không. Gửi `rsi_14 = 5000` (RSI chỉ từ 0 đến 100) thì nó vẫn đoán, ra +4,73%, nhìn không thấy gì lạ. Chặn giá trị vô lý là việc của bước `validate` và `features`, nơi dữ liệu được tạo ra.

## Từ số version đến một model đang chạy

Trong repo gitops, file `apps/serving/model.yaml` có một dòng:

```yaml
storageUri: "mlflow://vn30-return-5d/5"
```

KServe đọc dòng đó và làm phần còn lại:

1. Lấy version 5 từ MLflow. Nếu version chưa qua gate thì dừng ở đây.
2. Khởi động server với model đó.
3. Khi server trả lời được, chuyển lượt gọi sang nó rồi mới tắt bản cũ.

Đã thử cả hai tình huống, với lượt gọi liên tục:

- Đổi sang version tốt: không lượt gọi nào bị lỗi.
- Chọn nhầm version không qua gate: bản cũ vẫn phục vụ bình thường, bản mới không bao giờ được dùng.

Hiện tại `promote` và file này **chưa liên quan đến nhau**: pipeline hằng ngày dùng `champion` trên MLflow, còn server dùng version trong Git. Phần 4 sẽ gộp lại, để Git là nơi duy nhất quyết định.

## Ai gọi server này

Không người dùng nào tự gửi đủ 18 feature. Họ chỉ muốn gửi chữ "BSR". Vì vậy phía trước có một API nhận mã cổ phiếu, tự lấy feature từ [online store](online-store.md) rồi gọi server này: [prediction-api.md](prediction-api.md).
