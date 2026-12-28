# Model card: bản mô tả đi kèm model

Trên MLflow, một version chỉ là một con số và vài điểm. Người chưa quen project mở ra thì không biết model này dùng vào việc gì, và **không được dùng vào việc gì**. **Model card** là một trang ngắn trả lời các câu đó. Nó giống tờ hướng dẫn trong hộp thuốc: thuốc trị bệnh gì, ai không được uống, tác dụng phụ là gì.

Mở <http://mlflow.localhost>, chọn `vn30-return-5d` rồi chọn một version: bản mô tả nằm ở phần **Description**.

## Trong đó có gì

| Phần | Trả lời câu hỏi | Ai viết |
|---|---|---|
| Use it to | Dùng vào việc gì? | Người |
| Do not use it to | Không được dùng vào việc gì, vì sao? | Người |
| It does not know | Model không biết những gì? | Người |
| Bảng số liệu | Học từ dữ liệu nào, điểm bao nhiêu, yếu nhất lúc nào, code nào tạo ra? | Lệnh `train` tự điền |

Phần do người viết nằm ở `config/model-card.md`, giống nhau cho mọi version. Số liệu thì mỗi version một khác, nên lấy thẳng từ lần train. Chép tay thì sớm muộn cũng quên sửa.

## Đọc nó như thế nào

Ba đồng nghiệp xin dùng version 8. Đọc card là trả lời được, không cần chạy lại gì:

| Họ muốn | Trả lời | Vì sao |
|---|---|---|
| Viết bản tin xếp hạng 30 mã VN30 mỗi tối | Được | Đúng việc nó được làm ra để làm |
| Tự động mua mã đứng đầu | Không | Lần kiểm tra trên năm 2026, làm vậy lỗ 15,2% một năm sau khi trừ phí. Giữ cả 30 mã chỉ lỗ 12,2% |
| Dự đoán một mã ngoài VN30 | Không | Model chỉ học các mã trong VN30. Nó vẫn trả ra một con số, nhưng chưa ai đo con số đó đúng tới đâu |

Dòng cuối là chỗ dễ nhầm nhất. Lý do không phải là "model còn kém", vì model giỏi hơn cũng vẫn không được dùng. **Dùng ngoài phạm vi đã học thì điểm số trong card không còn đúng nữa.**

## Viết phần "không được dùng" cho đúng

- Nói bằng con số đã đo, không nói chung chung kiểu "kết quả chỉ để tham khảo".
- Ghi cả điểm yếu, ví dụ nửa cuối 2024 model xếp hạng ngược (`rank_ic` −0,029).
- Ghi cả lý do điểm có thể đẹp hơn thật. Ở đây là danh sách VN30 trước tháng 2/2026 thiếu các mã đã rời rổ.

## Lệnh

`train` tự gắn card cho version mới. Sửa phần chữ xong muốn ghi lại cho một version cũ:

```sh
uv run stock-prediction card --version 8 --dry-run    # chỉ in ra xem
uv run stock-prediction card --version 8              # ghi vào MLflow, đè lên bản cũ
```

Chỗ nào ghi `unknown` là lần train đó chưa lưu số liệu ấy.
