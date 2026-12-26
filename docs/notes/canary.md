# Canary: cho model mới thử trên một phần lượt gọi

Canary là cho model mới trả lời **một phần nhỏ** lượt gọi thật, ví dụ 10%, còn model cũ trả lời phần còn lại. Ổn thì cho nó nhận hết. Có vấn đề thì rút nó ra, và chỉ 10% lượt gọi bị ảnh hưởng.

Tên gọi này đến từ thợ mỏ ngày xưa: họ mang theo một con chim hoàng yến (canary) xuống hầm, vì chim ngã trước khi người thấy khí độc.

## Đã có staging, sao còn cần canary

| | Staging | Canary |
|---|---|---|
| Ai hỏi | `smoke-test`, 30 câu biết trước | Người dùng thật |
| Khi model hỏng | Không ai bị ảnh hưởng | 10% lượt gọi bị ảnh hưởng |
| Bắt được | Server không chạy, con số sai | Lỗi chỉ lộ ra khi có nhiều lượt gọi, chậm hơn bản cũ, đoán khác hẳn bản cũ |

Hai bước này nối tiếp nhau: version chưa đạt ở staging thì không được làm canary.

## Bật canary

Trong `prod.yaml` của repo gitops, bỏ dấu `#` ở ba dòng cuối:

```yaml
version: 5        # trả lời 90%
canary:
  version: 7      # trả lời 10%
  traffic: 10
```

Merge xong, KServe bật thêm một pod cho version 7 và chia lượt gọi. Chia ngẫu nhiên theo từng lượt, nên **cùng một mã hỏi hai lần có thể nhận hai con số khác nhau**. `model_version` trong câu trả lời cho biết bản nào đã nói.

`champion` vẫn là version 5, nên pipeline hằng ngày không biết gì về canary.

## Đọc trang so sánh

<http://grafana.localhost/d/canary>, mỗi version một dòng:

| Cột | Nghĩa là gì | Khi nào đáng lo |
|---|---|---|
| **Calls**, **Share of calls** | Số lượt gọi và tỉ lệ. Là số ước lượng, có thể lệch vài phần trăm | Canary nhận 0 lượt: nó chưa chạy được |
| **Errors** | Tỉ lệ lượt gọi bị lỗi | Canary có lỗi mà bản cũ không có |
| **Median time** | Một nửa số lượt trả lời nhanh hơn mức này | Canary chậm hơn hẳn |
| **95 % faster than** | 95% số lượt nhanh hơn mức này, tức là nhìn vào nhóm chậm | Như trên |
| **Median prediction** | Một nửa số dự đoán thấp hơn mức này | Lệch hẳn khi đã có nhiều lượt gọi |
| **Predicts a rise** | Bao nhiêu phần dự đoán là tăng giá | Bản cũ 60%, canary 100%: có gì đó khác |

Chọn khoảng thời gian (góc trên bên phải) bắt đầu **sau** khi bật canary. Nếu không, tỉ lệ của nó trông nhỏ hơn thật.

**Phải đủ lượt gọi mới kết luận được.** Hai bản được hỏi về những mã khác nhau. Nếu canary mới trả lời 5 câu và tình cờ gặp toàn mã đang lên, `Median prediction` của nó sẽ cao, dù model không có gì lạ. Vài trăm lượt gọi thì sự tình cờ đó mới mất dần.

## Điều canary không trả lời được

**Bản nào đoán đúng hơn.** Muốn biết phải chờ 5 phiên để có giá thật. Vì vậy hai con số `Median prediction` khác nhau chưa phải là tin xấu, cũng chưa phải là tin tốt. Nó chỉ nói "hai model này nghĩ khác nhau, hãy xem vì sao".

Nhiều hệ thống khác biết đáp án ngay (người dùng có bấm vào gợi ý hay không), nên canary của họ so được cả độ chính xác. Dự án này thì không. Phase 5 chấm điểm từng version khi đáp án đã về.

## Kết thúc

Canary không tự kết thúc. Bạn đọc trang rồi mở thêm một pull request:

- **Lên 100%:** sửa `version` thành version của canary, và đặt lại dấu `#` cho ba dòng canary. `champion` chuyển theo.
- **Dừng:** đặt lại dấu `#`. Mọi lượt gọi quay về bản cũ.

## Rủi ro còn lại

Khi pod của canary chết, các lượt gọi chia cho nó bị lỗi cho tới khi pod chạy lại. Gateway không tự chuyển chúng sang bản cũ. API đỡ phần lớn bằng cách hỏi lại một lần: với canary 10%, lần hỏi lại gặp bản cũ 9 trên 10 lần. Đó cũng là lý do bắt đầu bằng 10% chứ không phải 50%.

Lỗi loại này **không** hiện ở cột **Errors**, vì pod đã chết thì không tự đếm được. Dấu hiệu là đường **Calls per second** của canary bị đứt.

Tự thử: [bài 14 của sổ tay](commands.md#tự-thực-hành).

Code: [serving.py](../../src/stock_prediction/serving.py) đếm lượt gọi của từng version.
