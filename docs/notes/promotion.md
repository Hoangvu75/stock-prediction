# Đưa model lên production bằng Git

Trước phần này có hai nơi cùng nói "model nào đang được dùng":

| Nơi | Ai đọc |
|---|---|
| `champion` trên MLflow | Pipeline hằng ngày |
| Số version trong Git | Model server |

Đổi một bên mà quên bên kia thì pipeline và API đoán bằng hai model khác nhau, và không có lỗi nào báo.

Giờ chỉ còn Git. Bạn sửa một con số rồi merge, phần còn lại tự đi theo.

## Hai câu hỏi khác nhau

Version mới phải qua hai lần kiểm tra:

| | Gate | Staging |
|---|---|---|
| Câu hỏi | Model **đoán có đủ tốt** không? | Model **chạy thật có đúng** không? |
| Kiểm tra trên | File model, ngay trong pipeline | Một server giống hệt production |
| Bắt được | Model học từ đáp án sai, model kém hơn bản cũ | Server không tải được model, khác thư viện, thiếu feature, chạy nhầm version |
| Không bắt được | Lỗi lúc phục vụ | Model đoán kém |
| Kết quả ghi ở | Tag `gate` | Tag `staging` |

Một model đoán giỏi vẫn có thể hỏng khi phục vụ, và một server chạy hoàn hảo vẫn có thể phục vụ một model dở. Vì vậy cần cả hai.

## Staging kiểm tra bằng cách nào

Kiểm tra server có trả về `200` là chưa đủ. [Bài 12](commands.md#tự-thực-hành) đã cho thấy model vẫn trả `200` khi con số sai. Phải kiểm tra **chính con số đó**.

Lệnh `smoke-test` làm như sau:

1. Chờ đến khi server trả lời bằng version mới.
2. Lấy feature của phiên mới nhất trên R2, đủ 30 mã.
3. Với từng mã, làm hai cách: hỏi server, và tự nạp model ra tính.
4. So hai con số. Phải **trùng tuyệt đối**, lệch ở chữ số thứ mười cũng là trượt.

Khi đạt, log ghi `30 symbols are the same`. Đã thử cho nó một phiên có feature bị đổi tên, nó trượt và ghi rõ lý do:

```
ACB: the server refused the features: 422 {"detail":"instance 0: missing ret_60; unknown return_60"}
```

Vì sao không cho lệch một chút? Cùng model, cùng feature, cùng thư viện thì phép tính giống hệt nhau, nên kết quả phải giống hệt nhau. Lệch rất nhỏ nghĩa là có một thứ đã khác mà ta chưa biết là gì, và ở mã khác hoặc ngày khác nó có thể lệch lớn.

## Đường đi của một version

| Bước | Ai làm | Việc gì |
|---|---|---|
| 1 | Bạn | Merge pull request đổi số trong `staging.yaml` |
| 2 | `smoke-test` | So server với model, ghi tag `staging` |
| 3 | Bạn | Merge pull request đổi số trong `prod.yaml` |
| 4 | `check-staging` | Version chưa đạt cả `gate` lẫn `staging` thì dừng, production không đổi gì |
| 5 | KServe | Bật bản mới, chờ nó trả lời được rồi mới tắt bản cũ |
| 6 | `promote` | Chờ production trả lời bằng version mới, rồi mới chuyển `champion` sang |

Hai file đó nằm ở `apps/model/environments/` trong repo gitops.

**Mỗi tuần thì chỉ cần merge một lần.** Pipeline hằng tuần mở một pull request đổi cả hai file ([cách đọc nó](weekly-pipeline.md#đọc-pull-request)). Bước 4 vẫn chặn cho đến khi staging đạt rồi mới cho đi tiếp, nên gộp lại vẫn an toàn như làm hai lần. Nếu staging trượt, production giữ bản cũ, và bạn revert pull request đó.

**Image mới cũng đi đường này.** Model không đổi nhưng code hoặc thư viện đổi thì kết quả vẫn có thể sai. Khi `smoke-test` đạt, nó ghi thêm "image này đã đạt". `check-staging` chỉ cho production dùng image đã đạt.

**`champion` giờ là nhãn tự động.** Nó chuyển ở bước cuối cùng, sau khi production đã thật sự chạy version mới. Nếu chuyển trước mà server không bật lên được, pipeline tối nay sẽ đoán bằng một model mà API không hề chạy.

Vì vậy gõ `promote` bằng tay sẽ bị từ chối, và lệnh chỉ cho bạn file cần sửa.

Nhưng trên trang MLflow thì ai cũng đổi được nhãn đó, và chuyện này đã xảy ra ([sự cố 2](incidents.md#2-bản-tin-và-app-nói-ngược-nhau)). Nên trước khi đoán, pipeline hằng ngày so `champion` với số trong `prod.yaml`. Khác nhau thì nó dừng lại và không ghi gì.

## Quay về bản cũ

Revert pull request vừa merge. Bản cũ đã có sẵn cả hai tag, nên không phải kiểm tra lại từ đầu.

Lịch sử Git của `prod.yaml` cũng là nhật ký: ngày nào production chạy version nào, ai duyệt, vì sao.

## Staging không trả lời được gì

- **Model có đoán đúng tương lai không.** Chưa ai biết, phải chờ 5 phiên. Phase 5 đo việc này.
- **Có chịu nổi lượt gọi thật không.** `smoke-test` chỉ hỏi 30 câu, lần lượt. Muốn biết thì cho model mới nhận 10% lượt gọi thật trước: [canary.md](canary.md).

Tự thử: [bài 13 của sổ tay](commands.md#tự-thực-hành).

Code: [rollout.py](../../src/stock_prediction/rollout.py).
