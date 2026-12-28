# Cái gì chết thì sao?

Ngày 2026-12-28, xóa từng pod thật trên cluster trong lúc gọi API 10 câu mỗi giây, rồi đếm mọi câu trả lời. Trang này để tra khi có sự cố, không cần học thuộc.

| Cái gì chết | API dự đoán | Thứ khác bị ảnh hưởng | Trở lại sau |
|---|---|---|---|
| Một pod API hoặc một pod model | Đủ mọi câu, pod còn lại trả lời | Không | 5 đến 12 giây |
| Database `online-store-1` | Đủ mọi câu, lấy feature từ bộ nhớ | Câu trả lời không vào `prediction_log`. Cảnh báo [ApiWithoutDatabase](alerts.md#apiwithoutdatabase) kêu | 13 giây |
| MLflow hoặc database của nó | Đủ | Pipeline chờ rồi thử lại. Pod model mới không bật được, vì không tải được model | 14 giây |
| Kyverno | Đủ | Pod mới của project không bật được | 24 giây |
| KServe, Vault, Argo CD, Argo Workflows, DNS, monitoring | Đủ | Chỉ chính nó, trong lúc nó bật lại | 3 đến 33 giây |
| **Gateway `cilium-envoy`** | **Mất khoảng 1 giây**, mọi địa chỉ `*.localhost` cùng mất | Các trang web | 9 giây |
| Cả máy | Mất hết | Mọi thứ. Bật Docker lên thì cluster tự chạy lại | Vài phút |

Gateway là chỗ duy nhất còn làm mất câu trả lời, vì cluster chỉ có một máy. Có từ hai máy trở lên thì mỗi máy một gateway.

## Vì sao API trả lời được khi không có database?

API luôn giữ trong bộ nhớ feature của **cả phiên mới nhất**. Database không trả lời thì nó dùng bản đó.

Câu trả lời vẫn đúng, vì feature của một phiên chỉ được tính một lần mỗi tối. Với dữ liệu đổi từng giây, như số dư tài khoản, thì không được làm vậy.

## Pipeline đang chạy mà mất MLflow và database

Thử bằng `daily` thật: xóa MLflow và database của nó lúc bước `predict` bắt đầu, rồi xóa `online-store-1` lúc `materialize` bắt đầu. `predict` chờ được. `materialize` hỏng một lần rồi tự chạy lại. Cả lần chạy đạt, và bảng dự đoán giữ nguyên từng số.

## Đông người hỏi

`load/predictions.js` gọi 50 câu mỗi giây trong một phút rưỡi:

```sh
docker run --rm -i --network host grafana/k6:2.4.0 run - < load/predictions.js
```

| | Bình thường | Xóa database giữa chừng |
|---|---|---|
| Câu trả lời đúng | 4074 trên 4074 | 4048 trên 4048 |
| 95% số câu xong trong | 0,21 giây | 0,02 giây |

Số pod model tự tăng từ 2 lên 4 khi đông, và cột đầu chậm hơn vì đúng lúc đó hai pod mới đang bật.

Phép thử này đã tìm ra hai lỗi mà test không thấy:

- **Mỗi câu đều chờ database 2 giây** trước khi dùng bộ nhớ, nên hàng đợi dài tới 3,7 giây một câu. Giờ cứ 5 giây chỉ một câu thử lại database, các câu khác dùng bộ nhớ ngay.
- **Lỗi 503 lẻ tẻ**, thỉnh thoảng một câu gọi thẳng vào model: server đóng kết nối rảnh sau 5 giây, đúng lúc gateway gửi câu hỏi vào. Giờ server giữ kết nối lâu hơn gateway.

## Tự thử

```sh
kubectl -n prod delete pod -l app.kubernetes.io/name=prediction-api --wait=false   # cả hai pod: pod cũ còn trả lời 5 giây, đủ cho pod mới bật
kubectl -n prod delete pod online-store-1 --wait=false                             # API vẫn trả lời, vài câu đầu chậm 2 giây
curl http://api.localhost/predictions/BSR
```
