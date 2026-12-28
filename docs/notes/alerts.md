# Khi nào máy phải gọi bạn?

Trang <http://grafana.localhost/d/model> có đủ các con số, nhưng phải có người mở ra xem. **Cảnh báo** là một câu hỏi mà máy tự hỏi thay bạn, vài chục giây một lần, và chỉ lên tiếng khi câu trả lời là xấu.

Với một API bình thường, câu hỏi quan trọng nhất là *có lỗi 500 không?* Với model thì chưa đủ. Pipeline chết ba ngày, API vẫn trả `200` cho mọi câu hỏi, chỉ là bằng feature của ba ngày trước. Vì vậy phần lớn cảnh báo ở đây hỏi về **dữ liệu**, không hỏi về server.

## Ba câu phải trả lời trước khi đặt một cảnh báo

**1. Khi nó kêu, tôi sẽ làm gì?** Không có việc gì để làm thì đó là một biểu đồ, không phải cảnh báo. Ví dụ `rank_ic` của 20 phiên bị âm: model vẫn tốt mà điều đó xảy ra tới 37% số lần, và việc cần làm là chờ thêm. Nên nó chỉ nằm trên trang Model.

**2. Nó kêu nhầm bao nhiêu lần?** Cảnh báo kêu nhầm mỗi tuần thì sau một tháng không ai đọc nữa. Cách biết là thử nó trên quá khứ trước khi bật.

**3. Nếu chính phép đo bị mất thì sao?** Không có số liệu thì câu hỏi không có câu trả lời, và cảnh báo im lặng, trông y như mọi thứ đều ổn. Phải có một cảnh báo riêng cho việc này: [ModelNotMeasured](#modelnotmeasured).

## Một phép đo, hai cảnh báo ngược nhau

Drift chỉ có một con số: feature tối nay dùng hết bao nhiêu phần giới hạn. Nhưng [nguyên nhân có hai loại](drift.md#drift-thật-hay-là-lỗi), và cách xử lý ngược nhau. Gộp thành một cảnh báo "có drift" thì người nhận vẫn chưa biết phải làm gì. Nên tách làm hai, theo độ lớn:

| Vượt giới hạn | 10 năm qua | Nghĩa là | Cảnh báo |
|---|---|---|---|
| 1,0 đến 1,5 lần | 30 phiên, cao nhất là 1,21 lần | Thị trường đổi thật | [MarketChanged](#marketchanged) |
| Trên 1,5 lần | Chưa từng có | Lỗi | [FeatureOutOfRange](#featureoutofrange) |

Một tối vượt nhẹ thì chưa đáng gọi ai, vì thị trường hay giật mình rồi trở lại ngay. Thử hai cách trên 10 năm:

| Kêu khi | Số đợt trong 10 năm |
|---|---|
| Bất kỳ tối nào vượt | 8 |
| **3 trong 5 tối gần nhất vượt** | 5: năm 2018, Covid 2020, tháng 4/2025, tháng 1 và tháng 2/2026 |

Cách thứ hai bỏ qua ba lần giật mình và giữ lại những đợt kéo dài. Cái giá là biết muộn hơn hai tối, chấp nhận được vì thị trường đổi thì không có gì phải sửa gấp. Lỗi thì khác: nó kêu ngay tối đầu tiên.

## Chín cảnh báo

Chúng hiện trên trang đầu của <http://grafana.localhost>. Bấm **View alert rule**, rồi **Runbook URL**, là tới đúng mục bên dưới. Ô **Critical alerts** là việc phải làm ngay, vì API đang trả lời sai hoặc không trả lời. Ô **Other alerts** là việc để xem khi rảnh.

| Cảnh báo | Mức | Câu hỏi nó hỏi |
|---|---|---|
| [FeaturesTooOld](#featurestooold) | Critical | Đã qua một phiên mà chưa có feature của phiên đó? |
| [StoreTablesDiffer](#storetablesdiffer) | Critical | Có ai ghi tay vào online store? |
| [FeatureOutOfRange](#featureoutofrange) | Critical | Có feature nào xa đến mức chỉ có thể là lỗi? |
| [FeatureStuck](#featurestuck) | Critical | Có feature nào giống nhau ở cả 30 mã? |
| [MarketChanged](#marketchanged) | Other | Thị trường có khác thường kéo dài? |
| [ApiFails](#apifails) | Critical | API có đang trả lỗi? |
| [ApiSlow](#apislow) | Other | API có chậm? |
| [ApiWithoutDatabase](#apiwithoutdatabase) | Other | API có đang phải trả lời mà không có database? |
| [ModelNotMeasured](#modelnotmeasured) | Other | Có con số nào phía trên bị mất? |

## FeaturesTooOld

**Nghĩa là:** một phiên đã xong, đã qua đêm, mà online store chưa có feature của phiên đó. API vẫn trả lời, bằng feature cũ.

Cách dễ nghĩ ra nhất là "cũ hơn 1 ngày thì kêu". Nhưng feature của thứ Sáu vẫn là mới nhất suốt cuối tuần, và Tết thì suốt 8 ngày. Cách đó sẽ kêu nhầm mỗi tuần.

Nên mỗi bộ feature có một **hạn dùng**, giống hộp sữa: nó còn dùng được cho đến khi có phiên kế tiếp. Lịch của DNSE cho biết phiên kế tiếp là ngày nào, kể cả ngày lễ:

| Feature của phiên | Phiên kế tiếp | Kêu nếu chưa có feature mới lúc |
|---|---|---|
| Thứ Sáu 25/12/2026 | Thứ Hai 28/12 | 3 giờ sáng thứ Ba 29/12 |
| Thứ Tư 03/02/2027, trước Tết | Thứ Năm 11/02 | 3 giờ sáng thứ Sáu 12/02 |

3 giờ sáng, vì pipeline có thể bắt đầu muộn đến 23:30 và chờ giá thêm vài tiếng.

**Làm gì:**

1. Mở <http://workflows.localhost>, tìm lần chạy `daily` màu đỏ và đọc log của bước hỏng. Không có lần chạy nào thì máy đã tắt lúc 19:00.
2. Sửa nguyên nhân theo bảng ở [mục 8 của sổ tay](commands.md#8-pipeline-hằng-ngày), trước 19:00 tối nay. Lần chạy đó sẽ làm phiên hôm nay và tự bù phiên bị thiếu.
3. Từ giờ đến lúc đó, dự đoán của API là của phiên cũ. Câu trả lời có ghi ngày ở `session`.

## StoreTablesDiffer

**Nghĩa là:** ở phiên mới nhất, bảng `features` và bảng `predictions` không có cùng các mã. Pipeline luôn ghi hai bảng cùng một lúc, nên lệch nhau là có người đã ghi hoặc xóa bằng tay. API trả lời theo `features`, nên câu trả lời lúc này không đáng tin.

**Làm gì:**

1. Xem mỗi bảng có những phiên nào:

   ```sh
   kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
     "select session, count(f.symbol) as features, count(p.symbol) as predictions from features f full join predictions p using (symbol, session) group by session order by session desc limit 5"
   ```
2. Sửa theo điều bạn thấy:

   | Bạn thấy | Làm gì |
   |---|---|
   | Một phiên có `features` mà `predictions` là 0 | Phiên đó không phải của pipeline. Xóa nó khỏi `features` |
   | Một phiên có `predictions` nhiều hơn `features` | `features` bị xóa bớt. [Chép lại phiên đó từ R2](commands.md#11-tra-một-mã-trong-online-store) |
3. Hỏi API vài mã, `session` trong câu trả lời phải là phiên giao dịch gần nhất đã có dự đoán.
4. Tìm xem ai đã ghi. Không ai được ghi tay vào hai bảng này.

`materialize` không tự sửa được trường hợp đầu: nó chỉ chép những phiên R2 có, và không xóa phiên nào mà R2 không có.

## FeatureOutOfRange

**Nghĩa là:** tối nay có một feature vượt giới hạn hơn 1,5 lần. Trong 10 năm, thị trường chưa lần nào đẩy một feature quá 1,21 lần, kể cả Covid. Nên coi như lỗi cho đến khi chứng minh được là không phải.

**Làm gì:**

1. **Không tin dự đoán của tối nay.** Model đã nhận con số sai.
2. Tìm nguyên nhân. Feature được tính từ giá bằng code, nên chỉ có hai chỗ để tìm: code vừa đổi gì, hoặc giá của DNSE có gì lạ. Nhìn hình của feature đó trên <http://evidently.localhost>.
3. Sửa ở chỗ gây lỗi, không sửa con số trong database:
   - **Code:** revert pull request vừa đổi image ở repo gitops, để cluster quay về code cũ còn đúng. Sửa code sau, không gấp nữa.
   - **Giá:** chờ DNSE trả giá đúng. Mỗi lần chạy đều tải lại toàn bộ giá.
4. Chạy lại cả pipeline của phiên đó, ngay trong tối. Feature và dự đoán được tính lại, ghi đè lên bản sai ở R2 rồi ở PostgreSQL, và cảnh báo tự tắt:

   ```sh
   argo -n pipeline submit --from workflowtemplate/daily -p session=$(date +%F) --watch
   ```
5. **Không train lại.** Model mới sẽ học con số sai và coi nó là bình thường. Nếu pipeline thứ Bảy lỡ train trong lúc code đang lỗi thì đóng pull request của version đó.

Cảnh báo này không thấy hết mọi lỗi. Thử gây lỗi trên nhiều tối và nhiều feature: nhân nhầm 100 thì nó thấy 99% số lần, nhân 10 thì 81%, nhân 2 chỉ 7%. Lỗi nhỏ là việc của [test](drift.md#lỗi-mà-drift-không-thấy).

## FeatureStuck

**Nghĩa là:** một feature gần như có cùng một giá trị ở cả 30 mã, ví dụ `ret_5` bằng 0 hết. Model mất thông tin đó mà không biết.

**Làm gì:** như [FeatureOutOfRange](#featureoutofrange). Một chỗ nên xem trước: code có điền 0 vào chỗ thiếu dữ liệu không.

## MarketChanged

**Nghĩa là:** ít nhất 3 trong 5 tối gần nhất có feature vượt giới hạn một chút. Không có gì hỏng, chỉ là model đang gặp tình huống nó hiếm khi thấy lúc học.

**Làm gì:**

1. Kiểm tra với tin tức: có đợt tăng hay giảm mạnh thật không? Không có thì nghi ngờ dữ liệu trước.
2. Tin dự đoán ít hơn trong những ngày này.
3. Không cần train gấp. Đáp án của một phiên chỉ có sau 5 phiên, nên train ngay hôm sau thì model vẫn chưa học được gì về đợt này. Đo trên các đợt cũ thì train sớm [cũng không giúp đoán tốt hơn](weekly-pipeline.md#bao-lâu-thì-model-cũ-đi). Lịch thứ Bảy là đủ.

Tối nào vượt hơn 1,5 lần thì không được tính vào đây, vì đó là lỗi, không phải thị trường.

## ApiFails

**Nghĩa là:** trong 10 phút qua có ít nhất 3 câu trả lỗi `5xx`, và chúng chiếm hơn 5% số câu. Chỉ hỏi "hơn 5%" thì lúc vắng người, một lỗi lẻ trên mười câu đã đủ kêu.

`404` (không có mã đó) và `422` (gõ sai mã) không tính, vì đó là lỗi của người hỏi.

**Làm gì:** hỏi thử một câu, và đọc `detail` trong câu trả lời:

```sh
curl http://api.localhost/predictions/BSR
kubectl -n prod logs deployment/prediction-api --tail 50
```

| `detail` | Nguyên nhân | Làm gì |
|---|---|---|
| `the database does not answer` | PostgreSQL không trả lời, và pod của API vừa bật nên chưa kịp nhớ phiên nào | Xem pod `online-store-1` trong namespace `prod` |
| `the model server does not answer` | KServe | Xem `model-prod` trên Argo CD. Vừa đổi version thì [quay về bản cũ](commands.md#4-model-mới-tệ-quay-về-bản-cũ) |
| `the model server refused the features` | Model và feature không khớp, ví dụ một feature bị đổi tên | Tìm xem vừa merge gì ở repo gitops, và revert |

## ApiSlow

**Nghĩa là:** trong 10 phút qua, 5% số câu mất hơn 0,5 giây. Bình thường là khoảng 0,01 giây.

**Làm gì:** mở <http://grafana.localhost/d/canary>, trang này đo riêng thời gian của model. Model cũng chậm thì xem vừa đổi version nào. Model vẫn nhanh thì chậm ở API hoặc PostgreSQL.

## ApiWithoutDatabase

**Nghĩa là:** trong 5 phút qua có câu hỏi mà API không đọc được PostgreSQL. API luôn giữ trong bộ nhớ feature của cả phiên mới nhất, nên nó dùng bản đó và vẫn trả lời `200`.

Câu trả lời **vẫn đúng**, vì feature của một phiên chỉ được tính một lần mỗi tối. Có hai thứ bị ảnh hưởng:

- Mỗi câu hỏi chậm thêm khoảng 2 giây, là lúc API chờ database trước khi bỏ cuộc.
- Những câu trả lời đó không vào được bảng `prediction_log`, nên [`check-answers`](skew.md) không đối chiếu được chúng.

**Làm gì:**

1. Xem pod của database. Nó vừa bật lại và đang `Running` thì không cần làm gì, cảnh báo tự tắt sau vài phút:

   ```sh
   kubectl -n prod get pod online-store-1
   kubectl -n prod logs online-store-1 -c postgres --tail 50
   ```
2. Sửa xong trước 19:00. Tối nay `daily` phải ghi phiên mới vào database, không ghi được thì API tiếp tục nói về phiên cũ.
3. Cần biết API đã trả lời gì trong lúc đó thì đọc log của nó, mỗi câu một dòng `could not record`:

   ```sh
   kubectl -n prod logs -l app.kubernetes.io/name=prediction-api --tail 200 | grep 'could not record'
   ```

## ModelNotMeasured

**Nghĩa là:** một trong các con số mà các cảnh báo trên cần đã biến mất hơn 30 phút. Khi đó chúng không kêu được nữa, dù có chuyện.

**Làm gì:** có hai nơi cung cấp số liệu, xem nơi nào đang hỏng:

```sh
kubectl -n prod get pods
kubectl -n prod logs online-store-1 -c postgres --tail 200 | grep -i metric
```

`online-store-1` cho biết tuổi của feature, hai bảng có khớp nhau không, và drift. `prediction-api` cho biết số câu hỏi và thời gian trả lời.

## Khai báo ở đâu?

[platform/monitoring/rules/platform.yaml](https://github.com/Hoangvu75/stock-prediction-gitops/blob/main/platform/monitoring/rules/platform.yaml), nhóm `model`. Bên cạnh có test cho từng cảnh báo: cả lúc phải kêu lẫn lúc phải im.
