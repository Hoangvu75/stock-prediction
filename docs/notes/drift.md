# Dữ liệu hôm nay có còn giống lúc model học không?

Model chỉ biết những gì nó đã thấy trong data cũ. Gặp một feature khác hẳn, nó **vẫn trả lời**, không báo lỗi, nhưng câu trả lời không còn đáng tin. Khi feature mới khác xa data đã học, trong nghề gọi là **drift**.

## Ví dụ

`ret_60` là giá thay đổi bao nhiêu so với 60 phiên trước. Lấy con số ở giữa của 30 mã, tức là trung vị:

| | `ret_60` ở giữa |
|---|---|
| Data mà version 8 đã học, 2016 đến 2026 | +1,8% |
| Tối 25/12/2026 | −13% |
| Cũng tối đó, nếu code nhân nhầm 100 | −1295% |

Dòng thứ hai là một tháng thị trường giảm: model đã thấy nhiều lần như vậy. Dòng thứ ba thì chưa từng có trong 10 năm.

Với mắt người thì dễ thấy. Để máy tự thấy mỗi tối, cần hai thứ: một con số đo **khác bao nhiêu**, và một **mức bình thường** để so.

## Khoảng cách: khác bao nhiêu?

Với mỗi feature, lấy 30 giá trị của tối nay đặt cạnh các giá trị model đã học. **Khoảng cách** trả lời câu: trung bình phải dời mỗi giá trị đi bao xa thì hai nhóm mới giống nhau? 0 là giống hệt, càng lớn càng khác.

Các feature có đơn vị khác nhau (RSI từ 0 đến 100, `ret_1` chỉ vài phần trăm), nên khoảng cách được chia cho độ dao động thường thấy của chính feature đó. Nhờ vậy các con số so được với nhau. Tên đầy đủ của phép đo này là *Wasserstein distance*, đã chuẩn hóa. Bạn sẽ gặp vài tên khác làm cùng một việc: PSI, KS test.

## Mức bình thường: lớn bao nhiêu thì đáng lo?

Đây là chỗ hay làm sai nhất. Evidently, công cụ drift phổ biến, mặc định coi 0,1 là drift. Tôi thử ngưỡng đó trên 246 tối của năm 2025 và 2026: nó báo drift **cả 246 tối**.

Lý do: 30 mã trong một tối luôn đi cùng nhau. Hôm nay cả thị trường tăng, mai cả thị trường giảm. Vì vậy một tối bất kỳ luôn khác với tổng của 10 năm, và như thế là bình thường. Cảnh báo ngày nào cũng kêu thì sau một tuần không ai đọc nữa.

Cách làm ở đây: hỏi chính lịch sử. Tính khoảng cách cho **từng phiên trong 2676 phiên** mà model đã học, rồi lấy mức mà 99,9% số phiên không vượt qua. Đó là giới hạn của feature đó.

| Tối 25/12, `ret_60` | Khoảng cách | Giới hạn | Kết luận |
|---|---|---|---|
| Thật | 0,88 | 2,05 | `usual`, dùng 43% giới hạn |
| Bị nhân 100 | 74 | 2,05 | `far`, gấp 36 lần giới hạn |

## Kẹt một chỗ cũng là hỏng

Nếu `ret_5` của cả 30 mã đều thành 0 thì khoảng cách lại nhỏ, vì 0 nằm ngay giữa các giá trị bình thường. Nên có thêm phép đo thứ hai: **30 mã có khác nhau không?** Nếu chúng giống nhau hơn hẳn mọi phiên từng thấy thì kết luận là `flat`.

Hai phép đo này bắt được mọi lỗi nặng mà tôi thử: nhân 100, chia 100, về 0.

## Lỗi mà drift không thấy

Drift chỉ hỏi: *những giá trị này có lạ không?* Nó không hỏi: *những giá trị này có đúng không?* Một con số sai mà trông bình thường thì lọt qua. Đo trên tối 25/12:

| Lỗi | Khoảng cách | Giới hạn | Kết luận |
|---|---|---|---|
| `ret_5` đúng | 0,98 | 3,04 | `usual` |
| `ret_5` bị đảo dấu: giảm 4% thành tăng 4% | 0,84 | 3,04 | `usual` |
| `range_20` chỉ còn một nửa | 1,18 | 2,76 | `usual` |

Dòng thứ hai còn trông *bình thường hơn* bản đúng, vì một tuần tăng 4% cũng hay gặp như một tuần giảm 4%. Trong khi đó dự đoán của TCX tụt từ +1,74% xuống +0,53%, và không có gì báo lỗi.

Chỉnh giới hạn chặt hơn không giải quyết được, chỉ thêm nhiều tối báo nhầm. Thứ bắt được lỗi này là test của `features.py`: nó tính tay vài con số rồi so. Vì vậy cần nhiều lớp, mỗi lớp thấy một loại lỗi:

| Lớp | Thấy được | Biết khi nào |
|---|---|---|
| Test trong CI | Code tính sai so với cách tính đúng | Trước khi merge |
| Drift | Giá trị khác hẳn những gì model đã học, dù code đúng | Ngay tối đó |
| [Chấm điểm](scoring.md) | Model đoán kém, vì bất cứ lý do gì | Sau vài tháng |

## Drift thật hay là lỗi?

Trong 10 năm, có 30 phiên vượt giới hạn, đúng vào những lúc thị trường khác thường:

| Khi nào | Feature vượt | Gấp mấy lần giới hạn |
|---|---|---|
| Tháng 3 và 4/2020, Covid: 14 phiên | `ret_20`, `volatility_20`, `rsi_14`... thay phiên nhau | 1,0 đến 1,2 |
| 9/4/2025: cả thị trường rơi trong một tuần | `ret_5`, `market_ret_5`, `rsi_14` | 1,0 đến 1,2 |
| Tháng 1 và 2/2026: có tuần BID và VCB tăng khoảng 30% trong khi VRE giảm 12% | `excess_ret_5`, `excess_ret_20` | 1,0 đến 1,2 |
| Lỗi nhân 100 | chỉ `ret_60` | **36** |

Hai trường hợp này cần hai cách xử lý ngược nhau, nên đây là câu hỏi đầu tiên phải trả lời:

| | Thị trường đổi thật | Feature bị lỗi |
|---|---|---|
| Dấu hiệu | Vượt một chút, nhiều feature liên quan cùng đổi, và tin tức cũng nói vậy | Vượt rất xa, hoặc `flat`, thường chỉ một feature. Hay bắt đầu ngay sau khi đổi code |
| Việc cần làm | Tin dự đoán ít hơn. Để model học tình hình mới ở lần train thứ Bảy, [không cần gấp](weekly-pipeline.md#bao-lâu-thì-model-cũ-đi) | **Sửa code hoặc dữ liệu.** Đừng train lại |

**Train lại chỉ sửa được một model đã cũ. Nó không sửa được một feature sai.**

Cái bẫy là train lại khi feature đang lỗi có thể *trông như* đã sửa xong. Tôi thử với lỗi nhân 100: cả 10 năm cùng bị nhân 100, nên model mới quen với con số đó và lại đoán y như cũ. Nhưng con số sai giờ đã thành "bình thường". Đến ngày có người sửa code cho đúng:

- dự đoán của BSR tụt từ +4,71% xuống +2,73%, không có lỗi nào hiện ra
- chính `ret_60` **đúng** lại bị báo là khác thường

Đó là khi may mắn. Với lỗi làm feature kẹt ở 0 thì thông tin mất hẳn, và model mới không còn gì để học từ feature đó.

## Bao nhiêu feature bị báo? Đó là manh mối

Feature được tính nối tiếp nhau: từ giá ra `ret_5`, từ `ret_5` ra `excess_ret_5`. Lỗi ở càng gần đầu thì càng nhiều feature bị kéo theo. Tôi thử từng chỗ:

| Lỗi nằm ở đâu | Số feature bị báo |
|---|---|
| Cuối `features.py`, nhân 100 riêng `ret_60` | 1 |
| Đầu `features.py`, nhân 100 `ret_5` | 2: `ret_5` và `excess_ret_5` |
| Giá của riêng phiên cuối bị nhân 10 | 14 trên 16 |

Một feature: tìm ở đoạn code của chính nó. Gần như tất cả: tìm ở dữ liệu giá.

## Vì sao phải cất một bản lúc train?

File `features.parquet` mỗi tối có đủ 10 năm lịch sử, nên trông như có thể lấy luôn nó làm mốc. Không được: nó được **tính lại từ đầu mỗi tối bằng code hiện tại**. Code sai thì cả 10 năm trong đó cũng sai theo, hai bên lại giống nhau, và kiểm tra báo `usual`.

Vì vậy `train` cất một bản data mà model đã học, tên `reference.parquet`, cạnh model trong MLflow. Mỗi version có bản của mình, và không ai tính lại nó nữa.

## Đọc trang Grafana

<http://grafana.localhost/d/model>

| Ô | Cho biết |
|---|---|
| **Unusual features** | Bao nhiêu feature của phiên mới nhất khác thường. Bình thường là 0 |
| **Session compared** | Phiên nào, và so với data của version nào: version đã dự đoán phiên đó, không phải `champion` hiện tại. Phiên không mới lên sau mỗi ngày giao dịch nghĩa là kiểm tra đã ngừng chạy |
| **Do the features look like what the model learned?** | Từng feature, cái xa nhất ở trên cùng. Thanh đầy 100% là chạm giới hạn |

## Nhìn bằng mắt: Evidently

Grafana cho biết feature **nào** lạ. Muốn thấy nó lạ **như thế nào** thì mở <http://evidently.localhost>. Evidently là công cụ chuyên vẽ loại báo cáo này; mỗi tối pipeline gửi cho nó một báo cáo.

1. Chọn `Features of every evening`, rồi `Reports`. Mỗi dòng là một phiên. Cột Metadata ghi version được so và các feature khác thường.
2. Bấm `View`. Feature lạ nhất nằm trên cùng.
3. Ở feature muốn xem, bấm `DATA DISTRIBUTION`, rồi bấm `perc`.

Trục ngang là giá trị của feature. Mỗi cột cho biết bao nhiêu phần trăm giá trị rơi vào khoảng đó. **Xám** là data model đã học, **đỏ** là 30 mã của tối nay; hai cột đứng sát nhau là cùng một khoảng. Phải bấm `perc` vì xám có 75.593 giá trị còn đỏ chỉ có 30: đếm số lượng (`abs`) thì cột đỏ thấp tới mức không nhìn thấy.

Ví dụ với `rsi_14` tối 25/12. RSI cho biết trong 14 phiên gần nhất, phần tăng chiếm bao nhiêu trong tổng biến động: 50 là tăng giảm ngang nhau, dưới 50 là giảm nhiều hơn.

- Cột đỏ cao nhất là 20%: 6 trên 30 mã có RSI từ 21 đến 26 (TCX, ACB, BSR, HPG, MBB, VPB).
- Cột xám cạnh nó khoảng 4%: trong 10 năm, cứ 100 giá trị thì chỉ khoảng 4 giá trị rơi vào khoảng đó.
- Tối đó 28 trên 30 mã có RSI dưới 50. Bình thường chỉ khoảng một nửa. Vì vậy đỏ dồn về bên trái: **gần như mọi mã cùng giảm**.
- Model vẫn từng gặp cảnh này: khoảng 100 tối trong 10 năm cũng như vậy. Nên kết luận vẫn là `usual`.

| Hình bạn thấy | Nghĩa là | Ví dụ |
|---|---|---|
| Đỏ dồn về một bên, nhưng chỗ đó vẫn có cột xám | Phần lớn các mã đang cùng giảm, hoặc cùng tăng. Model đã từng gặp | `rsi_14` ở trên |
| Đỏ nằm ở chỗ không có xám | Giá trị chưa từng có | `ret_60` nhân 100: xám co lại thành một cột ở số 0, đỏ rải từ −40 đến 14 |
| Đỏ chỉ có một cột | Cả 30 mã cùng một giá trị. Đúng với `market_ret_1`, `market_ret_5`, `market_ret_20`, vì đó là con số chung của thị trường. Feature khác thì là hỏng | |

Hai điều dễ hiểu nhầm trên trang này:

- Hình hiện ra đầu tiên, `DATA DRIFT`, vẽ giá trị theo thứ tự dòng. Ở đây đó chỉ là thứ tự các mã, nên bỏ qua.
- `Data drift not detected` chỉ xét khoảng cách, với đúng giới hạn của ta. Feature bị kẹt (`flat`) vẫn hiện câu đó. Muốn biết thì đọc cột Metadata hoặc Grafana.

## Khác gì với hai phép kiểm tra kia

| Câu hỏi | Phép kiểm tra | Biết khi nào |
|---|---|---|
| Đầu vào có giống lúc model học không? | Drift | Ngay tối đó |
| API có nói đúng lời model không? | [skew](skew.md) | Ngay tối đó |
| Model đoán có đúng không? | [chấm điểm](scoring.md) | Sau vài tháng |

Drift **không** nói model đoán sai. Nó chỉ nói model đang bị hỏi những điều khác với cái nó đã học. Ngược lại, không có drift cũng không bảo đảm model đoán đúng.

Tự thử: [bài 18 và 19 của sổ tay](commands.md#tự-thực-hành). Code: [drift.py](../../src/stock_prediction/drift.py), [drift_report.py](../../reports/drift_report.py).
