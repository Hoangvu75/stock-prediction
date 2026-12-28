# Làm cho model đoán tốt hơn

## Hiện giờ nó tệ đến đâu?

Không hẳn là đoán bừa, nhưng rất yếu:

| Giai đoạn | `rank_ic` | Sai số của phép đo |
|---|---|---|
| 2022–2025 | 0,042 | khoảng 0,016 |
| 2026 | −0,005 | khoảng 0,03, vì chỉ có một năm |

Đoán bừa là 0. Con số 2022–2025 cách 0 khá rõ, dù có thể đẹp hơn thật vì [danh sách mã đã biết trước tương lai](backtest.md#vì-sao-con-số-286-đánh-lừa-được-người-ta). Con số 2026 thì chưa nói được gì: nó nằm trong khoảng mà cả một model yếu lẫn đoán bừa đều ra được.

**Trần của bài toán này thấp.** Giá cổ phiếu phản ứng với tin tức chưa xảy ra, và ai tìm được quy luật dễ thì đã dùng nó đến khi hết tác dụng. Nếu một ngày `rank_ic` nhảy lên 0,3, hãy tìm [leakage](features-and-leakage.md) trước khi ăn mừng.

## Đã thử: học theo cách khác, vẫn từ giá

Ngày 2026-12-28, thử 10 cách trên cùng một bộ tham số. Hai ý chính:

- **Đáp án tương đối.** Ta cần xếp hạng, nên dạy model "mã này hơn trung bình bao nhiêu" thay vì "mã này tăng bao nhiêu". Khi đó cũng bỏ được các feature giống nhau cho mọi mã, như `market_ret_1` hay `month`.
- **Học từ nhiều mã hơn.** Thêm 90 mã khác trên HOSE, từ 68 nghìn dòng lên 272 nghìn dòng. Vẫn chỉ thi trên các mã VN30.

| Cách học | 2018–2021 | 2022–2025 |
|---|---|---|
| Hiện tại | 0,055 | 0,042 |
| Đáp án tương đối | 0,057 | 0,040 |
| Đáp án là thứ hạng | 0,051 | 0,049 |
| Thêm 90 mã | 0,056 | 0,035 |
| **Đáp án tương đối và thêm 90 mã** | **0,072** | **0,042** |
| Đáp án là thứ hạng và thêm 90 mã | 0,064 | 0,048 |

(Năm cách còn lại đều thấp hơn mức hiện tại ở 2022–2025. Sai số của mỗi con số khoảng 0,010 đến 0,017.)

Cách đứng đầu ở 2018–2021 hơn hẳn mức hiện tại. Sang 2022–2025, nó bằng đúng mức hiện tại. **Thử đủ nhiều cách thì luôn có một cách trông giỏi, chỉ nhờ may.** Nếu chỉ nhìn cột đầu, ta đã đưa nó lên production và tin rằng model giỏi hơn 30%.

Vậy nên không đổi gì cả. Đó cũng là một kết quả: vắt thêm từ giá thì gần như hết rồi.

## Luật khi thử một ý tưởng

1. **Chọn trên 2018–2021, xác nhận trên 2022–2025.** Chọn ngay trên 2022–2025 là học tủ.
2. **Mỗi lần chỉ đổi một thứ.** Đổi hai thứ mà điểm lên thì không biết nhờ cái nào.
3. **So mức hơn kém với sai số.** Hơn 0,005 trong khi sai số 0,007 thì coi như bằng nhau.
4. **Ghi cả những lần thất bại.** Người sau khỏi thử lại, và ai cũng biết con số đẹp nhất được chọn từ bao nhiêu lần thử.

## Thứ còn có thể giúp: thông tin mới

Model chỉ biết giá và khối lượng. Mọi thứ khác nó đều mù:

| Thông tin | Có thể nói lên điều gì | Lấy được không |
|---|---|---|
| Khối ngoại mua bán từng mã | Tiền lớn đang vào hay ra | DNSE có, nhưng chỉ từ 08/04/2026 |
| Báo cáo tài chính quý | Công ty làm ăn tốt lên hay kém đi | Chưa tìm nguồn |
| Ngành của từng mã | Mã này hơn kém các mã cùng ngành ra sao | Tự lập danh sách được |
| Tin tức | Sự kiện bất ngờ | Phase 8 |

**Dữ liệu quá khứ là thứ khó mua nhất.** Khối ngoại chỉ có từ tháng 4/2026, nên không thử trên 2018–2025 được. Muốn dùng thì phải cất nó từ bây giờ, và chờ. Vì vậy các công ty thường lưu dữ liệu từ rất lâu trước khi biết sẽ dùng nó vào việc gì.
