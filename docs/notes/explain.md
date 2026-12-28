# Vì sao model đoán như vậy?

Tối 28/12, model cho BSR +4,74%. Mã đứng thứ hai chỉ +1,06%. Khách hỏi "vì sao BSR cao vậy?" thì trả lời thế nào?

Câu trả lời lấy được từ chính model: **tách con số ra thành phần của từng feature**.

```sh
export MLFLOW_TRACKING_URI=http://mlflow.localhost
uv run stock-prediction explain --symbol BSR
```

```
BSR on 2026-12-28, version 8: +4.74%, rank 1 of 30

                       value   effect   all stocks
average                        +0.36%       +0.36%
ret_60               -0.4154   +1.88%       -0.04%
ret_5                -0.1643   +1.16%       +0.09%
close_to_ma_60       -0.2957   +0.91%       -0.10%
market_ret_1        -0.01789   -0.68%       -0.58%
ret_20               -0.2521   +0.56%       +0.02%
market_ret_20       -0.08099   +0.21%       +0.17%
12 other features              +0.34%       +0.16%
prediction                     +4.74%       +0.10%
```

## Đọc như đọc hóa đơn

Cột `effect` là một phép cộng. Dòng đầu cộng mọi dòng giữa thì ra dòng cuối.

- **`average`: +0,36%.** Chưa biết gì về BSR thì model đoán con số này cho mọi mã. Nó đúng bằng mức tăng trung bình của mọi dòng model đã học.
- **`ret_60`: +1,88%.** BSR đã giảm 41,5% trong 60 phiên. Biết thêm điều đó, model nâng con số lên 1,88%.
- **`ret_5`, `close_to_ma_60`, `ret_20`:** cũng nói về việc BSR giảm sâu, và cũng đẩy lên.
- **`market_ret_1`: −0,68%.** Hôm đó cả thị trường giảm 1,8%, nên model hạ con số xuống.

Gộp lại thành một câu cho khách: *"Model xếp BSR đầu bảng vì mã này vừa giảm rất sâu, và trong dữ liệu cũ, mã giảm sâu như vậy thường bật lại."*

## Cột `all stocks`: cái gì làm BSR khác các mã còn lại?

Cột này là mức đẩy trung bình trên cả 30 mã. So hai cột với nhau:

| Feature | BSR | Trung bình 30 mã | Nghĩa là |
|---|---|---|---|
| `ret_60` | +1,88% | −0,04% | Riêng BSR được đẩy lên. **Đây là lý do nó đứng đầu** |
| `market_ret_1` | −0,68% | −0,58% | Mã nào cũng bị hạ gần như nhau, nên không đổi thứ hạng |

Khách hỏi "vì sao đứng đầu" thì tìm dòng có hai cột **khác xa nhau**, đừng chỉ tìm số lớn.

Phần lớn mã không có dòng nào như vậy. Phiên 25/12, 17 trong 30 mã nhận cùng một số +0,43%. Với những mã đó, câu trả lời thật thà là: *"Model không thấy gì đặc biệt ở mã này."* Thứ hạng của chúng cũng không nói lên điều gì.

## Nó giải thích model, không giải thích thị trường

Đây là chỗ dễ hiểu sai nhất. `explain` nói model **đã dựa vào đâu**. Nó không nói lý do đó **có đúng không**.

Muốn biết lý do có đáng tin không thì phải kiểm tra riêng. Ta đã kiểm tra quy luật "giảm hơn 40% trong 60 phiên thì bật lại", trên dữ liệu đến hết 2025:

| Nhóm mã | Số dòng | 5 phiên sau, trung bình | Tỉ lệ tăng |
|---|---|---|---|
| Danh sách VN30, thứ model đã học | 222 | +7,0% | 79% |
| 90 mã khác trên HOSE, model chưa từng thấy | 2754 | +3,1% | 60% |

Quy luật có thật, nhưng ở các mã khác thì yếu hơn một nửa. Một lý do có thể là danh sách mã: project chỉ có danh sách VN30 của năm 2026. Mã nào giảm sâu rồi không gượng dậy được thì đã rời rổ, nên model chỉ thấy những mã đã bật lại ([survivorship bias](backtest.md#vì-sao-con-số-286-đánh-lừa-được-người-ta)).

Vậy con số +4,74% của BSR nhiều khả năng là quá lạc quan. Không nhìn vào lý do thì không có cách nào nghi ngờ nó.

## Dùng khi nào

- **Khách hoặc sếp hỏi "vì sao".** Trả lời bằng lý do, không chỉ bằng con số.
- **Một dự đoán trông lạ.** Dòng lớn nhất chỉ thẳng vào feature cần kiểm tra. Ở [bài 18](commands.md#tự-thực-hành), khi `ret_60` bị nhân 100, dòng lớn nhất của FPT chính là `ret_60`.
- **Duyệt model mới.** Lý do vô lý mà điểm lại cao thì nên nghi có leakage.

Tên gọi trong nghề là **feature attribution**. Cách tính ở đây là **SHAP**, có sẵn trong LightGBM.

Tự thử: [bài 22 của sổ tay](commands.md#tự-thực-hành).
