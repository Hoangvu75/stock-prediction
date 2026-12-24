# Backtest và bài kiểm tra cuối

## Backtest là gì

Rank IC cho biết model xếp hạng đúng đến đâu, nhưng không cho biết có ra tiền không. Backtest là **giả lập mua bán trong quá khứ** theo đúng dự đoán của model, có trừ phí, rồi xem còn lại bao nhiêu. Tương tự trong DevOps: phát lại traffic thật lên bản mới trước khi deploy.

## Luật mua bán trong project này

- Chốt trước và không tune: giữ 5 mã có dự đoán cao nhất, mỗi mã 20% tiền, 5 phiên chọn lại một lần.
- Dự đoán có sau khi đóng cửa, nên mua ở **giá mở cửa phiên sau**. Mua ngay ở giá đóng cửa là gian lận, vì lúc đó chưa có dự đoán.
- Phí giả định: 0,15% mỗi lần mua hoặc bán, cộng thuế 0,1% khi bán. Chưa tính trượt giá.
- Mốc so sánh là model `zero`: nó không có ý kiến nên mua đều cả rổ.

```sh
uv run stock-prediction backtest     # cũng là bước cuối của dvc repro, điểm ghi vào backtest.json
```

Code: [backtest.py](../../src/stock_prediction/backtest.py).

## Kết quả

| | 2022–2025 (kỳ thi) | 2026 (bài kiểm tra cuối) |
|---|---|---|
| Rank IC của LightGBM | 0,042 | **−0,005** |
| Lãi mỗi năm sau phí, LightGBM | +28,6% | **−15,2%** |
| Lãi mỗi năm sau phí, mua đều cả rổ | +11,3% | −12,2% |

**Năm 2026 model không dự đoán được gì, và lỗ nhiều hơn cách mua đều.** Không dùng nó để đầu tư thật.

## Vì sao con số 28,6% đánh lừa được người ta

- **Chỉ một năm gánh cả kết quả.** Năm 2025 LightGBM lãi 120%, còn năm 2023 thì thua cả rổ. Riêng VIC chiếm khoảng 30% phần lãi vượt trội.
- **Danh sách mã đã biết trước tương lai.** Project chỉ có danh sách VN30 từ tháng 2/2026, nên 2022–2025 mua bán toàn những mã sau này đủ lớn để vào rổ. Mã sa sút rồi bị loại thì không có mặt. Lỗi này gọi là *survivorship bias*. Mốc `zero` cũng dính nên so sánh vẫn có ích, nhưng lãi tuyệt đối thì không tin được.
- **Từ 2/2026 danh sách mã là danh sách thật**, và lợi thế biến mất.

## Holdout chỉ dùng được một lần

`uv run stock-prediction holdout` chấm trên 2026. Ta chạy nó ngày 24/12/2026, sau khi đã chốt model và luật mua bán. Nếu giờ sửa model cho tới khi 2026 đẹp lên thì 2026 thành đề luyện, giống bài "cố tình gian lận" trong [optuna.md](optuna.md). Muốn kiểm tra sạch lần nữa phải chờ dữ liệu mới từ đây về sau. Phase 5 làm đúng việc đó: mỗi ngày ghép dự đoán với kết quả thật.

Một năm vẫn là ít, nên chưa thể kết luận model vô dụng mãi mãi. Nhưng cũng không có bằng chứng nào cho thấy nó có ích.

## Với project thì sao

Vẫn đi tiếp như kế hoạch. Mục tiêu là hệ thống quanh model: đưa model lên, theo dõi, phát hiện nó xuống phong độ và quay về bản cũ. Một model yếu lại là tình huống thật để tập những việc đó.
