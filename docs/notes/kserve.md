# KServe

## Nó giải quyết việc gì?

Bạn có một file model. Muốn người khác gọi được nó qua HTTP, bạn phải tự viết: một Deployment có bước tải model về, một Service, một HPA, một HTTPRoute, và cách chuyển sang version mới mà không gián đoạn. Có 20 model thì viết 20 lần.

KServe là một **operator** làm hết phần đó. Bạn chỉ khai báo "chạy model này", nó tạo ra phần còn lại.

Giống hệt CloudNativePG mà bạn đang dùng:

| | Bạn viết | Operator tạo ra |
|---|---|---|
| CloudNativePG | một `Cluster` | pod PostgreSQL, Service, ổ đĩa, backup |
| KServe | một `InferenceService` | pod chạy model, Service, HPA, HTTPRoute |

## Ba mảnh ghép

Muốn chạy một model phải trả lời ba câu hỏi. Mỗi câu là một loại object:

| Câu hỏi | Object | Của ta | Ai viết |
|---|---|---|---|
| Chạy **model nào**? | `InferenceService` | `mlflow://vn30-return-5d/8` | Người làm model. Ở đây là pull request của pipeline |
| Chạy nó **bằng chương trình gì**? | `ServingRuntime` | Image của project, lệnh `serve` | Người làm platform, viết một lần |
| **Tải nó về** bằng gì? | `ClusterStorageContainer` | Lệnh `fetch-model`, hiểu địa chỉ `mlflow://` | Người làm platform, viết một lần |

Tách như vậy để người làm model không phải biết gì về image, probe hay quyền của pod. Họ chỉ ghi "model này, định dạng này". KServe tự tìm runtime nào nhận định dạng đó.

KServe có sẵn runtime cho các loại phổ biến (scikit-learn, XGBoost, LightGBM, Hugging Face) và tải được từ S3, GCS, Hugging Face. Ta tự viết hai mảnh sau vì cần chạy bằng đúng thư viện đã train và cần kiểm tra gate trước khi tải: [model-server.md](model-server.md).

## Chuyện gì xảy ra khi đổi version 8 thành 9?

```
prod.yaml: version 9
   │ Argo CD
   ▼
InferenceService: storageUri = mlflow://vn30-return-5d/9
   │ KServe đọc, tìm runtime cho định dạng "mlflow", ghép lại thành một Deployment
   ▼
Pod mới
   1. storage-initializer   tải version 9 từ MLflow vào /mnt/models, rồi thoát
   2. kserve-container      đọc /mnt/models, mở cổng 8080
   │ trả lời được thì mới tính là sẵn sàng
   ▼
Lượt gọi chuyển sang pod mới, pod cũ tắt
```

Bước 1 hỏng (sai version, chưa qua gate, MLflow không trả lời) thì pod mới không bao giờ sẵn sàng, và **pod cũ vẫn trả lời**. Hỏng là không có gì đổi, chứ không phải sập.

## Gọi model

Mọi model trên KServe đều gọi theo một kiểu, dù bên trong là LightGBM hay mạng nơ-ron:

```
GET  /v1/models/<tên>            model sẵn sàng chưa?
POST /v1/models/<tên>:predict    {"instances": [ ... ]} → {"predictions": [ ... ]}
```

Nhờ vậy đổi thuật toán mà API phía trước không phải sửa gì.

## KServe không làm gì?

Dễ nhầm nhất là chỗ này:

- **Không biết model tốt hay dở.** Nó chạy bất cứ thứ gì được giao. Việc đó là của [gate](quality-gate.md) và staging.
- **Không lấy feature.** Ai gọi thì phải gửi đủ 18 feature. Việc đó là của [API](prediction-api.md).
- **Không cất model.** MLflow là kho, KServe là nơi chạy.
- **Không train.**

## Những thứ KServe làm được mà ta chưa dùng

| Tính năng | Để làm gì | Ta có cần không? |
|---|---|---|
| Canary | Chia một phần lượt gọi cho version mới | Đã dùng ở [bài 14](canary.md) |
| Tự thêm pod khi đông | HPA theo CPU | Có sẵn, đang đặt tối đa 1 pod |
| Tắt hẳn khi không ai gọi | Tiết kiệm GPU đắt tiền. Cần thêm Knative | Không, model của ta rất nhẹ |
| `transformer` | Một bước chạy trước model, ví dụ đổi ảnh thành số | Không, API đã làm việc này |
| `InferenceGraph` | Nối nhiều model: kết quả model này là đầu vào của model kia | Khi có model thứ hai |
| Chạy LLM | Phục vụ LLM trên GPU bằng vLLM | Có thể, ở Phase 8 |

Tự tay deploy một model: [bài 21](commands.md#tự-thực-hành).
