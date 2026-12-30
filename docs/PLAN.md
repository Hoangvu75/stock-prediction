# Stock Prediction MLOps: kế hoạch

Cập nhật: 2026-12-30. Trạng thái: **xong cả 8 phase**. Xem [bảng tiến độ](#đang-ở-đâu), hoặc [ôn lại toàn bộ](notes/review.md).

## 1. Mục tiêu

Xây một hệ thống ML chạy trên K8s, deploy hoàn toàn bằng GitOps, tự chạy hằng ngày:
lấy dữ liệu → kiểm tra → tính feature → train → đánh giá → đưa model lên production → giám sát → train lại.

Trọng tâm là học MLOps. Model đơn giản, hệ thống quanh nó phải chuẩn. Đây không phải công cụ để giao dịch thật.

## 2. Bài toán ML

| Mục | Quyết định |
|---|---|
| Dữ liệu | Giá OHLCV theo ngày của 30 mã trong rổ VN30, khoảng 10 năm |
| Dự đoán | Lợi suất (return) 5 phiên tới, có thể quy đổi ra giá để hiển thị |
| Model | LightGBM, một model chung cho tất cả các mã |
| Baseline | (1) return = 0, tức giá giữ nguyên; (2) return trung bình quá khứ; (3) hồi quy tuyến tính (Ridge) |
| Metric | MAE của return, tỉ lệ đoán đúng chiều, rank IC (tương quan thứ hạng giữa dự đoán và thực tế), backtest có tính phí |

**Vì sao không dự đoán thẳng giá:** giá ngày mai gần bằng giá hôm nay, nên model chỉ cần chép lại giá hôm nay là đã có R² rất cao. Biểu đồ trông đẹp nhưng model không dự đoán được gì.

**Kỳ vọng thực tế:** tỉ lệ đoán đúng chiều thường chỉ nhỉnh hơn 50% một chút. Nếu thấy 60-70% trở lên thì gần như chắc chắn là lộ dữ liệu tương lai (leakage).

**Quy tắc chống leakage:**

- Chia train/test theo thời gian (walk-forward), không shuffle.
- Bỏ trống ít nhất 5 phiên giữa train và test, vì nhãn nhìn trước 5 phiên.
- Feature của ngày T chỉ dùng dữ liệu đến hết ngày T. Có unit test kiểm tra điều này.
- Danh sách mã chọn theo hiện tại sẽ có survivorship bias (chỉ gồm công ty còn sống sót). Chấp nhận, nhưng ghi rõ trong model card.

### Dữ liệu VN30

**Nguồn:** so toàn bộ 33 mã từ 2016 đến 2026-12-23 bằng lệnh `stock-prediction compare`.

| | DNSE | Yahoo (`.VN`) |
|---|---|---|
| Ngày nghỉ lễ | Không có dòng thừa | Khoảng 100 dòng thừa mỗi mã, volume = 0 |
| Phiên bị thiếu | Không thiếu phiên nào mà Yahoo có | Tối đa 5 phiên mỗi mã |
| Giá sai ngày | Không thấy: khớp hai phiên sập 29/07 và 20/10/2025 | Trễ một phiên ở nhiều đoạn, nặng nhất là năm 2025 (31% số dòng lệch) |
| Vượt biên độ HOSE | Không có ở các mã luôn niêm yết HOSE | Có, do lặp giá hôm trước rồi nhảy dồn hai phiên |
| Lịch sử trước khi lên HOSE | Có (MCH từ 2017) | Không (MCH từ 12/2025) |

- **Nguồn chính: DNSE. Yahoo chỉ để đối chiếu**, không dùng để train.
- **Lấy giá qua DNSE OpenAPI** (`GET /price/ohlc`), bản chính thức, cần key của tài khoản DNSE. Mỗi lần chạy chỉ gọi 33 request, còn hạn mức là 100.000 request mỗi ngày.
- Trước 24/12/2026 dùng API biểu đồ của website DNSE, không có tài liệu. So toàn bộ 78.296 dòng của 33 mã, hai API khớp 100%, nên đổi nguồn mà dữ liệu không đổi.
- Không dùng `vnstock`: từ thế hệ 5 mã nguồn không còn công khai, bản trước thế hệ 6 đã ngừng hoạt động ngày 10/11/2026, và nó không tự cung cấp dữ liệu.

**Lỗi có thật trong dữ liệu DNSE, đã xử lý hoặc cần lưu ý:**

- Ngày 27/12/2022 có hai nến cho mỗi mã, một nến là bản dở dang. Giữ nến có volume lớn hơn.
- Chỉ số VN-Index của DNSE thiếu 33 phiên có thật. Vì vậy **lịch giao dịch suy ra từ các cổ phiếu**, không từ chỉ số.
- 51 dòng (gần hết ở 2019-2020) có giá mở/đóng cửa nằm ngoài khoảng thấp-cao, lệch tối đa 2,75%. Lệnh `validate` nới khoảng thấp-cao cho chứa hai giá đó và ghi cảnh báo.

**Đặc thù thị trường Việt Nam:**

- **Biên độ giá:** HOSE ±7%, HNX ±10%, UPCoM ±15% mỗi phiên, dùng làm luật kiểm tra dữ liệu. Phải tính theo sàn tại thời điểm đó: ACB, BSR, GVR, LPB, MCH, SHB, VIB đều từng ở sàn khác trước khi lên HOSE.
- **Giá điều chỉnh thay đổi ngược về quá khứ:** mỗi lần chia cổ tức hay phát hành thêm, toàn bộ giá cũ bị tính lại. Vì vậy mỗi lần chạy phải tải lại toàn bộ lịch sử, không chỉ nối thêm ngày mới. Đây là lý do rất thực tế để version dữ liệu.
- **Lịch giao dịch:** nghỉ Tết và lễ, nên "5 phiên" đếm theo phiên, không theo ngày.
- **Nến trong ngày chưa chốt:** chỉ lấy nến hôm nay sau 16:00 giờ Việt Nam.
- **Backtest:** chỉ mua, không bán khống; hàng về mới được bán; có phí và thuế bán.

**Rổ VN30** nằm ở [config/universe.yaml](../config/universe.yaml), tra được thành viên của bất kỳ ngày nào từ 02/02/2026. HOSE rà soát vào tháng 1 và tháng 7, nhưng cũng có thể đổi giữa kỳ, như khi BSR thay DGC ngày 13/05/2026. Mã đã bị loại vẫn được tải để giảm survivorship bias. Kỳ tới là tháng 1/2027. TCX và VPL mới niêm yết năm 2025 nên lịch sử rất ngắn.

## 3. Kiến trúc

![Sơ đồ kiến trúc](architecture.svg)

Giải thích từng bước nằm trong [README](../README.md#planned-architecture). Ba điểm không vẽ trong hình: pipeline hằng ngày chạy bằng CronWorkflow vào chiều tối các ngày giao dịch, giờ Việt Nam; mọi thành phần nhận secret từ Vault qua Vault Secrets Operator; và MLflow cũng lưu file model ở R2.

### Bốn nguyên tắc

1. **Git quyết định model nào đang chạy.** Pipeline không tự deploy, nó mở PR. Rollback là `git revert`. Alias `champion` trong MLflow chỉ phản ánh lại trạng thái trong Git.
2. **Một package tính feature dùng chung** cho train, batch và API, để tránh lệch giữa train và serve.
3. **Mọi model truy ngược được** về git commit, digest của image và version dữ liệu trong DVC.
4. **Pipeline chạy lại được** (idempotent): chạy hai lần cho cùng một ngày thì kết quả như nhau.

### Ba repo

- `stock-prediction`: code Python, Dockerfile, CI, test.
- `stock-prediction-gitops`: Argo CD app-of-apps, Helm values, Kustomize overlay cho `staging` và `prod`.
- `stock-prediction-terraform`: tài nguyên cloud nằm ngoài cluster, tức các bucket Cloudflare R2. Hiện có bucket cho DVC; bucket khác được tạo khi đến phase cần.

## 4. Chọn công cụ

Phiên bản được kiểm tra ngày 2026-12-23; khi cài sẽ pin version cụ thể.

### Dùng

| Khâu | Chọn | Lý do |
|---|---|---|
| Cluster | kind | Đã cài sẵn |
| GitOps | Argo CD | Chuẩn phổ biến, app-of-apps |
| CI | GitHub Actions + GHCR | Không phải tự vận hành |
| Object storage | Cloudflare R2 | Dịch vụ có sẵn, cùng API với S3, miễn phí đến 10GB. Được và mất ở mục dưới |
| Database | PostgreSQL qua CloudNativePG | Một operator lo cả MLflow và log dự đoán |
| Kiểm tra dữ liệu | Pandera | Gọn hơn Great Expectations, viết như code test |
| Version dữ liệu | DVC, remote là Cloudflare R2 | Nhiều doanh nghiệp yêu cầu; giá điều chỉnh đổi ngược về quá khứ nên thực sự cần. Cách dùng ở mục dưới |
| Điều phối | Argo Workflows | Native K8s, cùng hệ với Argo CD |
| Experiment, registry | MLflow 3 | Phổ biến nhất; một công cụ cho cả ghi điểm lẫn cất model |
| Tune | Optuna | Đủ cho LightGBM trên một máy |
| Serving | KServe, Standard mode | Không cần Knative; từ 0.20 có canary qua `spec.canary` |
| CNI, kube-proxy, Gateway | Cilium | Một công cụ thay cho ba; có Hubble và NetworkPolicy L7. Đã chạy thử với KServe trên máy này |
| Chứng chỉ | cert-manager | KServe cần cho webhook |
| Giám sát | kube-prometheus-stack, Evidently | Hệ thống và drift |
| Secret | HashiCorp Vault + Vault Secrets Operator (VSO) | Phổ biến ở doanh nghiệp; policy, audit, về sau có credential động. Policy và role khai báo bằng Terraform |
| Bảo mật | Kyverno, Trivy, cosign | Chặn image chưa ký hoặc sai policy |
| Python | uv, ruff, pytest | Máy chưa có Python, uv cài luôn được |

### DVC và MLflow chia việc thế nào

| | DVC | MLflow |
|---|---|---|
| Trả lời câu hỏi | Model này train trên **đúng dữ liệu nào**? | Lần train này dùng tham số gì, **kết quả ra sao**, model nào đang được chọn? |
| Lưu gì | File `.dvc` nhỏ (chứa hash) nằm trong Git, dữ liệu thật nằm ở R2 | Param, metric, artifact, model registry |

- **Dữ liệu hằng ngày không qua DVC**, chỉ ghi vào R2 theo ngày. Nếu không, mỗi ngày sẽ có một commit vô ích.
- **Mỗi lần train** thì đóng băng một bộ dữ liệu, `dvc add` + `dvc push`, gắn Git tag `data-YYYYMMDD`, rồi ghi tag và hash vào MLflow run.
- Repo public chỉ lộ hash, không lộ dữ liệu giá.
- Ở local, các bước được khai báo trong `dvc.yaml` để chạy `dvc repro`. Trong cluster, Argo Workflows gọi cùng những bước đó.

### Mọi object storage đều ở Cloudflare R2

DVC, artifact của MLflow, giá và feature hằng ngày, backup Postgres đều nằm ở R2, mỗi loại một bucket riêng tư. Trong cluster không cài object storage nào.

- **Được:** tốn ít RAM hơn, không phải tự vận hành storage, xóa cluster dựng lại thì dữ liệu vẫn còn.
- **Mất:** cluster phải có internet mới đọc và ghi được dữ liệu.

### Để sau, khi có lý do

| Công cụ | Khi nào thêm |
|---|---|
| Feast | Phase 7, sau khi đã tự làm phần feature và hiểu nó giải quyết gì |
| Ollama | Phase 8 (RAG) |
| Kafka, Flink | Chỉ khi chuyển sang dữ liệu trong phiên. Dữ liệu ngày không cần |
| Terraform cho cluster | Khi đưa lên cloud (trước đó chỉ dùng cho bucket R2 và cấu hình Vault) |

### Không dùng

- **Spark, Ray, Kubeflow Trainer, Katib:** 30 mã × 10 năm chỉ khoảng 70.000 dòng, một pod xử lý thoải mái.
- **Airflow, Prefect, Dagster, Kubeflow Pipelines:** trùng vai trò với Argo Workflows.
- **Seldon, BentoML, Ray Serve:** trùng vai trò với KServe.
- **Langfuse:** kéo theo nhiều thành phần nặng; MLflow có sẵn tracing cho LLM.
- **pgvector hay vector database khác:** mỗi phiên chỉ có vài trăm tin, so trực tiếp với tất cả là đủ nhanh.

## 5. Tài nguyên máy

i5-12400F (6 nhân/12 luồng), 32GB RAM, RTX 4070 SUPER, ổ C trống khoảng 38GB, ổ D trống 275GB.

- WSL2 mặc định chỉ lấy khoảng một nửa RAM. Đặt `.wslconfig`: `memory=18GB`, `processors=10`, `swap=4GB`. Không lấy nhiều hơn, vì Windows và các ứng dụng đang mở cần khoảng 14GB.
- Dữ liệu Docker đã nằm sẵn ở ổ D và đã dọn sạch ngày 2026-12-23. Distro Ubuntu của WSL vẫn nằm ở ổ C, nên không để dữ liệu lớn trong đó.
- Đo thực tế: kind + Cilium + cert-manager + KServe dùng khoảng 2GB. Ước tính toàn bộ stack 9-12GB, thêm khoảng 2GB lúc train; sẽ đo lại sau mỗi phase.
- Môi trường làm việc là WSL (Ubuntu). Code nằm ở `/mnt/d`, còn `.venv` là symlink tới `~/.venvs/stock-prediction` để chạy nhanh hơn.
- LightGBM chạy tốt trên CPU. GPU để dành cho LLM ở Phase 8, chạy bằng Ollama trong một container cạnh cluster để khỏi phải đưa GPU vào kind.

## 6. Các phase

Mỗi phase chỉ xong khi đạt hết điều kiện ở mục "Xong khi".

### Đang ở đâu

| Phase | Kết quả khi xong | Trạng thái |
|---|---|---|
| 0. Nền tảng dev | Repo, test, CI | ✅ 2026-12-23 |
| 1. ML chạy ở local | Từ giá thô đến dự đoán, bằng lệnh gõ tay | ✅ 2026-12-24 |
| 2. Platform bằng GitOps | Cluster có sẵn MLflow, Vault, backup, monitoring | ✅ 2026-12-25 |
| 3. Pipeline trong cluster | Các lệnh của Phase 1 tự chạy theo lịch | ✅ 2026-12-26 |
| 4. Serving | API trả dự đoán, đổi model bằng pull request | ✅ 2026-12-27 |
| 5. Giám sát và train lại | Biết khi nào model xuống phong độ | ✅ 2026-12-28 |
| 6. Hardening | Image có chữ ký, quyền tối thiểu, chịu được hỏng hóc | ✅ 2026-12-29 |
| 7. Feast (mở rộng) | Hiểu feature store, và biết có đáng dùng không | ✅ 2026-12-29 |
| 8. RAG (mở rộng) | Giải thích biến động bằng tin tức | ✅ 2026-12-30 |

Đến phase nào thì phase đó được chia thành từng phần nhỏ, mỗi phần một pull request.

### Cách học công cụ mới

Phần data science (feature, metric, chọn model) chỉ cần nắm ý chính, ghi chú ngắn. Phần MLOps thì học kỹ và có bài thực hành.

Áp dụng cho mọi công cụ trong bảng dưới, theo bốn bước:

1. **Khái niệm:** nó giải quyết vấn đề gì, không có nó thì sao.
2. **Thử riêng:** ví dụ nhỏ, tách khỏi project.
3. **Áp dụng** vào project.
4. **Cố tình làm hỏng rồi sửa,** sau đó ghi lại ở `docs/notes/<công-cụ>.md`. Thao tác làm hằng ngày thì thêm vào [notes/commands.md](notes/commands.md).

| Công cụ | Phase | Hiểu nhanh | Bài làm hỏng |
|---|---|---|---|
| Pandera | 1 | Schema cho DataFrame: cột, kiểu, khoảng giá trị hợp lệ | Đưa vào phiên có giá nhảy 20% |
| Optuna | 1 | Tự tìm hyperparameter, học từ các lần thử trước | Tune trên tập test để thấy kết quả đẹp giả |
| DVC | 1 | Git cho dữ liệu | Quay về dữ liệu cũ, train lại, ra đúng metric cũ |
| Vault, VSO | 2 | Kho secret tập trung, có policy và audit | Restart Vault, xử lý trạng thái sealed |
| CloudNativePG | 2, 6 | Operator chạy Postgres: failover, backup, nâng cấp | Xóa pod primary; restore về một thời điểm |
| KServe | 4 | Khai báo model bằng YAML, nó lo tải model, tạo API, canary | Đưa model lỗi vào canary rồi rollback |
| Evidently | 5 | So phân phối dữ liệu mới với dữ liệu lúc train | Bơm dữ liệu lệch để kích hoạt cảnh báo |

### Phase 0: Nền tảng dev

- Cấu hình WSL2/Docker, cài uv, tạo hai repo GitHub.
- Khung project: `src/`, `tests/`, `pyproject.toml`, pre-commit, CI chạy lint + test.
- **Xong khi:** CI xanh trên một PR.

### Phase 1: ML chạy ở local

- Ingest qua interface `PriceSource` (đổi nguồn không phải sửa phần còn lại), có retry. ✅
- Hai nguồn DNSE và Yahoo, báo cáo chỗ lệch nhau; config rổ VN30 có ngày hiệu lực. ✅
- Lịch giao dịch suy ra từ dữ liệu cổ phiếu. ✅
- Schema Pandera, gồm luật biên độ giá theo sàn. ✅ Ghi chú: [notes/pandera.md](notes/pandera.md).
- 18 feature (return trễ, volatility, RSI, volume, thị trường chung, thứ/tháng) và target 5 phiên, test chống leakage. ✅ Ghi chú: [notes/features-and-leakage.md](notes/features-and-leakage.md).
- Ba baseline và walk-forward theo từng nửa năm, để dành 2026 làm holdout. ✅ Ghi chú: [notes/evaluation.md](notes/evaluation.md).
- MLflow local: mỗi lần đánh giá được ghi lại kèm tham số, điểm, commit và hash dữ liệu. ✅ Ghi chú: [notes/mlflow.md](notes/mlflow.md).
- MLflow model registry: `train` đăng ký version, `promote` chuyển alias `champion`, `predict` dùng champion. Code chưa commit thì không được đăng ký. ✅ Ghi chú: phần 2 của [notes/mlflow.md](notes/mlflow.md).
- LightGBM, tham số dò bằng Optuna trên 2018–2021, so với ba baseline trên 2022–2025. ✅ Ghi chú: [notes/optuna.md](notes/optuna.md).
- Backtest có tính phí, và một lần kiểm tra trên holdout 2026. Model không có khả năng dự đoán ở 2026. ✅ Ghi chú: [notes/backtest.md](notes/backtest.md).
- DVC: `dvc repro` chạy validate → features → evaluate; dữ liệu gốc được chụp lại bằng `dvc add`. ✅ Ghi chú: [notes/dvc.md](notes/dvc.md).
- DVC remote: bucket Cloudflare R2, tạo bằng Terraform. ✅ Ghi chú: phần remote của [notes/dvc.md](notes/dvc.md).
- **Xong khi:** `dvc repro` chạy hết từ validate đến evaluate (`ingest` nằm ngoài vì mỗi ngày tải ra một kết quả khác); checkout lại version dữ liệu cũ thì ra đúng metric cũ; có bảng so sánh LightGBM với ba baseline, kể cả khi LightGBM thua.
- **Học:** time-series CV, leakage, experiment tracking.

### Phase 2: Platform bằng GitOps

- Script bootstrap: kind (tắt CNI mặc định và kube-proxy) → Gateway API CRD → Cilium → Argo CD. Cilium phải có trước vì không có CNI thì pod Argo CD không chạy được; sau đó Argo CD nhận quản lý luôn Cilium. ✅
- Phần còn lại đi qua Git, theo sync wave: cert-manager, Vault + VSO, CloudNativePG, MLflow, kube-prometheus-stack, metrics-server. ✅
- Cilium Gateway chạy chế độ `hostNetwork`, map port ra Windows qua `extraPortMappings` của kind. Dùng chung một Gateway, vì ở chế độ này mỗi Gateway chiếm một port. ✅
- Vault chạy 1 replica, lưu bằng Raft. Script lo việc init, unseal và nạp secret ban đầu; unseal key và root token để ngoài Git. ✅
- Bucket R2 cho artifact của MLflow, tạo trong repo Terraform. ✅
- Credential của R2 lấy từ Vault, mỗi ứng dụng một token. Token admin đang dùng ở local không đưa vào cluster. ✅
- **Xong khi:** xóa cluster rồi dựng lại bằng một script + Argo CD; MLflow lưu được artifact vào R2; không có secret nào trong Git. ✅
- **Lưu ý:** Vault bị khóa (sealed) mỗi lần pod restart, tức là mỗi lần bật lại máy phải chạy script unseal. Production thường dùng auto-unseal qua KMS của cloud.

### Phase 3: Pipeline trong cluster

**Mục tiêu:** những lệnh bạn đang tự gõ sẽ tự chạy trong cluster, đúng giờ, và tự dừng khi có gì đó sai.

| Phần | Làm gì | Lệnh bạn đã biết | Trạng thái |
|---|---|---|---|
| 1. Model học dữ liệu mới nhất | Model đem dùng học đến phiên mới nhất đã có đáp án; điểm vẫn chấm trên 2022–2025 | `train` | ✅ |
| 2. Quality gate | Kiểm tra version vừa train trước khi được làm `champion` | `gate` (mới), `promote` | ✅ |
| 3. Đóng gói | CI build image chứa code, scan lỗ hổng, push lên GHCR theo digest | không có | ✅ |
| 4. Luồng hằng ngày | Chiều tối mỗi ngày giao dịch: tải giá, kiểm tra, tính feature, dự đoán | `ingest` → `validate` → `features` → `predict` | ✅ |
| 5. Luồng hằng tuần | Cuối tuần: chụp lại dữ liệu, train, đưa qua gate | `dvc add`, `dvc push` → `train` → `gate` | ✅ |
| 6. Chạy bù (backfill) | Máy tắt mấy ngày thì lần chạy kế tiếp tự dự đoán luôn các phiên bị thiếu | `backfill` (mới) | ✅ |

Hết Phase 3, việc còn lại của bạn là đọc kết quả, xử lý khi pipeline dừng, và quyết định có `promote` hay không. Sang Phase 4, quyết định đó thành một pull request.

**Phần 2, quality gate.** Gate trả lời ba câu hỏi về một version:

- **Công thức có đủ tốt không?** Điểm phải cao hơn baseline và không kém `champion`.
- **Chính model này có bị hỏng không?** Điểm chấm cho công thức, nên một model hỏng vẫn có thể mang điểm đẹp. Gate phải chạy thử chính nó: nhận đúng các cột, dự đoán ra số hợp lý.
- **Có đủ mới và truy được nguồn gốc không?** Học đến ngày không cũ hơn `champion`, từ code đã commit.

Không qua gate thì `promote` từ chối. Ghi chú: [notes/quality-gate.md](notes/quality-gate.md).

**Phần 3, đóng gói.** Trong image không có thư mục `.git`, nên commit phải được ghi vào image lúc build. Nếu không, model train trong cluster sẽ không truy được về code.

**Phần 4, luồng hằng ngày.**

- Argo Workflows chạy lúc 19:00 giờ Việt Nam, từ thứ Hai đến thứ Sáu. Bước đầu tiên hỏi lịch giao dịch của DNSE và dừng nếu sàn nghỉ.
- `ingest` đòi đủ giá hôm nay của mọi mã, thiếu thì chờ và thử lại. Lệnh `validate` không thấy được trường hợp mọi mã cùng thiếu một phiên.
- Giá, feature và dự đoán của mỗi phiên ghi vào một thư mục riêng trong bucket R2 `stock-prediction-daily`, không qua DVC. Chạy lại thì ghi đè đúng thư mục đó.

Ghi chú: [notes/daily-pipeline.md](notes/daily-pipeline.md).

**Phần 5, luồng hằng tuần.**

- 9:00 sáng thứ Bảy. Trước khi train, dữ liệu được cất vào R2 bằng DVC, còn hash của nó nằm trong một commit riêng có tag `data-<ngày>-<commit>`. Commit này không nằm trên `main`. MLflow ghi nó vào model, nên từ model tìm lại được cả code lẫn dữ liệu.
- Pipeline dừng ở `gate`. Từ Phase 4, phần 6 nó đi thêm một bước: mở pull request để bạn quyết định.
- Các bước này cần Git và DVC, nên chạy bằng một image thứ hai, build từ cùng một Dockerfile. Image dùng để dự đoán không phải mang theo chúng.

Ghi chú: [notes/weekly-pipeline.md](notes/weekly-pipeline.md).

**Phần 6, chạy bù.**

- Không có pipeline riêng. Một lần tải giá đã có đủ mọi ngày, nên pipeline hằng ngày tự bù hết các phiên thiếu ở những bước cuối, sau khi dự đoán hôm nay đã lưu xong.
- Mỗi phiên bù dùng version là `champion` của đúng tối hôm đó, ghi trong tag `champion_since`. `champion` hôm nay đã học giá của những ngày sau phiên đó, dùng nó là leakage.
- Lỡ lịch thì Grafana hiện cảnh báo `PipelineDidNotRun`.

Ghi chú: [chạy bù](notes/daily-pipeline.md#chạy-bù-backfill).

**Xong khi:** pipeline tự chạy theo lịch, chạy bù được các phiên bị thiếu, model kém hoặc hỏng bị gate chặn. ✅ Lần chạy đầu tiên theo lịch trên cluster thật là 19:00 thứ Hai 28/12/2026.

### Phase 4: Serving và đưa model lên production

**Mục tiêu:** ai cần dự đoán thì gọi API là có ngay. Đổi model hay quay về bản cũ đều là một pull request.

| Phần | Làm gì | Trạng thái |
|---|---|---|
| 1. Model server | Model chạy thành một service: gửi 18 feature vào, nhận dự đoán. KServe quản lý | ✅ |
| 2. Kho feature online | Pipeline hằng ngày chép thêm feature và dự đoán vào PostgreSQL, để tra một mã trong vài mili giây | ✅ |
| 3. API | FastAPI: nhận mã cổ phiếu, lấy feature, gọi model server, ghi lại từng lần dự đoán | ✅ |
| 4. Promote bằng Git | Hai môi trường `staging` và `prod`. Version đang chạy nằm trong Git, `champion` trên MLflow đi theo nó | ✅ |
| 5. Canary | Model mới nhận 10% lượt gọi trước. So độ trễ, lỗi và dự đoán của hai bản, rồi lên 100% hoặc quay lại | ✅ |
| 6. Pipeline mở pull request | Model qua gate thì pipeline hằng tuần tự mở PR. Việc của bạn chỉ còn đọc và merge | ✅ |

**Phần 1, model server.**

- Không dùng runtime LightGBM có sẵn của KServe. Nó chạy LightGBM 4.6 trong khi ta train bằng 4.7, chỉ đọc file `.bst`, và vẫn dự đoán khi một feature bị trống hoặc bị gõ thừa. Ta khai báo `ServingRuntime` riêng, chạy bằng chính image đã train model.
- KServe lấy model từ registry của MLflow theo số version, ví dụ `mlflow://vn30-return-5d/5`. Version chưa qua gate thì bị từ chối.
- Đầu vào thiếu, thừa hoặc sai kiểu thì báo lỗi, không dự đoán.

Ghi chú: [notes/model-server.md](notes/model-server.md).

**Phần 2, kho feature online.**

- R2 là bản gốc, PostgreSQL là bản sao. Bước `materialize` chỉ chép một chiều.
- Mỗi lần chạy, nó chép mọi phiên mà PostgreSQL chưa có. Database hỏng hay bị xóa thì lần sau tự đầy lại, nên không cần backup.
- Feature lưu chính xác từng bit, để API ở phần 3 và pipeline cho ra cùng một dự đoán.

Ghi chú: [notes/online-store.md](notes/online-store.md).

**Phần 3, API.**

- `GET /predictions/BSR` đọc feature đã tính sẵn từ PostgreSQL, không tự tính lại, nên không lệch với pipeline.
- Mỗi câu trả lời được ghi vào bảng `prediction_log` kèm version đã trả lời. Phase 5 dùng bảng này để kiểm tra API có nói đúng lời model không.
- Mã đã rời rổ VN30 thì trả 404, không dùng feature cũ để đoán.
- API gọi model qua Gateway, để phần 5 chia lượt gọi giữa hai version mà không phải sửa API.
- Tài khoản database của API đọc được mọi bảng nhưng chỉ ghi được vào bảng log.

Ghi chú: [notes/prediction-api.md](notes/prediction-api.md).

**Phần 4, promote bằng Git.**

- Mỗi môi trường là một dòng `version` trong repo gitops. Đưa lên hay quay về đều là một pull request.
- Ở staging, `smoke-test` hỏi server về cả 30 mã và so với kết quả khi chạy model trực tiếp. Phải trùng tuyệt đối.
- Trước khi đổi production, `check-staging` đòi version đã đạt cả gate lẫn staging. Chưa đạt thì production không đổi gì.
- `champion` chỉ chuyển sau khi production đã trả lời bằng version mới, nên pipeline và API luôn dùng cùng một model.
- Kết quả của staging được ghi cho cả version lẫn image. Đổi image thì production chờ staging thử xong; rollback version thì không phải chờ.

Ghi chú: [notes/promotion.md](notes/promotion.md).

**Phần 5, canary.**

- Bật bằng khối `canary` trong `prod.yaml`: version nào, bao nhiêu phần trăm. Lên 100% hay dừng là một pull request nữa, do người quyết định.
- Dùng canary có sẵn của KServe. Argo Rollouts không hợp ở đây, vì nó và KServe cùng muốn quản lý một Deployment.
- Model server đếm lượt gọi, lỗi, thời gian và giá trị dự đoán theo từng version. Trang <http://grafana.localhost/d/canary> đặt hai version cạnh nhau.
- `champion` ở lại bản chính trong suốt thời gian thử.

Ghi chú: [notes/canary.md](notes/canary.md).

**Phần 6, pipeline mở pull request.**

- Bước `propose` sau `gate` so version mới với `champion` bằng lời: điểm lệch có phải nhiễu không, hai bản xếp hạng giống nhau bao nhiêu, code nào đã đổi.
- Một pull request đổi cả staging lẫn production. Production vẫn chờ staging đạt.
- Pipeline dùng một GitHub App chỉ thấy repo gitops. Luật trên GitHub không cho nó merge, tự duyệt hay ghi thẳng vào `main`.
- Có version mới hơn thì pull request cũ tự đóng.

Ghi chú: [notes/weekly-pipeline.md](notes/weekly-pipeline.md#đọc-pull-request).

**Lưu ý khi sửa phần canary**, đo với KServe 0.21.0 và Cilium:

- Predictor chính không đặt `name`. Nếu tên đổi theo version, KServe xóa pod cũ trước khi pod mới sẵn sàng: đổi version tốt thì gián đoạn 8 giây, chọn nhầm version hỏng thì sập hẳn.
- Canary bắt buộc dùng `predictor.model`. Khai báo `containers` trực tiếp thì webhook từ chối.
- Phần canary phải ghi rõ `model.name: kserve-container`, và không được có `maxReplicas`.
- Mọi địa chỉ qua Gateway đều bị chia lượt, kể cả địa chỉ có `-predictor`. Muốn hỏi riêng bản chính thì gọi Service `vn30-return-5d-predictor` trong cluster.
- Canary không bật lên được thì không nhận lượt nào. Pod đang chạy mà chết thì các lượt chia cho nó bị 503 tới khi nó chạy lại; API hỏi lại một lần.
- Annotation trên InferenceService bị chép xuống pod, nên sửa nó là pod khởi động lại.
- KServe tự tạo HPA nên cần metrics-server.

**Lưu ý chung:**

- Trước Phase 4 chưa có gì đọc dự đoán, nên Phase 3 chỉ ghi vào R2.
- Độ trễ không nằm trong quality gate ở Phase 3, vì lúc đó chưa có API để đo.

**Xong khi:** đưa model mới lên và rollback chỉ bằng Git; canary chia traffic đúng tỉ lệ.

### Phase 5: Giám sát và train lại

**Mục tiêu:** biết khi nào model không còn đáng tin, trước khi phải trả giá vì nó.

| Phần | Làm gì | Trạng thái |
|---|---|---|
| 1. Chấm điểm dự đoán | Mỗi tối, phiên nào vừa có đáp án thì chấm, theo từng version. Trang Grafana cho thấy điểm và điểm đó đáng tin đến đâu | ✅ |
| 2. Giữ lại những gì API đã trả lời | Chép `prediction_log` sang R2, vì PostgreSQL không có backup. Kiểm tra API và pipeline có nói cùng một con số không | ✅ |
| 3. Phát hiện drift | So feature mỗi tối với dữ liệu mà model đã học, và vẽ báo cáo Evidently để xem kỹ từng feature | ✅ |
| 4. Cảnh báo | Drift, dữ liệu cũ, API chậm hoặc lỗi. Cảnh báo nào cũng phải có việc để làm | ✅ |
| 5. Train lại khi cần | Đo xem train sớm có giúp gì không, rồi mới quyết định có tự động hóa hay không | ✅ |
| 6. Tập xử lý sự cố | Bạn chỉ nhận được triệu chứng, tự tìm nguyên nhân | Đang làm, xong 1 |

**Vì sao cần drift khi đã có điểm?** Điểm đến quá muộn. Đáp án của một dự đoán chỉ có sau 5 phiên, và đo trên 992 phiên của 2022–2025 thì phải gom khoảng 120 phiên, tức nửa năm, điểm mới bắt đầu đáng tin. Drift nhìn vào đầu vào, nên thấy được ngay trong ngày.

**Phần 1, chấm điểm dự đoán.**

- Bước `score` ở cuối pipeline hằng ngày so mọi dự đoán cũ với giá thật, bằng đúng công thức của `evaluate`.
- Mỗi tối nó chấm lại từ đầu, nên không sót phiên nào, và giá bị sửa thì điểm tự sửa theo.
- Phiên mà model có thể đã học đáp án thì không được chấm.
- Trang <http://grafana.localhost/d/model> đặt điểm cạnh khoảng thường gặp, và ghi `too early` khi chưa đủ phiên.

Ghi chú: [notes/scoring.md](notes/scoring.md).

**Phần 2, giữ lại những gì API đã trả lời.**

- Bước `save-answers` chép `prediction_log` sang R2, mỗi ngày một file. File chỉ được thêm dòng, nên database bị xóa rồi dựng lại cũng không làm mất câu cũ.
- Bước `check-answers` tính lại từng câu bằng đúng version đã trả lời, trên feature của R2. Lệch một câu cũng là có nguyên nhân, vì cùng đầu vào thì model luôn ra cùng một số.
- Nó không thấy feature sai từ gốc: khi đó cả hai bên cùng sai. Việc đó để phần 3.

Ghi chú: [notes/skew.md](notes/skew.md).

**Phần 3, phát hiện drift.**

- `train` cất bản data đã học (`reference.parquet`) cạnh model trong MLflow. Mốc so sánh phải là bản đã cất: tính lại lịch sử bằng code đang lỗi thì hai bên cùng sai và lại khớp nhau.
- Bước `check-drift` đo khoảng cách Wasserstein của từng feature mỗi tối. Giới hạn lấy từ chính các phiên đã học, vì ngưỡng mặc định của Evidently báo động 246 trên 246 tối.
- Drift chỉ báo tin, không làm pipeline dừng lại.
- Con số hằng tối do code của project tính, không phải Evidently: bản mới nhất của Evidently (0.7.23) chưa chạy được với pandas 3.1. Evidently chạy trong image riêng (`reports/`), chỉ để vẽ báo cáo với đúng giới hạn của ta: <http://evidently.localhost>.
- Phép kiểm tra không thấy con số sai mà trông bình thường, ví dụ một feature bị đảo dấu. Việc đó là của test.

Ghi chú: [notes/drift.md](notes/drift.md).

**Phần 4, cảnh báo.**

- Chín cảnh báo trên trang đầu của Grafana. Mỗi cái dẫn tới một mục trong ghi chú, nói phải làm gì.
- Drift tách làm hai, vì cách xử lý ngược nhau: vượt giới hạn hơn 1,5 lần là lỗi, kêu ngay; vượt nhẹ trong 3 của 5 tối gần nhất là thị trường đổi. Ngưỡng do bạn chọn, sau khi thử trên 10 năm.
- Feature có hạn dùng: đến phiên kế tiếp theo lịch của DNSE. Nhờ vậy cuối tuần và Tết không kêu nhầm.
- Mất số liệu thì cảnh báo im lặng, nên có một cảnh báo riêng cho việc mất số liệu.
- Cảnh báo thứ tám, hai bảng của online store lệch nhau, được thêm sau sự cố đầu tiên ở phần 6.

Ghi chú: [notes/alerts.md](notes/alerts.md).

**Phần 5, train lại khi cần.**

- Dự định ban đầu là tự train ngay khi có drift. Đo trước khi làm thì thấy không có lợi: model cũ một năm không kém hơn model vừa train, kể cả sau các đợt thị trường biến động mạnh.
- Vì vậy bạn quyết định không làm phần tự động. Lịch thứ Bảy vẫn giữ. Cần gấp thì tự chạy pipeline hằng tuần bằng một lệnh.

Ghi chú: [notes/weekly-pipeline.md](notes/weekly-pipeline.md#bao-lâu-thì-model-cũ-đi).

**Phần 6, tập xử lý sự cố.** Bạn chỉ được biết triệu chứng, và tự tìm ra nguyên nhân. Mỗi sự cố xong thì có một biên bản: triệu chứng, nguyên nhân, cách tìm ra, cách ngăn lần sau.

- Sự cố 1: API đọc một phiên không có thật. Từ đó database từ chối feature mà pipeline chưa dự đoán.
- Sự cố 2: bản tin và app nói ngược nhau, vì có người đổi `champion` bằng tay. Từ đó pipeline chỉ đoán bằng version đã duyệt trong Git.

Ghi chú: [notes/incidents.md](notes/incidents.md).

**Thêm sau: giải thích một dự đoán, và thử làm model tốt hơn.** Lệnh `explain` tách một con số thành phần của từng feature. Thử 10 cách học khác từ giá thì không cách nào hơn rõ ràng, nên giữ nguyên model.

Ghi chú: [notes/explain.md](notes/explain.md), [notes/better-model.md](notes/better-model.md), [notes/is-it-better.md](notes/is-it-better.md) và [notes/feature-change.md](notes/feature-change.md).

**Xong khi:** bơm dữ liệu lệch vào thì có cảnh báo, và bạn tìm ra nguyên nhân của một sự cố chỉ từ triệu chứng.

### Phase 6: Hardening ✅

**Phần 1, model card.** ✅ Mỗi version trên MLflow có một trang mô tả: dùng vào việc gì, không được dùng vào việc gì, học từ dữ liệu nào, điểm bao nhiêu. Phần chữ do người viết, số liệu do `train` tự điền.

Ghi chú: [notes/model-card.md](notes/model-card.md).

**Phần 2, chỉ chạy image có chữ ký.** ✅ CI ký mọi image nó build từ `main`. Kyverno từ chối image của project mà không có chữ ký đó. Nhờ vậy số dự đoán luôn đến từ code đã qua review và test, không phải từ một image build trên máy ai đó.

**Phần 3, quyền tối thiểu.** ✅

- Luật mạng: database, MLflow, Vault, API và model server chỉ nhận kết nối từ những nơi cần dùng chúng. Người dùng máy này vẫn mở được trang MLflow, nên `champion` vẫn có thể bị đổi tay; khi đó pipeline dừng lại thay vì gửi đi số sai.
- Token R2 của MLflow chỉ còn mở được bucket của nó.
- Pipeline hằng tuần đẩy tag dữ liệu bằng token của GitHub App. Token sống một giờ và không đẩy được vào `main`. Trước đó nó dùng một khóa SSH không bao giờ hết hạn, sửa được cả `main`; khóa đó đã xóa.

Không làm: Vault cấp tài khoản Postgres có thời hạn. Luật mạng đã chặn người lạ tới database, còn cách đó khiến API phụ thuộc thêm vào Vault.

**Phần 4, chịu được hỏng hóc.** ✅ Mất một pod bất kỳ thì API vẫn trả lời, trừ gateway: mất khoảng một giây vì cluster chỉ có một máy.

Ghi chú: [notes/failures.md](notes/failures.md).

**Xong khi:** image chưa ký bị từ chối; xóa pod bất kỳ mà API vẫn chạy.

**Đến đây đã là một project hoàn chỉnh để đưa vào portfolio. Phase 7 và 8 là mở rộng.**

### Phase 7: Feast ✅

- Cho 18 feature chạy qua Feast trên máy, bên cạnh bản tự làm, rồi so hai bên. Cluster không đổi.
- Học ba ý: ghép đúng thời điểm, giá trị cũ dùng được bao lâu, và mỗi model một danh sách feature.
- **Xong khi:** kết quả giống hệt bản tự làm, và viết được một đoạn nhận xét có đáng dùng không.

**Kết luận:** không chuyển sang Feast. Con số giống hệt, mà project chỉ có một nguồn dữ liệu và một model.

Ghi chú: [notes/feast.md](notes/feast.md).

### Phase 8: RAG và LLMOps ✅

Hỏi "vì sao mã X biến động", nhận câu trả lời lấy từ tin tức, có nguồn. LLM giải thích, không dự đoán giá.

| Phần | Nội dung | Trạng thái |
|---|---|---|
| 1. Tin tức | Lưu tin từ RSS mỗi giờ vào R2 | ✅ |
| 2. Bộ đề | 36 câu hỏi có đáp án, và cách chấm | ✅ |
| 3. LLM trả lời | Hai model thi trên bộ đề, chọn theo điểm | ✅ |
| 4. CI chặn | Pull request làm giảm điểm thì không qua | ✅ |
| 5. Vận hành | Chạy mỗi tối, lưu vết từng câu trả lời, từ chối trả lời khi tin cũ | ✅ |
| 6. Vòng cải tiến | Câu sai được đánh dấu trên trace, thành câu hỏi mới, rồi mới sửa prompt | ✅ |

**Xong khi:** câu trả lời có nguồn đúng, và prompt làm giảm điểm thì CI chặn.

Ghi chú: [notes/llm-explanations.md](notes/llm-explanations.md).

## 7. Rủi ro

| Rủi ro | Cách xử lý |
|---|---|
| Nguồn giá miễn phí bị chặn hoặc đổi API | Interface `PriceSource`, lưu snapshot raw, có bộ dữ liệu nhỏ cố định cho CI |
| Điều khoản dữ liệu | Yahoo chỉ dành cho mục đích cá nhân. Giá lấy từ API chính thức của DNSE, bằng key cá nhân. Không commit dữ liệu giá lên repo public |
| Quên unseal Vault sau khi bật máy | Script unseal, cảnh báo khi Vault sealed |
| Model không thắng baseline | Bình thường. Baseline được làm champion đầu tiên, pipeline vẫn chạy đủ |
| Hết RAM | Cài theo phase, đặt request/limit, đo sau mỗi phase |
| Gõ lệnh nhầm cluster | kubeconfig có nhiều context; mọi script chỉ định rõ `--context` |

## 8. Quyết định còn mở

- [x] Thị trường: VN30 (2026-12-23).
- [x] Dùng DVC, Cilium (CNI + Gateway), HashiCorp Vault (2026-12-23).
- [x] Repo GitHub để public (2026-12-23).
- [x] DVC remote: Cloudflare R2, vì miễn phí đến 10GB và dùng chung API với S3 (2026-12-24). Nằm ngoài cluster kind, vì cluster sẽ bị xóa và dựng lại nhiều lần, còn dữ liệu thì phải giữ.
- [x] Object storage của cả project: Cloudflare R2, thay cho SeaweedFS (2026-12-24).

## 9. Nhật ký

- 2026-12-23: lập kế hoạch.
- 2026-12-23: chốt VN30, DVC, Cilium, Vault. Thử Cilium + KServe trên cluster tạm (đã xóa) và so sánh chất lượng dữ liệu Yahoo với DNSE.
- 2026-12-23: Phase 0. Cài uv, Python 3.12, đặt giới hạn RAM cho WSL2, tạo hai repo public, khung project, pre-commit và CI (lint, test, quét secret).
- 2026-12-23: Phase 1, phần 1. Lấy dữ liệu từ DNSE, đối chiếu với Yahoo, rổ VN30 theo ngày hiệu lực. Bắt đầu dùng Cursor viết code, Claude review.
- 2026-12-23: chuyển môi trường Python sang WSL, gỡ uv khỏi Windows.
- 2026-12-23: Phase 1, phần 2. Lệnh `validate` bằng Pandera. Phá thử dữ liệu theo 8 kiểu: bắt được 5, lọt 3 (đã ghi vào ghi chú).
- 2026-12-23: Phase 1, phần 3. Lệnh `features`. Cài thử 5 kiểu leakage, test bắt được cả 5. Thị trường chung tính bằng trung bình các mã, vì chuỗi VN-Index của DNSE thiếu phiên. Mã ngừng giao dịch để chuyển sàn không có feature cho đến khi đủ 61 phiên liên tục.
- 2026-12-23: Phase 1, phần 4. Lệnh `evaluate`. Không baseline nào có sai số thấp hơn "giá đứng yên"; Ridge có Rank IC 0,034, là mốc cho LightGBM.
- 2026-12-23: Phase 1, phần 5. Ghi mọi lần đánh giá vào MLflow. MLflow server mặc định tốn khoảng 2,6GB RAM; đặt `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` thì còn 0,5GB, nhớ dùng ở Phase 2.
- 2026-12-24: Phase 1, phần 6. Model registry với ba lệnh `train`, `promote`, `predict`. Tạm dùng Ridge làm model đầu tiên; LightGBM sẽ thay sau.
- 2026-12-24: Phase 1, phần 7. Pipeline bằng DVC. Quay về dữ liệu cũ thì ra đúng hash và điểm cũ. Đã thử push/pull với SeaweedFS chạy bằng Docker; chưa chọn nơi đặt remote chính thức.
- 2026-12-24: chọn Cloudflare R2 làm DVC remote, tạo repo `stock-prediction-terraform`. Terraform không tạo API token, để không phải cấp cho nó quyền tạo token và để secret không nằm trong state.
- 2026-12-24: DVC remote chạy trên Cloudflare R2. Clone mới, không có cache, `dvc pull` lấy về đủ dữ liệu và đúng hash.
- 2026-12-24: dùng Cloudflare R2 làm object storage cho cả project, bỏ SeaweedFS khỏi kế hoạch.
- 2026-12-24: chuyển sang DNSE OpenAPI chính thức. DNSE chỉ nhận mỗi chữ ký một lần, nên khi thử lại phải ký lại.
- 2026-12-24: Phase 1, phần 8. LightGBM và Optuna. Chia lịch sử thành ba: dò tham số 2018–2021, so model 2022–2025, holdout từ 2026. Rank IC của LightGBM là 0,042, Ridge 0,018; sai số của cả hai vẫn không thấp hơn "giá đứng yên". Sửa cách chấm Rank IC: ngày đoán mọi mã giống nhau tính 0 điểm, vì Optuna từng lợi dụng chỗ này.
- 2026-12-24: Phase 1, phần 9, và hết Phase 1. Backtest 2022–2025: LightGBM lãi 28,6%/năm sau phí, mua đều cả rổ 11,3%, nhưng phần lớn đến từ năm 2025 và danh sách mã bị survivorship bias. Kiểm tra một lần trên 2026: Rank IC −0,005, lỗ 15,2%/năm so với 12,2%. Đi tiếp với model này, vì mục tiêu là hệ thống quanh nó.
- 2026-12-24: Phase 2, phần 1. Dựng cluster bằng một lệnh `./bootstrap/up.sh` trong repo gitops: kind, Gateway API, Cilium, Argo CD, rồi Argo CD quản lý lại tất cả. Xóa cluster rồi dựng lại mất khoảng 3 phút, tốn 1,4–2,1GB RAM.
- 2026-12-24: Phase 2, phần 2. cert-manager, Vault (Raft, TLS bằng CA nội bộ) và Vault Secrets Operator. Mỗi namespace chỉ đọc được `secret/<namespace>/*`. `./bootstrap/up.sh` lo cả init lẫn unseal, và chạy lại sau mỗi lần bật máy.
- 2026-12-24: giữ CloudNativePG, không dùng database của Cloudflare: D1 không chạy được với MLflow, còn PlanetScale Postgres mua qua Cloudflare thì mất phí. Database sẽ được backup lên R2.
- 2026-12-25: Terraform chạy trong GitHub Actions: `plan` trong PR, `apply` khi merge, kiểm tra lệch mỗi sáng. Pipeline không bao giờ xóa tài nguyên. PR chỉ có token chỉ-đọc, vì repo public.
- 2026-12-25: Phase 2, phần 3. MLflow chạy trên cluster, với PostgreSQL (CloudNativePG) và bucket R2 thật. Token R2 của MLflow đang đọc được cả các bucket khác, sẽ giới hạn lại sau.
- 2026-12-25: Phase 2, phần 4. Database của MLflow được backup lên bucket `stock-prediction-postgres`: thay đổi lên R2 trong 5 phút, mỗi ngày một bản đầy đủ lúc 20:00, giữ 30 ngày. Đã thử trên cluster riêng: xóa cả cluster rồi restore về một thời điểm, run, phiên bản và `champion` đều đúng. Khi backup ngừng, Argo CD vẫn xanh, nên phần monitoring phải có cảnh báo `ContinuousArchiving`. Một Application dùng CRD của Application khác có thể sync trước và chỉ tự thử lại 5 lần; lần này qua ở lần cuối, nên phần sau cần đặt `retry` rõ ràng.
- 2026-12-25: Phase 2, phần 5. Monitoring: Prometheus, Alertmanager, Grafana (http://grafana.localhost, không cần đăng nhập) và metrics-server. Có cảnh báo riêng khi Vault bị khóa, backup database ngừng hoặc quá cũ, ứng dụng lệch khỏi Git, chứng chỉ không được gia hạn; đã gây sự cố thật trên cluster riêng để thử. Cảnh báo chỉ hiện trong Grafana, chưa gửi đi đâu. Tốn thêm khoảng 0,7–0,9GB RAM. Mọi Application tự thử lại khoảng nửa giờ khi sync lỗi.
- 2026-12-25: Phase 3, phần 1. Model đăng ký được học đến phiên mới nhất đã có đáp án (18/12/2026 thay vì 24/12/2025); điểm vẫn chấm trên 2022–2025. Vì vậy train lại với cùng công thức thì điểm không đổi, và điểm không phát hiện được một model hỏng. Quality gate phải kiểm tra chính model đó.
- 2026-12-25: Phase 3, phần 2. Lệnh `gate` kiểm tra bảy điều trước khi một version được làm `champion`; `promote` từ chối version chưa đạt. Thử với dữ liệu thật: model học từ đáp án sai đơn vị vẫn có Rank IC 0,0417 như model khỏe, nhưng bị chặn vì đoán từ −232% đến +149%. Không so thứ hạng dự đoán với `champion` như dự định, vì đổi công thức thì thứ hạng khác đi là bình thường.
- 2026-12-25: Phase 3, phần 3. CI build image, chạy trọn pipeline bằng giá giả trong image đó, quét lỗ hổng bằng Trivy, rồi push lên GHCR khi merge. Commit được ghi vào image lúc build. `predict` chạy từ image cho kết quả giống hệt chạy ở local. Trivy chỉ chặn lỗ hổng đã có bản vá; hiện còn 54 lỗ hổng mức cao chưa có bản vá, gần hết thuộc hệ điều hành Debian.
- 2026-12-25: Phase 3, phần 4. Pipeline hằng ngày chạy trên cluster, cho ra đúng dự đoán của lệnh gõ tay, khớp cả 30 mã. Lần chạy đầu dừng ở bước cuối vì token R2 chỉ có quyền đọc; sửa quyền xong thì bước đó tự thử lại và thành công. Hai lỗi chỉ lộ ra khi chạy thử: Argo CD báo `Synced` nhưng không nhận ra thay đổi trong workflow khi dùng `ServerSideApply`, và Argo Workflows phải hỏi registry nếu manifest không ghi rõ `command`. Tối hôm đó giá SAB trong quá khứ bị tính lại, đúng lý do phải tải lại toàn bộ lịch sử mỗi ngày.
- 2026-12-26: Phase 3, phần 5. Pipeline hằng tuần chạy trên cluster, cho ra version 5 và đạt gate. Dựng lại model chỉ từ tag dữ liệu thì được file giống hệt từng byte. `rank_ic` là 0,0398 thay vì 0,0417 dù không đổi công thức: SAB chia cổ tức nên lịch sử giá bị nhân lại, và chỉ phần làm tròn cũng đủ làm cây quyết định khác đi. Thử 120 lần chia cổ tức ngẫu nhiên, điểm lệch khoảng 0,0017 mỗi lần, nên giữ mức cho phép 0,005 của gate.
- 2026-12-26: Phase 3, phần 6, và hết Phase 3. Pipeline hằng ngày tự bù các phiên bị thiếu. Ban đầu định chạy lại pipeline cho từng ngày; bỏ cách đó vì giá và feature của mọi ngày đã có trong lần tải mới nhất, chỉ dự đoán là theo từng phiên. Thử trên cluster riêng: thiếu bốn phiên, có đổi `champion` ở giữa, dự đoán bù giống hệt dự đoán tính từ dữ liệu bị cắt tại từng phiên.
- 2026-12-26: Phase 4, phần 1. Version 5 chạy thành service bằng KServe, mỗi lượt gọi khoảng 6 ms, dự đoán trùng tuyệt đối với `predict`. Đổi version trong lúc gọi liên tục: 243/243 lượt thành công. Chọn nhầm version không qua gate: bản cũ vẫn trả lời 221/221 lượt. Cách đặt tên predictor theo version như dự định ban đầu lại làm sập service, chỉ lộ ra khi thử. Cursor viết phần lớn code, Claude review và thử.
- 2026-12-26: Phase 4, phần 2. Đọc một dòng BSR từ R2 mất khoảng 1,4 giây, từ PostgreSQL khoảng 0,3 mili giây. Thử trên cluster riêng: xóa hẳn database giữa lúc pipeline chạy, dựng lại thì nó tự nạp đủ sau khoảng một phút; 150 dòng khớp tuyệt đối với file trên R2. Một phiên cũ bị hỏng ban đầu chặn luôn phiên hôm nay, nên đổi thứ tự: phiên hôm nay chép trước.
- 2026-12-26: Phase 4, phần 3. API trả lời trong khoảng 12 mili giây, cả 30 mã trùng tuyệt đối với model gọi trực tiếp. Thử trên cluster riêng: xóa hẳn database lúc API đang chạy, dựng lại thì API tự nối lại và tự tạo lại bảng log, không cần khởi động lại.
- 2026-12-26: Phase 4, phần 4. Thử trên cluster riêng, gọi liên tục trong lúc đổi: đưa version mới lên 899/899 lượt được trả lời, rollback mất 28 giây và 676/676 lượt được trả lời. Version bỏ qua staging bị chặn; khi staging đạt, production tự đi tiếp. Đổi tên một feature thì `smoke-test` trượt và ghi đúng tên feature. Một test do Cursor viết lặp vô hạn vì đồng hồ giả không chạy, phát hiện khi review.
- 2026-12-26: Phase 4, phần 5. Canary bằng KServe và trang Grafana so sánh hai version. Thử trên cluster riêng với canary 10%: 887/113 trên 1000 lượt; bật canary 900/900, lên 100% 700/700, quay về 900/900 lượt được trả lời. Image mới giờ cũng phải đạt ở staging. Ba chỗ chỉ lộ ra khi thử: `smoke-test` có thể chấm nhầm server cũ khi chỉ đổi image, `promote` chờ mãi nếu canary nhận phần lớn lượt gọi, và trung bình của dự đoán tính sai trên Prometheus vì có số âm nên trang dùng trung vị.
- 2026-12-27: Phase 4, phần 6, và hết Phase 4. Pipeline hằng tuần chạy trên cluster, ra version 8, tự mở pull request và tự đóng pull request của version 7. Thử bằng chính key của GitHub App: merge, tự duyệt, ghi vào `main`, tắt luật đều bị GitHub từ chối. Đổi image trong lúc gọi liên tục: 1240/1240 lượt được trả lời. Đo 59 cặp model cách nhau một tuần: thứ tự xếp hạng thường giống nhau 0,98, dưới 0,8 chỉ 1 trên 20 tuần.
- 2026-12-27: Phase 5, phần 1. Bước `score` chấm dự đoán khi đã có giá thật. Cho nó chấm lại 992 phiên của 2022–2025 thì `rank_ic` trùng tuyệt đối với `evaluate` (0,041709). Đo được vì sao phải kiên nhẫn: model vẫn tốt mà trung bình 20 phiên ra số âm tới 37% số lần, 120 phiên còn 10%. Grafana đọc database bằng tài khoản riêng, chỉ xem được dự đoán và điểm. Phiên đầu tiên có đáp án là 25/12, vào tối 04/01/2027.
- 2026-12-27: Phase 5, phần 2. Những gì API trả lời được chép sang R2 mỗi tối, và từng câu được tính lại để so với pipeline. Chạy trên 3156 câu thật thì tìm ra đúng một câu sai: FPT, +2,57% thay vì +0,43%, là câu API trả lời trong lúc làm bài 12. Tài khoản của pipeline chỉ đọc được bảng log, không sửa được.
- 2026-12-27: Phase 5, phần 3. Mỗi tối feature được so với bản data mà model đã học, cất lúc train. Giới hạn lấy từ 2676 phiên cũ: 30 phiên vượt trong 10 năm, gần một nửa là Covid, đều chỉ 1,0 đến 1,2 lần; lỗi nhân 100 thì vượt 36 lần. Trang Evidently vẽ từng feature. Tìm ra chỗ mù khi thử: đảo dấu `ret_5` thì không feature nào bị báo, chỉ test bắt được. Đổi image trong lúc gọi liên tục: 462/462 lượt được trả lời.
- 2026-12-27: Phase 5, phần 4. Bảy cảnh báo về model và dữ liệu, cái nào cũng nói phải làm gì. Đã gây sự cố trên cluster để thử: 5 cái kêu đúng và tắt khi sửa xong; `ApiSlow` và `ModelNotMeasured` mới thử bằng test. Gài 20 lỗi vào các quy tắc thì test bắt được cả 20. Chỉ lộ ra khi lên cluster: operator của PostgreSQL tự thêm một dòng cấu hình, làm Argo CD báo lệch mãi. Đổi image trong lúc gọi liên tục: 1357/1357 lượt được trả lời.
- 2026-12-27: Phase 5, phần 5. Train 2018 model, mỗi tối của 2018–2025 một cái, để xem model cũ đi nhanh thế nào. `rank_ic` trên 2022–2025: vừa train 0,036, cũ một tuần 0,035, cũ một năm 0,043; chênh lệch là nhiễu. Trong 5 lần `MarketChanged` sẽ kêu trước 2026, model đã học các phiên lạ tốt hơn 2 lần và kém hơn 3 lần. Nên không làm train tự động khi có drift.
- 2026-12-27: Phase 5, phần 6, sự cố 1: API trả lời bằng feature của một phiên không có thật, do có người ghi tay vào online store. Không cảnh báo nào kêu, vì cảnh báo đọc bảng `predictions` còn API đọc bảng `features`. Tìm ra nhờ `session` trong câu trả lời. Đã thêm hai lớp: database từ chối feature không có dự đoán, và cảnh báo `StoreTablesDiffer`. Gây lại đúng sự cố đó trên cluster thì bị từ chối; cảnh báo kêu sau 71 giây khi thử. Đổi image trong lúc gọi liên tục: 435/435 lượt được trả lời.
- 2026-12-28: lần chạy theo lịch đầu tiên của `daily` xong trong 3 phút, cả 16 bước đều đạt.
- 2026-12-28: Phase 5, phần 6, sự cố 2, và hết Phase 5. Bản tin đọc bảng `predictions`, app hỏi API, và hai bên nói ngược nhau: có người đổi `champion` trong MLflow từ 8 sang 3 trước giờ pipeline chạy. Bạn tự tìm ra trong khoảng 20 phút, bằng cách chạy lại `predict` với từng version trên cùng dữ liệu. Giờ pipeline so `champion` với `prod.yaml` trước khi đoán. Thử trên cluster với hai version lệch nhau: nó dừng ở `predict`, bảng dự đoán không đổi dòng nào. Đổi image trong lúc gọi liên tục: 845/845 và 433/433 lượt được trả lời.
- 2026-12-28: Phase 6, phần 1. Cả 8 version trên MLflow đã có model card.
- 2026-12-28: Phase 6, phần 2. Cluster chỉ chạy image của project có chữ ký của CI. Thử trên cluster riêng: image chưa ký bị từ chối, kể cả khi đổi image của pod đang chạy. Kyverno chết thì pod của project không bật mới được, còn database và pod khác vẫn bình thường; nó bật lại sau 52 giây. Luật chỉ xét pod mới hoặc pod đổi image, vì Argo còn sửa nhãn của các pod cũ, chạy image từ trước khi có chữ ký. Chạy lại cả `daily` với hai thay đổi của hôm nay: 16/16 bước đạt, bảng dự đoán giữ nguyên.
- 2026-12-28: lệnh `explain`. BSR đứng đầu vì đã giảm hơn 40% trong 60 phiên. Quy luật "giảm sâu thì bật lại" có thật ở 90 mã ngoài VN30, nhưng yếu hơn một nửa so với những gì model đã học. Thử 10 cách học khác từ giá: cách tốt nhất trên 2018–2021 (0,072 so với 0,055) chỉ bằng mức hiện tại trên 2022–2025 (0,042). DNSE có dữ liệu khối ngoại từng mã, nhưng chỉ từ 08/04/2026.
- 2026-12-28: Phase 6, luật mạng của phần 3. Pod lạ bị cả 8 đích từ chối; `daily` chạy trọn 16 bước dưới luật mới; đổi bản 903/903 lượt gọi được trả lời.
- 2026-12-28: Phase 6, phần 4. API và model ở production chạy hai pod, và API nhớ feature của phiên mới nhất để trả lời khi mất database. Xóa thật từng pod trên cluster: chỉ gateway làm mất câu trả lời, khoảng một giây. Thử tải tìm ra hai lỗi mà test không thấy, cả hai đã sửa.
- 2026-12-28: bài học về so sánh hai model. Chỉ đổi seed, `rank_ic` trên 4 năm tự nhảy từ 0,038 đến 0,048, nên chênh 0,002 không nói lên điều gì. Tiếp theo: pull request đổi model tự có bảng điểm, và `daily` cất dữ liệu khối ngoại mỗi tối.
- 2026-12-29: xong Phase 6. Pipeline hằng tuần chạy thật với token một giờ: đẩy tag `data-20261229-4e8ee6c`, train version 9 và mở pull request. Khóa SSH cũ đã xóa. `daily` có thêm bước cất dữ liệu khối ngoại, 183 phiên từ 08/04/2026. Đổi bản trên cluster: 1791/1791 lượt gọi được trả lời, số dự đoán không đổi.
- 2026-12-29: mỗi version tự nói nó cần feature nào, nên thêm hay bỏ một feature không còn làm hỏng version đang chạy. Pull request đổi model có bảng điểm từ 10 seed. Bắt đầu Phase 7: Feast cho ra đúng những con số của bản tự làm, 75.593 dòng, chênh lệch lớn nhất là 0.
- 2026-12-29: xong Phase 7. Quyết định giữ feature store tự làm, không chuyển sang Feast. Version 9 lên production, học dữ liệu đến 22/12.
- 2026-12-29: bắt đầu Phase 8. Tin tức được lưu mỗi giờ. Bộ đề 36 câu có trước khi có LLM; với cùng một model, đổi prompt đưa điểm từ 23 lên 34. CI đã chặn một prompt cố tình làm tệ đi. Workflow `explain` chạy lần đầu trên cluster: 12 mã, 9 mã có lý do. Đổi bản: 1497/1497 lượt gọi được trả lời. Bỏ pgvector vì mỗi phiên chỉ có vài trăm tin.
- 2026-12-30: xong Phase 8. Một câu trả lời bị đánh dấu sai trên trace làm lộ lỗ hổng của bộ đề. Bộ đề lên 46 câu và chặt hơn, prompt thêm một luật: 44/46. Trên 44 biến động ngoài bộ đề, số lần lấy tin cả thị trường làm lý do giảm từ 11 xuống 0.
