# Sổ tay thao tác hằng ngày

Những việc một MLOps engineer làm thường xuyên với project này, xếp theo tình huống. Đọc hết một lần, sau đó luyện ở phần [Tự thực hành](#tự-thực-hành).

Tất cả chạy trong WSL, tại `/mnt/d/Workspace/stock-prediction`. Lệnh của project luôn bắt đầu bằng `uv run`. Quên tham số thì thêm `--help`.

MLflow chạy trên cluster, nên máy phải bật cluster và đặt biến `MLFLOW_TRACKING_URI` một lần, xem [mlflow.md](mlflow.md#bật-lên).

## Bảng nhớ nhanh

| Tình huống | Lệnh chính |
|---|---|
| [1. Đầu ngày](#1-đầu-ngày-mọi-thứ-có-ổn-không) | `git pull` → `dvc pull` → `dvc status` |
| [2. Có giá mới](#2-có-giá-mới) | `ingest` → `dvc add` → `dvc repro` → `git commit` → `dvc push` |
| [3. Ra model mới](#3-ra-model-mới) | `train` → `gate` → sửa `staging.yaml` → sửa `prod.yaml` |
| [Thử trước trên 10% lượt gọi](#thử-trước-trên-một-phần-lượt-gọi) | thêm `canary` vào `prod.yaml` → <http://grafana.localhost/d/canary> |
| [4. Model mới tệ](#4-model-mới-tệ-quay-về-bản-cũ) | revert pull request của `prod.yaml` |
| [5. Pipeline báo lỗi](#5-pipeline-báo-lỗi) | đọc lỗi → `git restore` → `dvc checkout` |
| [6. Thử một ý tưởng](#6-thử-một-ý-tưởng) | nhánh mới → sửa → `dvc repro` → `compare-scores` |
| [7. Model này là gì, từ đâu ra?](#7-model-này-là-gì-từ-đâu-ra) | MLflow → **Description**; commit → `git switch --detach` → `dvc pull` |
| [8. Pipeline hằng ngày](#8-pipeline-hằng-ngày) | `argo list` → `argo get` → `argo logs` → `argo submit` |
| [9. Duyệt model mới mỗi tuần](#9-duyệt-model-mới-mỗi-tuần) | đọc [pull request](https://github.com/Hoangvu75/stock-prediction-gitops/pulls) của pipeline → merge hoặc đóng |
| [10. Hỏi model đang chạy](#10-hỏi-model-đang-chạy) | `curl .../v1/models/vn30-return-5d` |
| [11. Tra một mã](#11-tra-một-mã-trong-online-store) | <http://grafana.localhost/d/data> |
| [12. Hỏi API](#12-hỏi-api-và-xem-nó-đã-trả-lời-gì) | `curl http://api.localhost/predictions/BSR` |
| [13. Model còn đoán tốt không?](#13-model-còn-đoán-tốt-không) | <http://grafana.localhost/d/model> |
| [14. API có nói đúng lời model không?](#14-api-có-nói-đúng-lời-model-không) | <http://grafana.localhost/d/model>, ô **Different answers** |
| [15. Dữ liệu tối nay có gì lạ không?](#15-dữ-liệu-tối-nay-có-gì-lạ-không) | <http://grafana.localhost/d/model>, ô **Unusual features** |
| [16. Có cảnh báo](#16-có-cảnh-báo) | <http://grafana.localhost> → **View alert rule** → **Runbook URL** |
| [17. Vì sao mã này tăng giảm?](#17-vì-sao-mã-này-tăng-giảm) | <http://grafana.localhost/d/moves> → **open** ở cột **Trace** |

Cluster tự dự đoán mỗi tối, và mỗi thứ Bảy tự làm việc 2 cùng phần `train`, `gate` của việc 3. Phần còn lại là của bạn: quyết định dùng model nào, xử lý khi hỏng, và thử cải tiến. Bạn chỉ còn tự gõ việc 2 và 3 khi luyện tập hoặc khi thử ý tưởng mới.

## 1. Đầu ngày: mọi thứ có ổn không?

```sh
git pull                 # code mới nhất
uv run dvc pull          # dữ liệu khớp với code đó
git status               # có gì sửa dở chưa commit?
uv run dvc status        # kết quả có khớp với code và dữ liệu hiện tại?
uv run dvc status -c     # dữ liệu nào chưa đẩy lên R2?
```

Ổn nghĩa là thấy lần lượt: `working tree clean`, `Data and pipelines are up to date`, `Cache and remote 'storage' are in sync`.

## 2. Có giá mới

Chạy sau khi thị trường đóng cửa.

```sh
uv run stock-prediction ingest                    # tải giá từ DNSE
uv run dvc add data/raw/prices_dnse.parquet       # chụp lại phiên bản dữ liệu này
uv run dvc repro                                  # kiểm tra dữ liệu, tính feature, chấm điểm, mua bán thử
uv run dvc metrics diff                           # điểm có đổi không?
git commit -am "data: cập nhật giá"
git push                                          # đẩy hash lên GitHub
uv run dvc push                                   # đẩy dữ liệu lên R2
```

- `nothing to commit` nghĩa là không có phiên giao dịch mới. Dừng ở đó.
- `dvc metrics diff` thường **không in gì**, vì điểm chỉ tính trên các phiên trước 2026. Nếu điểm đổi thì giá trong quá khứ đã bị sửa. Lệch vài phần nghìn thường là do [một mã chia cổ tức](weekly-pipeline.md#vì-sao-điểm-vẫn-nhúc-nhích-một-chút). Lệch nhiều hơn thì cần tìm hiểu.
- `git push` mà quên `dvc push` giống như deploy manifest trỏ tới image chưa push.

## 3. Ra model mới

**Bước 1. Train và kiểm tra**, trong repo này:

```sh
uv run stock-prediction train                     # train LightGBM, in ra số version, ví dụ 8
uv run stock-prediction gate --version 8          # kiểm tra version đó
```

`train` từ chối chạy khi còn thay đổi chưa commit.

**Bước 2. Lên staging**, trong repo gitops:

```sh
cd /mnt/d/Workspace/stock-prediction-gitops
git switch main && git pull
git switch -c staging-8
sed -i 's/^version: .*/version: 8/' apps/model/environments/staging.yaml
git commit -am "model: version 8 to staging"
git push -u origin HEAD                           # in ra link mở pull request, mở rồi merge
```

Hoặc làm ngay trên GitHub: mở file đó, bấm hình bút chì, sửa số, rồi chọn **Create a new branch** và mở pull request.

Argo CD tự thấy thay đổi trong khoảng ba phút. Muốn nhanh hơn thì bấm **Refresh** ở `model-staging` trên <http://argocd.localhost>. Rồi đọc kết quả:

```sh
kubectl -n pipeline logs job/smoke-test           # cần thấy: version 8 passed in staging
```

**Bước 3. Lên production.** Làm lại bước 2 với `prod.yaml`. Xong thì `champion` tự chuyển sang version 8, tối nay pipeline dùng nó:

```sh
kubectl -n prod logs job/promote                  # cần thấy: champion: version 5 -> 8
```

Vì sao phải qua staging, và nó kiểm tra gì: [promotion.md](promotion.md).

### Thử trước trên một phần lượt gọi

Chưa chắc về version mới thì cho nó trả lời 10% lượt gọi trước (canary). Trong [`prod.yaml`](https://github.com/Hoangvu75/stock-prediction-gitops/edit/main/apps/model/environments/prod.yaml), giữ nguyên dòng `version`, bỏ dấu `#` ở ba dòng cuối và sửa số:

```yaml
canary:
  version: 8
  traffic: 10
```

Merge, rồi đọc trang so sánh hai bản: <http://grafana.localhost/d/canary>. Sau đó mở thêm một pull request:

| Bạn thấy | Sửa `prod.yaml` |
|---|---|
| Ổn, cho nhận hết lượt gọi | `version: 8`, và đặt lại dấu `#` cho ba dòng canary |
| Không ổn, dừng | Đặt lại dấu `#` |

Đọc từng cột thế nào: [canary.md](canary.md).

**Gate đạt thì có đưa lên không?**

| Bạn vừa làm gì | Quyết định |
|---|---|
| Chỉ có thêm giá mới | Đưa lên. `rank_ic` giống hệt hoặc lệch vài phần nghìn là bình thường, vì công thức không đổi |
| Đổi code, feature hoặc `params.yaml` | Mở MLflow, vào **Experiments** → `training`, tick run mới và run của champion, bấm **Compare**. Đưa lên khi `rank_ic` cao hơn và `mae` không tệ đi rõ rệt |

**Gate trượt thì dừng lại, đọc dòng `FAIL`:**

| Dòng `FAIL` | Thường là do |
|---|---|
| `beats baseline`, `keeps up with champion` | Công thức mới kém hơn. Nếu bạn không đổi công thức thì giá trong quá khứ đã bị sửa |
| `remembers`, `possible predictions` | Dữ liệu train bị hỏng. Kiểm tra `dvc status` và các bước tạo dữ liệu |
| `right columns` | Model và code dùng bộ feature khác nhau. Train lại bằng code hiện tại |
| `as new as champion` | Quên chạy mục 2 trước khi train |
| `traceable` | Model không được tạo bằng lệnh `train` |

Từng điều kiểm tra gì và vì sao: [quality-gate.md](quality-gate.md).

**Version không lên được?** Bản cũ vẫn chạy, nên không gấp. Một trong các log này nói lý do:

| Lệnh | Khi nào xem |
|---|---|
| `kubectl -n staging logs -l serving.kserve.io/inferenceservice=vn30-return-5d -c storage-initializer` | `model-staging` báo `Degraded`: server không bật lên được, thường vì version chưa qua gate |
| `kubectl -n pipeline logs job/smoke-test` | Server chạy, nhưng trả lời sai hoặc từ chối feature |
| `kubectl -n prod logs -l job-name=check-staging` | `model-prod` báo `OutOfSync`: version hoặc image chưa đạt ở staging |

Argo CD tự thử lại trong khoảng nửa tiếng. Quá thời gian đó thì bấm **Sync**.

## 4. Model mới tệ, quay về bản cũ

Trên GitHub, mở pull request đã đưa version mới lên `prod.yaml`, bấm **Revert**, rồi merge pull request vừa được tạo ra.

Không cần train lại, cũng không cần qua staging lại. `kubectl -n prod logs job/promote` in ra `champion: version 8 -> 5` sau khoảng nửa phút kể từ lúc Argo CD thấy thay đổi. Hãy rollback trước, tìm nguyên nhân sau.

## 5. Pipeline báo lỗi

Ví dụ `dvc repro` dừng ở bước `validate`:

```
ERROR prices failed validation:
close: greater_than(0): 1 of 78296 rows fail
  ACB 2016-01-04
ERROR: failed to reproduce 'validate'
```

Đọc từ dưới lên: **bước nào** lỗi, **luật nào** bị vi phạm, **mã và ngày nào**. Ở đây là giá đóng cửa của ACB ngày 4/1/2016 không lớn hơn 0.

Quay về dữ liệu tốt gần nhất, theo đúng thứ tự này:

```sh
git restore data/raw/prices_dnse.parquet.dvc      # hash: trỏ lại về bản tốt
uv run dvc checkout                               # dữ liệu: lấy đúng bản đó ra
uv run dvc status
```

Phải có `git restore` vì `dvc repro` đã ghi hash của dữ liệu hỏng vào file `.dvc`. Chỉ chạy `dvc checkout` thì sẽ nhận lại đúng dữ liệu hỏng.

Sau đó `ingest` lại. Nếu vẫn lỗi thì nguồn đang trả dữ liệu sai: giữ dữ liệu cũ, đừng nới luật kiểm tra cho qua.

## 6. Thử một ý tưởng

```sh
git switch -c thu/ten-y-tuong
# sửa thứ bạn muốn thử: một số trong params.yaml, hoặc một feature trong features.py
uv run dvc repro                                  # chỉ chạy lại bước bị ảnh hưởng
uv run dvc metrics diff                           # điểm tốt lên hay xấu đi?
```

Muốn dò lại tham số của model thì thay bước sửa bằng `uv run stock-prediction tune` (khoảng nửa phút, xem [optuna.md](optuna.md)). Lệnh ghi bộ tốt nhất vào `params.yaml`. Chỉ cần làm khi thêm feature hoặc model xuống phong độ, không phải mỗi ngày.

`dvc metrics diff` chỉ train một lần, nên chênh vài phần nghìn có thể chỉ là may rủi. Ví dụ đổi `num_leaves` từ 5 xuống 3: lệnh này báo `rank_ic` tăng 0,0005, còn trung bình 10 lần train lại giảm 0,0012. Muốn chắc hơn thì so 10 lần train với 10 lần train, mỗi bên khoảng 10 giây:

```sh
uv run stock-prediction seed-scores --output /tmp/cu.parquet     # trước khi sửa
# sửa, rồi uv run dvc repro
uv run stock-prediction seed-scores --output /tmp/moi.parquet    # sau khi sửa
uv run stock-prediction compare-scores /tmp/cu.parquet /tmp/moi.parquet
```

Khi mở pull request, CI cũng tự so như vậy và ghi thành bình luận. Cách đọc: [is-it-better.md](is-it-better.md#bảng-điểm-trong-pull-request).

Chưa có ý tưởng nào thì làm [bài 4](#tự-thực-hành) để tập.

Giữ lại:

```sh
uv run pytest
git commit -am "feat: mô tả thay đổi"
uv run dvc push
git push -u origin HEAD                           # rồi mở pull request trên GitHub
```

Bỏ đi:

```sh
git restore .                                     # bỏ mọi thay đổi chưa commit, không lấy lại được
uv run dvc checkout
git switch main
git branch -D thu/ten-y-tuong
```

## 7. Model này là gì, từ đâu ra?

**Dùng được vào việc gì?** Trên MLflow, mở version đó và đọc phần **Description**. Cách đọc: [model-card.md](model-card.md).

**Từ đâu ra?** Câu hỏi hay gặp khi một dự đoán trông lạ, hoặc khi có người kiểm tra.

1. Trên MLflow, mở version đó và bấm vào **Source Run**.
2. Ở dòng **Source** của run có mã commit, ví dụ `76cf62e`.
3. Dựng lại đúng code và dữ liệu lúc đó:

```sh
git fetch --tags                                  # commit do pipeline hằng tuần tạo không nằm trên main
git switch --detach 76cf62e
uv run dvc pull
uv run dvc status                                 # "up to date" là đã dựng lại đúng
```

Xem xong thì trở về:

```sh
git switch main
uv run dvc checkout
```

`git switch` chỉ đổi code. Dữ liệu chỉ đổi khi chạy `dvc pull` hoặc `dvc checkout`, nên hai lệnh luôn đi cùng nhau.

## 8. Pipeline hằng ngày

19:00 các ngày giao dịch, cluster tự tải giá, kiểm tra, tính feature và dự đoán bằng `champion`. Vì vậy đưa version mới lên production hôm nay thì tối nay pipeline dùng version đó. Từng bước làm gì và vì sao: [daily-pipeline.md](daily-pipeline.md).

**Tối qua chạy thế nào?**

```sh
argo -n pipeline list                             # các lần chạy, mới nhất ở trên cùng
argo -n pipeline get @latest                      # từng bước của lần chạy mới nhất
argo -n pipeline logs @latest | grep predict-     # bảng dự đoán
```

Hoặc xem trên <http://workflows.localhost>. Trên trang đó bạn cũng chạy được pipeline: **Workflow Templates** → chọn pipeline → **Submit**. **Resubmit** để chạy lại, **Stop** hoặc **Terminate** để dừng. Các nút **Retry**, **Delete** và **Update** bị từ chối.

**Bước nào hỏng?** Đọc log của bước đó, dòng `ERROR` gần cuối:

| Bước hỏng | Thường là do | Cách xử lý |
|---|---|---|
| `trading-day` | DNSE không trả lời, hoặc phiên đã qua | Tối cùng ngày thì chạy lại |
| `ingest` | Giá hôm nay chưa đủ, log ghi rõ thiếu mã nào | Pipeline đã tự thử lại trong một tiếng rưỡi. Chạy lại khi DNSE có giá. Nếu luôn thiếu đúng một mã, kiểm tra xem mã đó có bị ngừng giao dịch không |
| `validate` | Giá sai, log ghi rõ mã và ngày | Như [mục 5](#5-pipeline-báo-lỗi): chờ nguồn sửa rồi chạy lại, đừng nới luật cho qua |
| `predict` | `the champion is version 3, but the approved version is 8`: có người đổi `champion` bằng tay | Trên Argo CD mở `model-prod`, bấm **Sync**, rồi chạy lại pipeline. Chưa có số sai nào được ghi ra ([sự cố 2](incidents.md#2-bản-tin-và-app-nói-ngược-nhau)) |
| `predict`, lỗi khác | Chưa có `champion`, hoặc model không nhận đúng các feature hiện tại | [Mục 3](#3-ra-model-mới), hoặc rollback theo [mục 4](#4-model-mới-tệ-quay-về-bản-cũ) |
| `publish`, `published`, `publish-backfill` | `AccessDenied`: token R2 thiếu quyền ghi hoặc sai bucket | Sửa quyền của token trên Cloudflare. Nếu token đổi key thì cập nhật secret `pipeline/r2` trong Vault |
| `materialize`, `materialize-backfill` | PostgreSQL không trả lời, hoặc một phiên trên R2 bị hỏng, log ghi rõ phiên nào | Dự đoán đã nằm trên R2, không mất gì. Lần chạy sau tự chép bù. Muốn chép ngay thì xem [mục 11](#11-tra-một-mã-trong-online-store) |
| `backfill` | `no version was the champion at ...`: không biết tối hôm đó version nào là `champion` | Dự đoán hôm nay đã lưu xong, không gấp. Xem tag `champion_since` của các version trên MLflow |
| `score` | PostgreSQL hoặc MLflow không trả lời | Không gấp. Lần chạy sau chấm lại tất cả các phiên |

**Chạy lại bằng tay**, trong tối hôm đó:

```sh
argo -n pipeline submit --from workflowtemplate/daily -p session=$(date +%F) --watch
```

Chạy bao nhiêu lần cũng được, kết quả của phiên đó bị ghi đè chứ không nhân đôi.

**Máy tắt mấy ngày?** Không phải làm gì. Lần chạy kế tiếp tự dự đoán luôn các phiên bị thiếu, bằng version là `champion` của từng tối đó. Xem nó đã bù những phiên nào:

```sh
argo -n pipeline logs @latest | grep 'backfill-.*cli'
```

Vì sao không dùng `champion` hôm nay: [chạy bù](daily-pipeline.md#chạy-bù-backfill).

## 9. Duyệt model mới mỗi tuần

9:00 sáng thứ Bảy, cluster tải giá, train và chạy gate. Model đạt thì nó mở một pull request ở [repo gitops](https://github.com/Hoangvu75/stock-prediction-gitops/pulls).

**Đọc nó rồi merge hoặc đóng.** Từng phần của nó nói gì, và khi nào nên merge: [weekly-pipeline.md](weekly-pipeline.md#đọc-pull-request).

Merge xong thì mọi thứ tự chạy: staging thử trước, vài phút sau production đi theo, rồi `champion` chuyển sang. Xem lại bằng:

```sh
kubectl -n prod logs job/promote                  # cần thấy: champion: version 5 -> 8
```

Muốn xem trước nội dung cho một version bất kỳ mà không mở pull request:

```sh
uv run stock-prediction propose --version 8 --dry-run
```

Sáng thứ Bảy không thấy pull request nào thì xem pipeline dừng ở đâu:

```sh
argo -n pipeline list --prefix weekly             # chạy chưa, xanh hay đỏ?
argo -n pipeline logs <tên> | grep gate-          # số version và bảng PASS / FAIL
```

| Bạn thấy | Làm gì |
|---|---|
| Xanh hết mà không có pull request mới | Version đó đã ở staging và production rồi. Log của `propose` nói rõ |
| `gate` đỏ | Không gấp, `champion` cũ vẫn chạy. Tra dòng `FAIL` ở [mục 3](#3-ra-model-mới) |
| `propose` đỏ | GitHub không trả lời, hoặc key của GitHub App sai. Model đã có sẵn, nên chỉ cần đưa lên bằng [mục 3](#3-ra-model-mới) |
| `snapshot` đỏ | GitHub từ chối: key của GitHub App sai, hoặc App bị gỡ khỏi repo. `Access Denied`: token R2 của pipeline thiếu bucket `stock-prediction-dvc` |
| Bước khác đỏ | Như bảng ở [mục 8](#8-pipeline-hằng-ngày). Bước `prepare` gồm cả `validate` |

**Không chờ được đến thứ Bảy?** Chạy ngay, khoảng hai đến năm phút. Nó làm y như thứ Bảy, kể cả gate và pull request. Khi nào mới nên làm vậy: [bảng này](weekly-pipeline.md#khi-nào-train-ngay-không-chờ-thứ-bảy).

```sh
argo -n pipeline submit --from workflowtemplate/weekly --watch
```

Hoặc bấm **Submit** trên <http://workflows.localhost/workflow-templates/pipeline/weekly>.

## 10. Hỏi model đang chạy

Model server luôn chạy trong cluster. Nó là gì và vì sao cần: [model-server.md](model-server.md).

```sh
curl http://vn30-return-5d-prod.localhost/v1/models/vn30-return-5d      # đang chạy version nào?
kubectl -n prod get pod                                                 # server có khỏe không?
```

| Bạn thấy | Nghĩa là gì |
|---|---|
| `"ready":true,"version":5` | Đang phục vụ version 5 |
| `422` kèm `missing ...` hoặc `unknown ...` | Lượt gọi thiếu hoặc thừa feature. Lỗi ở người gọi, không phải ở model |
| Có một pod `Init:Error` hoặc `Init:CrashLoopBackOff`, Argo CD báo `Degraded` | Version mới không lấy về được, bản cũ vẫn phục vụ. Xem lý do: `kubectl -n prod logs <pod> -c storage-initializer` |

Bản ở staging có địa chỉ `http://vn30-return-5d-staging.localhost`. Đổi version: [mục 3](#3-ra-model-mới). Quay về bản cũ: [mục 4](#4-model-mới-tệ-quay-về-bản-cũ).

**Vì sao nó đoán con số đó?** Xem mỗi feature đã đẩy dự đoán lên hay xuống bao nhiêu:

```sh
export MLFLOW_TRACKING_URI=http://mlflow.localhost
uv run stock-prediction explain --symbol BSR                            # phiên mới nhất trong data/features
uv run stock-prediction explain --symbol BSR --session 2026-12-22
```

Cách đọc: [explain.md](explain.md).

## 11. Tra một mã trong online store

Feature và dự đoán của mỗi phiên được chép từ R2 sang PostgreSQL. Vì sao cần cả hai nơi: [online-store.md](online-store.md).

**Xem bằng bảng:** mở <http://grafana.localhost/d/data>, chọn phiên và mã ở trên cùng. Bấm vào tên cột để sắp xếp.

**Tự viết câu hỏi:** trên Grafana mở **Explore**, chọn nguồn **Online store**. Ở đó chỉ đọc được, không sửa được. Hoặc dùng lệnh:

```sh
# dự đoán của BSR, phiên mới nhất ở trên cùng
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "select * from predictions where symbol = 'BSR' order by session desc limit 5"

# feature mà model đã nhận tối hôm đó
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "select session, jsonb_pretty(features) from features where symbol = 'BSR' order by session desc limit 1"
```

**Thiếu phiên hoặc nghi số sai?** Đừng sửa trong PostgreSQL. R2 mới là bản gốc, chép lại từ đó:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint materialize -p session=2026-12-25 --watch
```

Lệnh này chỉ chạy bước chép, không tải giá hay dự đoán lại. Nó ghi đè phiên bạn ghi trong lệnh và chép thêm mọi phiên còn thiếu.

## 12. Hỏi API và xem nó đã trả lời gì

API nhận mã cổ phiếu, tự lấy feature, hỏi model rồi trả lời. Mỗi câu trả lời được ghi lại một dòng, để sau này so với giá thật. Vì sao: [prediction-api.md](prediction-api.md).

```sh
curl http://api.localhost/predictions/BSR

# 10 câu trả lời gần nhất
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "select * from api.prediction_log order by id desc limit 10"
```

Cột `answered_at` là giờ UTC, cộng 7 tiếng thì ra giờ Việt Nam. Hoặc hỏi trên trang web: mở <http://api.localhost/docs>, chọn dòng `/predictions/{symbol}`, bấm **Try it out**.

| Trả về | Nghĩa là gì | Cách xử lý |
|---|---|---|
| `200`, nhưng `session` là ngày cũ | API khỏe, còn pipeline hằng ngày đã dừng | [Mục 8](#8-pipeline-hằng-ngày) |
| `404` | Mã không có trong phiên mới nhất | Kiểm tra mã có thuộc VN30 không |
| `502` | Model server từ chối feature: thường là model và feature không khớp nhau | `kubectl -n prod logs deploy/prediction-api`, log ghi rõ feature nào |
| `503` | PostgreSQL hoặc model server không trả lời | Câu trả lời ghi rõ bên nào. `kubectl -n prod get pod` |

## 13. Model còn đoán tốt không?

Mở <http://grafana.localhost/d/model>, xem bảng **Is the score still as usual?** và đọc dòng dài nhất đã đủ phiên:

| Bạn thấy | Làm gì |
|---|---|
| `too early` | Chưa đủ phiên để kết luận. Không cần làm gì |
| `as usual` | Bình thường, kể cả khi điểm là số âm |
| `unusually low` ở dòng 20 phiên | Khoảng 20 lần thì có 1 lần do may rủi. Theo dõi tiếp |
| `unusually low` ở dòng 60 phiên trở lên | Kiểm tra dữ liệu đầu vào, và xem điểm có giảm đúng lúc đổi version không |

Xem điểm của lần chạy gần nhất bằng lệnh:

```sh
argo -n pipeline logs @latest | grep score-
```

Vì sao phải nhiều phiên như vậy, và khi nào thì **không** cần chờ: [scoring.md](scoring.md).

## 14. API có nói đúng lời model không?

Cùng trang <http://grafana.localhost/d/model>, ô **Different answers**. Bình thường là 0. Khác 0 thì đọc bảng bên cạnh:

| Bạn thấy | Làm gì |
|---|---|
| Một mã, trong một khoảng ngắn | Chép lại phiên đó từ R2 bằng `materialize` ở [mục 11](#11-tra-một-mã-trong-online-store), rồi tìm xem ai đã sửa |
| Mọi mã, từ một thời điểm trở đi | Xem lúc đó vừa đưa lên code hay image nào, và quay về bản trước |
| Chỉ những câu trước lúc bạn chạy lại một phiên | Không cần làm gì |

Trang cập nhật mỗi tối. Muốn kiểm tra ngay:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint check-answers -p session=2026-12-25 --watch
argo -n pipeline logs @latest | grep stock_prediction
```

Lệnh này kiểm tra mọi câu trả lời mới, dù bạn ghi phiên nào. Vì sao cần: [skew.md](skew.md).

## 15. Dữ liệu tối nay có gì lạ không?

Cùng trang <http://grafana.localhost/d/model>, ô **Unusual features**. Bình thường là 0. Khác 0 thì nhìn các dòng trên cùng của bảng bên cạnh:

| Bạn thấy | Thường là | Làm gì |
|---|---|---|
| Vượt giới hạn một chút (tới khoảng 1,2 lần), vài feature liên quan | Thị trường biến động thật | Xem tin tức. Tin dự đoán ít hơn. Không cần train gấp |
| Vượt rất xa, hoặc `the same for all stocks` | Lỗi trong code hoặc dữ liệu | Tìm xem vừa đổi gì, sửa, rồi chạy lại phiên đó. **Không train lại** |

Muốn thấy nó lạ như thế nào thì mở báo cáo của phiên đó trên <http://evidently.localhost>: `Features of every evening`, `Reports`, `View`, rồi ở feature cần xem bấm `DATA DISTRIBUTION` và `perc`. Xám là data đã học, đỏ là tối nay. Cách đọc hình: [drift.md](drift.md#nhìn-bằng-mắt-evidently).

Khi sửa `features.py`, hãy kiểm tra ngay trên máy trước khi đẩy lên:

```sh
uv run pytest tests/test_features.py
uv run stock-prediction features --output-dir /tmp/drift
uv run stock-prediction check-drift --features-dir /tmp/drift
```

Test bắt lỗi tính sai. `check-drift` so phiên mới nhất với data mà `champion` đã học, và không ghi gì cả. Nếu bạn cố ý đổi ý nghĩa của một feature thì nó sẽ báo `far`, và như vậy là đúng: model hiện tại không hiểu feature mới, phải train version mới trước.

Muốn chạy lại phép kiểm tra của tối nay trên cluster, và vẽ lại báo cáo:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint drift -p session=2026-12-25 --watch
argo -n pipeline logs @latest | grep stock_prediction
```

Vì sao cần: [drift.md](drift.md).

## 16. Có cảnh báo

Mở <http://grafana.localhost>. **Critical alerts** thì làm ngay, vì API đang trả lời sai hoặc không trả lời. **Other alerts** thì xem khi rảnh. Bấm **View alert rule** rồi **Runbook URL** để đọc hướng dẫn của cảnh báo đó. Tóm tắt việc đầu tiên phải làm:

| Cảnh báo | Việc đầu tiên | Train lại? |
|---|---|---|
| `FeaturesTooOld` | Đọc bước hỏng của `daily` theo [mục 8](#8-pipeline-hằng-ngày), sửa trước 19:00 | Không |
| `StoreTablesDiffer` | Xem hai bảng `features` và `predictions` [lệch nhau ở phiên nào](alerts.md#storetablesdiffer) | Không |
| `FeatureOutOfRange`, `FeatureStuck` | Tìm lỗi trong code hoặc giá, sửa, chạy lại phiên đó | **Tuyệt đối không** |
| `MarketChanged` | Xem tin tức có đúng vậy không. Tin dự đoán ít hơn | Không gấp, thứ Bảy tự train |
| `ApiFails` | `curl http://api.localhost/predictions/BSR`, đọc `detail` | Không |
| `ApiSlow` | Xem <http://grafana.localhost/d/canary>: model chậm, hay chỗ khác chậm? | Không |
| `ModelNotMeasured` | `kubectl -n prod get pods` | Không |

Nghĩa của từng cảnh báo, và vì sao ngưỡng là con số đó: [alerts.md](alerts.md).

## 17. Vì sao mã này tăng giảm?

Mở <http://grafana.localhost/d/moves>. Mỗi dòng là một mã tăng giảm từ 2% trở lên, kèm câu trích từ bài báo mà LLM cho là nguyên nhân. `no news explains it` là câu trả lời bình thường, không phải lỗi.

Ô **Market** là mức chung của phiên: một nửa số mã VN30 thay đổi ít hơn con số đó. Mã nào khác xa mức chung thì mới cần lý do riêng.

Không cần giỏi chứng khoán để đọc một dòng. Bấm vào bài báo và hỏi ba câu:

- **Bài nói về ngày nào?** Bài tổng kết tuần trước không giải thích được phiên hôm nay.
- **Bài nói về ai?** Công ty đó hoặc ngành của nó thì được. Cả thị trường thì chưa đủ, vì mã nào cũng nhận tin đó.
- **Nghe tin đó, có ai vội mua hay bán cổ phiếu trong hôm đó không?** Lãi giảm một nửa thì có. Nâng cấp phần mềm thì khó.

Thấy sai thì:

1. Bấm **open** ở cột **Trace**, chọn bước `search`, xem 10 tin mà LLM đã đọc. Giờ ở đây là giờ UTC, cộng 7 để ra giờ Việt Nam.
2. Đối chiếu với [bảng "hỏng ở đâu"](llm-explanations.md#trace-xem-câu-trả-lời-sai-ở-bước-nào).
3. Quay lại bước `explain`, bấm **Assess**, **Add feedback**: `Name` là `correct`, `Value` là `False`, `Rationale` là lý do trong một câu.

Máy tắt lúc 21:05 thì phiên đó không có lời giải thích. Chạy bù cho một phiên bất kỳ:

```sh
argo -n pipeline submit --from workflowtemplate/explain --entrypoint explain-session -p session=2026-12-29 --watch
```

Cách nó hoạt động, và điểm số đáng tin đến đâu: [llm-explanations.md](llm-explanations.md).

## Tự thực hành

Bắt đầu khi `git status` báo sạch. Đọc đề, tự gõ lệnh từ trí nhớ, bí mới mở đáp án. Bài 1 và 2 nên làm mỗi ngày có giao dịch; bài 3 đến 13 mỗi tuần một lần.

**Bài 1. Một ngày bình thường.** Kiểm tra đầu ngày, lấy giá mới và lưu lại đầy đủ.
Đạt khi: `git status` sạch và `dvc status -c` báo `in sync`.

<details><summary>Đáp án</summary>

Mục 1 rồi mục 2.

</details>

**Bài 2. Ra một ứng viên.** Train, đưa version mới qua gate, rồi so nó với champion trên MLflow.
Đạt khi: nói được có nên đưa nó lên không, và vì sao. Chưa cần đưa lên thật, việc đó ở bài 13.

<details><summary>Đáp án</summary>

Mục 3, bước 1 và bảng "Gate đạt thì có đưa lên không?".

</details>

**Bài 3. Dữ liệu hỏng.** Cố tình sửa một giá thành số âm:

```sh
uv run python -c "
import pandas as pd
p = 'data/raw/prices_dnse.parquet'
d = pd.read_parquet(p); d.loc[0, 'close'] = -1; d.to_parquet(p)"
uv run dvc repro
```

Tìm xem mã nào, ngày nào, sai luật gì. Sau đó khôi phục.
Đạt khi: `git status` sạch và `dvc status` báo `up to date`.

<details><summary>Đáp án</summary>

ACB ngày 4/1/2016. Giá đóng cửa vi phạm luật lớn hơn 0, kéo theo giá thấp nhất cũng sai, và mức thay đổi của ngày hôm sau vượt biên độ. Khôi phục theo mục 5.

</details>

**Bài 4. Thử một ý tưởng.** Trên nhánh mới, đổi `alpha` của Ridge thành `1.0` trong `params.yaml`. Điểm thay đổi thế nào? Những bước nào của pipeline được bỏ qua? Xong thì bỏ thay đổi.
Đạt khi: bạn đang ở `main`, sạch, và nhánh thử đã xóa.

<details><summary>Đáp án</summary>

Mục 6, phần "Bỏ đi". `ridge.rank_ic` giảm từ 0,0178 xuống 0,0122. `validate` và `features` được bỏ qua vì chúng không dùng `params.yaml`.

</details>

**Bài 5. Quay về quá khứ.** Dựng lại code và dữ liệu ở commit `76cf62e`. Lúc đó dữ liệu có đến ngày nào?

```sh
uv run python -c "
import pandas as pd
print(pd.read_parquet('data/raw/prices_dnse.parquet').date.max())"
```

Đạt khi: thấy đúng ngày, rồi trở về `main` với `dvc status` báo `up to date`.

<details><summary>Đáp án</summary>

Mục 7. Dữ liệu lúc đó đến ngày 23/12/2026.

</details>

**Bài 6. Model hỏng mà điểm vẫn đẹp.** Giả lập lỗi đơn vị: từ năm 2026, tăng 5% bị ghi thành tăng 500%.

```sh
uv run python -c "
import pandas as pd
p = 'data/features/target.parquet'
d = pd.read_parquet(p); d.loc[d.date >= '2026-01-01', 'target'] *= 100; d.to_parquet(p)"
```

Train trên dữ liệu đó, đưa qua gate, rồi chạy đúng lệnh mà Argo CD chạy trước khi đổi production: `uv run stock-prediction check-staging --version <số>`. So `rank_ic` của version này với champion trên MLflow. Xong thì khôi phục dữ liệu.
Đạt khi: `check-staging` từ chối, và `dvc status` báo `up to date`.

<details><summary>Đáp án</summary>

`rank_ic` vẫn là 0,0417, vì kỳ thi 2022–2025 không có dòng nào bị sửa. Gate trượt ở `remembers` và `possible predictions`: model đoán từ −232% đến +149%.

Khôi phục bằng lệnh dưới. Phải có `--force` vì DVC không tự ý ghi đè file bạn đã sửa.

```sh
uv run dvc checkout --force data/features/target.parquet
```

</details>

**Bài 7. Đọc một lần chạy của pipeline.** Chạy pipeline cho hai phiên trong tương lai:

```sh
argo -n pipeline submit --from workflowtemplate/daily -p session=$(date -d 'next saturday' +%F)
argo -n pipeline submit --from workflowtemplate/daily -p session=$(date -d 'next monday' +%F)
```

Trước khi xem, hãy đoán mỗi lần sẽ dừng ở bước nào. Sau đó kiểm tra bằng `argo get` và `argo logs`. Lần thứ hai không tự xong được: dừng nó lại bằng `argo -n pipeline terminate <tên>`. Mở <http://grafana.localhost> xem có gì đỏ, rồi làm cho nó hết đỏ.
Đạt khi: giải thích được vì sao một lần `Succeeded` dù không dự đoán gì, và Grafana không còn `PipelineFailed`.

<details><summary>Đáp án</summary>

- Thứ Bảy: `trading-day` in ra `false`, các bước sau bị bỏ qua. Sàn nghỉ là chuyện bình thường, không phải lỗi.
- Thứ Hai: `trading-day` in ra `true`, `ingest` báo `no prices for ... yet` rồi chờ 10 phút để thử lại. Pipeline thà chờ còn hơn dự đoán bằng giá cũ.
- Dừng bằng tay cũng tính là thất bại, nên `PipelineFailed` bật lên sau khoảng một phút. Nó tắt khi có một lần chạy thành công sau đó, ví dụ chạy lại phiên thứ Bảy.

</details>

**Bài 8. Từ một version về lại dữ liệu của nó.** Chạy pipeline hằng tuần hai lần, lần sau bắt đầu khi lần trước đã xong. Xem trước đang có những tag `data-...` nào bằng `git fetch --tags` và `git tag -l 'data-*'`. Rồi đoán: sẽ có thêm mấy version trên MLflow, và mấy tag? Sau đó dựng lại đúng dữ liệu của version mới nhất trên máy bạn.
Đạt khi: giải thích được hai con số đó, thấy `dvc status` báo `up to date` ở commit của version, rồi trở về `main`.

<details><summary>Đáp án</summary>

- Thêm hai version, vì mỗi lần `train` là một lần đăng ký. Hai model này giống hệt nhau từng byte.
- Nhiều nhất là một tag, vì cùng code và cùng dữ liệu thì ra cùng một commit. Nếu cluster đã từng chạy với đúng dữ liệu này thì không có tag mới nào. Chỉ có hai tag khi DNSE sửa giá giữa hai lần chạy.
- Dựng lại dữ liệu: mục 7, với commit ghi trong version mới nhất.

</details>

**Bài 9. Bù một phiên cũ.** Bài này chỉ ghi vào `/tmp`, không đụng đến R2. Giả vờ rằng lần cuối pipeline chạy là 18/12/2026, rồi bù các phiên sau đó:

```sh
echo '2026-12-18/predictions.parquet' > /tmp/published.txt
uv run stock-prediction backfill --published /tmp/published.txt --output-dir /tmp/backfill
```

Trước khi chạy, đoán xem lệnh sẽ bù những phiên nào, và bằng version nào. Rồi mở MLflow, xem tag `champion_since` của `champion`.
Đạt khi: giải thích được vì sao lệnh từ chối dù đang có `champion`, và chuyện gì sai nếu nó cứ dùng `champion` hôm nay.

<details><summary>Đáp án</summary>

Lệnh tìm ra đúng các phiên thiếu, bắt đầu từ 21/12, rồi dừng với `no version was the champion at 2026-12-21 19:00`. Thời điểm sớm nhất ghi trong `champion_since` là 26/12/2026, nên không biết tối 21/12 phải dùng version nào.

`champion` hôm nay đã học giá của những ngày sau 21/12. Cho nó đoán phiên 21/12 là để nó thi một đề đã xem đáp án: điểm sẽ đẹp giả tạo.

</details>

**Bài 10. Hỏi model về BSR.** Lấy 18 feature mới nhất của BSR ra một file, rồi gửi cho model server:

```sh
uv run python -c "
import json, pandas as pd
f = pd.read_parquet('data/features/features.parquet')
row = f[(f.symbol == 'BSR') & (f.date == f.date.max())].drop(columns=['symbol', 'date'])
print(json.dumps({'instances': row.to_dict('records')}))" > /tmp/bsr.json

curl -H 'Content-Type: application/json' -d @/tmp/bsr.json \
  http://vn30-return-5d-prod.localhost/v1/models/vn30-return-5d:predict
```

So con số với dòng BSR của `uv run stock-prediction predict`. Sau đó mở `/tmp/bsr.json` và thử hai kiểu phá, đoán kết quả trước khi gửi:

1. Đổi tên `ret_60` thành `return_60`.
2. Trả lại tên cũ, rồi sửa giá trị của `rsi_14` thành `5000`. RSI thật chỉ từ 0 đến 100.

Đạt khi: giải thích được vì sao server chặn một kiểu mà để lọt kiểu kia.

<details><summary>Đáp án</summary>

Con số trùng với `predict`, vì cùng model, cùng feature, cùng thư viện.

1. Trả về `422` với `missing ret_60; unknown return_60`. Server biết model cần đúng những feature nào. Bản thân LightGBM không biết điều đó: nó chỉ đếm đủ 18 cột, không đọc tên cột. Gửi đủ 18 cột sai thứ tự thì nó vẫn đoán, và đoán sai ([số đo](model-server.md#lỗi-đặc-trưng-trainingserving-skew)).
2. Vẫn trả về một dự đoán, gần như không khác số đúng. 5000 là một con số hợp lệ, và server không biết RSI chỉ từ 0 đến 100. Đây là lý do dữ liệu phải được kiểm tra ngay khi tạo ra, ở bước `validate` và `features`. Trông chờ model tự phát hiện thì quá muộn.

</details>

**Bài 11. Bản gốc và bản sao.** Xem dự đoán của BSR trong online store:

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "select * from predictions where symbol = 'BSR' and session = '2026-12-25'"
```

1. Ở bài 10, model server trả lời BSR `0.0471`. Con số ở đây khác. Vì sao? Có bên nào sai không?
2. Giả làm người sửa nhầm dữ liệu, cho BSR tăng 50%:

   ```sh
   kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
     "update predictions set prediction = 0.5 where symbol = 'BSR' and session = '2026-12-25'"
   ```

   Đoán xem: lệnh `argo ... --entrypoint materialize` ở [mục 11](#11-tra-một-mã-trong-online-store) có sửa lại được không? Chạy rồi xem lại.
3. Nếu ngày mai có người đọc online store trước khi bạn chạy lệnh đó, họ có biết con số 50% là sai không?

Đạt khi: nói được vì sao chỉ chép một chiều, từ R2 sang PostgreSQL.

<details><summary>Đáp án</summary>

1. Cột `model_version` ghi `3`: tối 25/12 `champion` là version 3. Model server đang chạy version 5, được chọn hôm sau. Cả hai đều đúng, chỉ là của hai model khác nhau.
2. Có. Lệnh chép xóa các dòng của phiên đó rồi ghi lại từ R2, nên BSR trở về `0.0447`.
3. Không. 0.5 vẫn là một con số hợp lệ, và database không biết nó sai. Vì vậy không ai được sửa bản sao: chỉ có một nơi để sửa thì chỉ có một nơi có thể sai, và chép lại là hết. Nếu cả hai nơi đều được sửa, khi chúng lệch nhau sẽ không biết tin bên nào.

</details>

**Bài 12. Dự đoán sai mà không có lỗi.** Hỏi API ba lần:

```sh
curl http://api.localhost/predictions/FPT
curl http://api.localhost/predictions/BSR
curl http://api.localhost/predictions/XYZ
```

Giờ gây một lỗi có thật trong nghề: ai đó đổi cách tính `ret_60` từ tỉ lệ sang phần trăm, nên con số lớn gấp 100 lần.

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "update features set features = jsonb_set(features, '{ret_60}', to_jsonb((features->>'ret_60')::float * 100)) where symbol = 'FPT' and session = '2026-12-25'"
```

**Đoán trước**: hỏi lại FPT thì API trả về mã lỗi nào? Hỏi thử, rồi xem bảng log:

```sh
curl -i http://api.localhost/predictions/FPT

kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "select * from api.prediction_log order by id"
```

1. Vì sao `XYZ` không có trong bảng log?
2. Hai dòng của FPT có cùng `session`, cùng `model_version`, nhưng `prediction` khác nhau. Từ đó suy ra được cái gì đã thay đổi?
3. Sửa lại online store bằng lệnh ở [mục 11](#11-tra-một-mã-trong-online-store), rồi hỏi FPT lần nữa. Con số có về như cũ không?

Đạt khi: trả lời được câu 2 mà không cần xem đáp án.

<details><summary>Đáp án</summary>

API trả về `200`, không có lỗi nào. Dự đoán của FPT nhảy từ `+0,43%` lên `+2,57%`, và nếu chỉ nhìn con số mới thì không thấy gì lạ.

1. API trả `404`, tức là không đưa ra dự đoán nào. Không có dự đoán thì không có gì để chấm điểm.
2. Dự đoán chỉ phụ thuộc vào hai thứ: model và feature. Cùng `model_version` nghĩa là model không đổi, vậy **feature đã đổi**. Cùng một phiên thì feature không được phép đổi, nên có người đã sửa hoặc pipeline đã ghi đè.
3. Có. Feature đúng vẫn nằm trên R2, và `materialize` chép lại.

Nếu không có bảng log, bạn sẽ không biết đã từng có câu trả lời `+2,57%`.

</details>

**Bài 13. Đưa một model lên production rồi quay về.** Version 7 học đúng dữ liệu của version 5 (bài 8), nên hai bản đoán giống hệt nhau. Đổi qua đổi lại không làm sai dự đoán nào.

Mở sẵn hai trang: <http://argocd.localhost> và <http://mlflow.localhost/#/models/vn30-return-5d>.

1. Làm sai trước, bỏ qua staging. Trong repo `stock-prediction-gitops`, [sửa `prod.yaml`](https://github.com/Hoangvu75/stock-prediction-gitops/edit/main/apps/model/environments/prod.yaml): đổi `version: 5` thành `version: 7`. Bấm **Commit changes**, chọn **Create a new branch for this commit and start a pull request**, rồi merge pull request đó. **Đoán trước**: API có ngừng trả lời không? `champion` là version nào? Sau đó xem:

   ```sh
   kubectl -n prod logs -l job-name=check-staging
   curl http://vn30-return-5d-prod.localhost/v1/models/vn30-return-5d
   ```

2. Làm y như vậy với [`staging.yaml`](https://github.com/Hoangvu75/stock-prediction-gitops/edit/main/apps/model/environments/staging.yaml): đổi thành `version: 7`, tạo pull request thứ hai và merge. Đọc log của `smoke-test`. Không làm gì thêm, chờ vài phút: production đang chạy version nào?
3. Quay về version 5 theo [mục 4](#4-model-mới-tệ-quay-về-bản-cũ).

Đạt khi: `champion` về lại version 5, và trả lời được:

- a. Version 7 đã qua gate. Vì sao vẫn bị chặn ở lần đầu?
- b. Vì sao `champion` chỉ chuyển sau khi production đã chạy version mới, chứ không chuyển trước?
- c. Vì sao quay về version 5 thì không phải kiểm tra lại?

<details><summary>Đáp án</summary>

Ở bước 1, API vẫn trả lời bình thường bằng version 5, và `champion` vẫn là 5. `check-staging` chạy trước khi có gì thay đổi, nên khi nó dừng thì chưa có gì bị đụng tới. Ở bước 2, production tự lên version 7: Argo CD vẫn đang thử lại, và lần này `check-staging` cho qua.

- a. Gate chấm file model, chưa ai thử **chạy** nó. Log ghi `has not passed in staging (verdict: not checked)`.
- b. Nếu chuyển trước mà server mới không bật lên được, tối nay pipeline đoán bằng version 7 trong khi API vẫn trả lời bằng version 5. Cùng một mã, hai con số, không có lỗi nào báo.
- c. Tag `gate` và `staging` của version 5 vẫn còn trên MLflow. Model không thay đổi theo thời gian, nên kết quả cũ vẫn đúng.

Nếu để bước 1 quá 15 phút, Grafana hiện cảnh báo `ApplicationNotAsInGit`: production đang khác với Git. Quá nửa tiếng thì Argo CD thôi thử lại, khi đó sau bước 2 hãy bấm **Sync** ở `model-prod`.

</details>

**Bài 14. Cho một model khác thử trên 10% lượt gọi.** Version 3 học từ dữ liệu trước khi SAB chia cổ tức, nên nó đoán khác version 5 một chút: vừa đủ để thấy hai bản khác nhau. Đọc [canary.md](canary.md) trước.

Mở sẵn hai trang: <http://argocd.localhost> và <http://grafana.localhost/d/canary>.

1. Đưa version 3 lên staging: [sửa `staging.yaml`](https://github.com/Hoangvu75/stock-prediction-gitops/edit/main/apps/model/environments/staging.yaml) thành `version: 3`, tạo pull request và merge.
2. Bật canary: [sửa `prod.yaml`](https://github.com/Hoangvu75/stock-prediction-gitops/edit/main/apps/model/environments/prod.yaml). Giữ `version: 5`, bỏ dấu `#` và khoảng trắng ngay sau nó ở ba dòng cuối, đổi 7 thành 3. Tạo pull request và merge. Chờ đến khi có hai pod:

   ```sh
   kubectl -n prod get pod -l component=predictor
   ```

3. **Đoán trước**: hỏi BSR 50 lần thì nhận được mấy con số khác nhau?

   ```sh
   for i in $(seq 50); do curl -s http://api.localhost/predictions/BSR; echo; done | sort | uniq -c
   ```

4. Tạo 1000 lượt gọi cho 10 mã, mất khoảng 20 giây, rồi đếm xem mỗi version trả lời bao nhiêu:

   ```sh
   for i in $(seq 100); do for s in ACB BSR FPT HPG MBB SSI TCB VCB VIC VNM; do
     curl -s http://api.localhost/predictions/$s; echo
   done; done | grep -o '"model_version":[0-9]*' | sort | uniq -c
   ```

   Chờ nửa phút rồi xem trang canary với khoảng thời gian **Last 5 minutes**.

5. Quyết định: lên 100% hay dừng? Mở pull request theo quyết định của bạn. Muốn giữ model đang tốt thì dừng, tức là đặt lại dấu `#`. Staging để ở version 3 cũng không sao.

Đạt khi trả lời được:

- a. `Median prediction` của hai bản khác nhau, `Errors` đều bằng 0. Trang này có cho biết bản nào đoán đúng hơn không?
- b. Nếu ở bước 4 chỉ gọi 20 lượt, bạn có tin cột `Median prediction` không?
- c. Trong lúc có canary, tối nay pipeline đoán bằng version nào?

<details><summary>Đáp án</summary>

Ở bước 3 thường có hai con số, khoảng 4,7% của version 5 và 4,5% của version 3, chia chừng 45 và 5 lượt. Ở bước 4 version 3 trả lời khoảng 100 lượt. Trên trang, `Median prediction` là khoảng 0,5% và 0,3%.

- a. Không. Nó chỉ nói hai bản nghĩ khác nhau. Bản nào đúng hơn thì phải chờ 5 phiên để có giá thật. Ở đây ta đã biết lý do khác nhau: version 3 thiếu lần điều chỉnh giá của SAB, nên giữ version 5.
- b. Không. 20 lượt thì canary chỉ nhận chừng 2 câu. Con số đó phụ thuộc vào việc nó tình cờ được hỏi mã nào.
- c. Version 5. Pipeline dùng `champion`, và `champion` đi theo dòng `version`, không đi theo canary.

</details>

**Bài 15. Duyệt model như một người review.** Đây là việc bạn sẽ làm mỗi sáng thứ Bảy. Đọc [cách đọc pull request](weekly-pipeline.md#đọc-pull-request) trước.

1. Mở pull request đang chờ ở [repo gitops](https://github.com/Hoangvu75/stock-prediction-gitops/pulls), do `hoangvu75-model-pipeline` tạo. Đọc từ trên xuống, rồi **tự quyết định trước**: merge hay đóng, vì sao?

2. Giờ thử một trường hợp khó hơn. Giả sử sáng thứ Bảy bạn nhận được pull request cho version 3. In nội dung của nó ra, không mở pull request thật:

   ```sh
   uv run stock-prediction propose --version 3 --dry-run
   ```

3. **Đoán trước**: version 4 đã trượt gate. Lệnh này sẽ in ra gì cho version 4? Chạy thử.

4. Quay lại pull request ở bước 1 và làm theo quyết định của bạn: bấm **Merge** hoặc **Close pull request**.

Đạt khi trả lời được, cho pull request của version 3:

- a. `rank_ic` của version 3 cao hơn. Vậy nó tốt hơn version 5?
- b. Hai bản giống nhau 0,91. Con số đó đo cái gì? Có đáng lo không?
- c. Bạn merge hay đóng? Dựa vào dòng nào?

<details><summary>Đáp án</summary>

Bước 1: đóng. `Every prediction is the same` nghĩa là model mới y hệt model đang chạy. Merge cũng không hỏng gì, chỉ là không được gì. Danh sách file ở `What changed?` có thể dài, vì code của API và pipeline cũng nằm trong đó. Dự đoán không đổi chứng tỏ những file đó không ảnh hưởng tới model.

Bước 3: lệnh dừng với `version 4 has not passed the gate`. Không có gì để đề xuất.

- a. Không biết được. Lệch 0,0019, trong khi tới 0,005 vẫn là nhiễu.
- b. Nó đo hai bảng xếp hạng 30 mã giống nhau bao nhiêu, 1 là cùng một thứ tự. 0,91 là mức bình thường giữa hai model cách nhau một tuần, không đáng lo. Hạng 5 đổi từ VPL sang SAB, mà version 3 đoán hai mã đó gần bằng nhau: SAB +0,39%, VPL +0,38%.
- c. Đóng. Hai bản học đến **cùng một ngày**, nên version 3 không biết thêm gì mới. Và nó học từ giá SAB chưa điều chỉnh. Điều thứ hai không có trong pull request, bạn biết vì bạn đã theo dõi dữ liệu. Đó là lý do vẫn cần người duyệt.

</details>

**Bài 16. Model hỏng, hay chỉ xui?** Đọc [scoring.md](scoring.md) trước, rồi mở <http://grafana.localhost/d/model>.

1. Trên trang có 1 phiên đang chờ đáp án: tối 25/12. **Đoán trước**: đến hết tối thứ Năm 07/01/2027, bao nhiêu phiên có đáp án? (01/01 thị trường nghỉ.)
2. Mỗi tình huống dưới đây, chọn một trong ba: **không làm gì**, **kiểm tra dữ liệu và lịch sử đổi version**, hoặc **so với version trước ngay tối nay**.

   | | 20 phiên | 60 phiên | 120 phiên | Tối nay |
   |---|---|---|---|---|
   | a | −0,09 | +0,03 | +0,05 | Bình thường |
   | b | −0,12 | −0,08 | +0,01 | Bình thường |
   | c | +0,05 | +0,04 | +0,04 | Cả 30 mã bị đoán giảm 8% |

3. Ở tình huống b, đồng nghiệp muốn quay về version trước ngay. Khi nào thì việc đó có ích?

Đạt khi: trả lời được câu 2 và nói rõ mỗi lựa chọn dựa vào con số nào.

<details><summary>Đáp án</summary>

1. Bốn phiên: 25/12, 28/12, 29/12 và 30/12. Tối 04/01 có đáp án của 25/12, và mỗi phiên sau đó có thêm một.

2. - a: không làm gì. −0,09 trên 20 phiên vẫn trong khoảng thường gặp, và hai dòng dài hơn đều ổn.
   - b: kiểm tra. −0,08 trên 60 phiên thấp hơn khoảng thường gặp (từ −0,06). Dòng 120 phiên chưa xấu vì nó còn lẫn các phiên tốt cũ.
   - c: so ngay tối nay. Điểm vẫn đẹp vì điểm luôn nói về quá khứ, ít nhất là 5 phiên trước.

3. Khi điểm bắt đầu giảm đúng lúc đổi version. Nếu giảm từ trước đó thì version trước cũng đoán kém như vậy.

</details>

**Bài 17. Ai nói sai?** Đọc [skew.md](skew.md) trước. Lần này là một lỗi hay gặp khi ghép bảng: FPT nhận nhầm 18 feature của BSR.

**Bước 1.** Hỏi hai mã và ghi lại hai con số:

```sh
curl http://api.localhost/predictions/BSR
curl http://api.localhost/predictions/FPT
```

**Bước 2.** Gây lỗi, rồi hỏi FPT **hai lần**:

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "update features set features = (select features from features where symbol = 'BSR' and session = (select max(session) from features)) where symbol = 'FPT' and session = (select max(session) from features)"

curl http://api.localhost/predictions/FPT
curl http://api.localhost/predictions/FPT
```

**Bước 3.** Sửa lại từ R2, rồi hỏi FPT một lần nữa. Nếu `session` bạn thấy ở trên không phải 2026-12-25 thì thay bằng ngày đó:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint materialize -p session=2026-12-25 --watch
curl http://api.localhost/predictions/FPT
```

**Bước 4.** Đoán trước: trong bảng **Where the API and the pipeline disagree**, dòng mới của FPT sẽ ghi mấy câu bị lệch? BSR có dòng nào không?

**Bước 5.** Trang này chưa biết gì về những câu bạn vừa hỏi: bình thường phải chờ pipeline 19:00. Chạy phép kiểm tra ngay bây giờ, rồi mở <http://grafana.localhost/d/model>. Dòng mới của FPT là dòng có **First** trùng giờ bạn vừa làm:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint check-answers -p session=2026-12-25 --watch
```

1. Từ đầu đến cuối, API có báo lỗi lần nào không?
2. So cột **Highest answer** ở dòng mới của FPT với hai con số bạn đã ghi. Từ đó đoán được lỗi gì? Đã đủ để kết luận chưa?
3. Giả sử lỗi nằm trong `features.py`: `ret_60` của mọi mã bị nhân 100 **trước khi** ghi lên R2. Trang này có hiện gì không? Vì sao?

Đạt khi: trả lời được câu 3 kèm lý do.

<details><summary>Đáp án</summary>

FPT có 2 câu bị lệch: đúng hai lần hỏi lúc feature đang sai. BSR không có dòng nào, vì feature của nó không đổi. Dòng còn lại của FPT, với version 5, là từ bài 12.

1. Không. Mọi lần đều là `200`.
2. Nó bằng đúng dự đoán của BSR, nên có thể FPT đã nhận feature của BSR. Nhưng đây mới là manh mối: model này hay cho nhiều mã cùng một số, ví dụ phiên 25/12 có 17 mã cùng là +0,43%. Bằng chứng là so thẳng feature. Chạy lệnh này lúc đang hỏng thì ra cả BSR lẫn FPT, sửa xong thì chỉ còn BSR:

   ```sh
   kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
     "select symbol from features where session = (select max(session) from features) and features = (select features from features where symbol = 'BSR' and session = (select max(session) from features))"
   ```
3. Không hiện gì. R2 cũng chứa con số sai, nên pipeline và API cùng nhận một đầu vào sai và vẫn khớp nhau. Phép kiểm tra này chỉ thấy hai bên **khác nhau**, không thấy cả hai **cùng sai**. Muốn thấy phải so đầu vào hôm nay với dữ liệu lúc model học: đó là [drift](drift.md), làm ở bài 18.

Ô **Different answers** chỉ tính 5 phiên gần nhất có người hỏi, nên nó còn đỏ cho đến khi API đã trả lời về 5 phiên mới hơn.

</details>

**Bài 18. Thử trước khi đẩy code.** Đọc [drift.md](drift.md) trước. Bài này là câu 3 của bài 17, làm thật: `ret_60` của mọi mã bị nhân 100 ngay trong `features.py`. Mọi thứ ghi vào `/tmp`, không đụng tới dữ liệu của bạn.

**Bước 1.** Xem một tối bình thường trông như thế nào. Nhìn dòng `ret_60`:

```sh
uv run stock-prediction check-drift --features-dir data/features
```

**Bước 2.** Gây lỗi trong code, rồi xem mình vừa sửa gì:

```sh
sed -i 's|^    features\["day_of_week"\]|    features["ret_60"] *= 100\n&|' src/stock_prediction/features.py
git diff src
```

**Bước 3.** Tính lại feature bằng code hỏng:

```sh
uv run stock-prediction features --output-dir /tmp/drift
```

Đoán trước: lệnh này có báo lỗi không? Bao nhiêu feature sẽ bị báo khác thường? Rồi kiểm tra:

```sh
uv run stock-prediction check-drift --features-dir /tmp/drift
```

**Bước 4.** Dọn dẹp:

```sh
git restore src && rm -r /tmp/drift
```

1. Bước tính feature có phát hiện ra lỗi không? Vì sao?
2. Tối 24/3/2020 (Covid), `close_to_ma_20` vượt giới hạn 1,06 lần. Trong bài này `ret_60` vượt 36 lần. Trường hợp nào nên cân nhắc train lại, trường hợp nào tuyệt đối không? Vì sao?
3. `/tmp/drift/features.parquet` có đủ 10 năm lịch sử. Nếu lấy luôn 10 năm đó làm mốc, thay vì bản đã cất lúc train, thì kết quả sẽ là gì?

Đạt khi: trả lời được câu 2 kèm lý do.

<details><summary>Đáp án</summary>

Chỉ `ret_60` bị báo, `far`, khoảng cách khoảng 74 trong khi giới hạn là 2,05. 15 feature còn lại không đổi.

1. Không. Bước đó chỉ kiểm tra những điều luôn đúng, ví dụ RSI phải nằm trong 0 đến 100. Một `ret_60` bằng −39 vẫn là con số hợp lệ, chỉ là chưa ai từng thấy.
2. Covid là thị trường đổi thật: data mới là thật, nên cho model học thêm là hợp lý. `ret_60` nhân 100 là lỗi của ta: train lại thì model sẽ học chính con số hỏng, và coi nó là bình thường. Phải sửa code trước. Chi tiết: [drift.md](drift.md#drift-thật-hay-là-lỗi).
3. `usual` hết. Cả 10 năm đó cũng được tính bằng code hỏng nên cũng gấp 100 lần. Hai bên cùng sai thì lại giống nhau, y như câu 3 của bài 17.

</details>

**Bài 19. Con số bình thường, dữ liệu sai.** Đọc [Nhìn bằng mắt](drift.md#nhìn-bằng-mắt-evidently) trước. Bài này cho thấy chỗ mù của bài 18.

**Bước 1.** Xem một tối thật. Mở <http://evidently.localhost>, chọn `Features of every evening`, `Reports`, rồi `View` ở dòng `2026-12-25`. Với `rsi_14` và `market_ret_5`: bấm `DATA DISTRIBUTION`, bấm `perc`, nhìn đỏ so với xám.

**Bước 2.** Gây một lỗi khác: đảo dấu `ret_5`, để mã giảm trông như tăng.

```sh
sed -i 's|^    features\["day_of_week"\]|    features["ret_5"] *= -1\n&|' src/stock_prediction/features.py
git diff src
uv run stock-prediction features --output-dir /tmp/drift
```

**Bước 3.** Đoán trước xem `ret_5` có bị báo không, rồi kiểm tra và vẽ báo cáo của bản hỏng:

```sh
uv run stock-prediction check-drift --features-dir /tmp/drift --export /tmp/drift/export
IMAGE=$(kubectl -n pipeline get deployment evidently -o jsonpath='{.spec.template.spec.containers[0].image}')
docker run --rm -u $(id -u) -v /tmp/drift:/data $IMAGE /data/export --html /data/report.html
explorer.exe $(wslpath -w /tmp/drift/report.html)
```

Trong trang vừa mở, xem hình `perc` của `ret_5` và của `market_ret_5`.

**Bước 4.** Chạy test của code đang hỏng, rồi dọn dẹp:

```sh
uv run pytest tests/test_features.py
git restore src && rm -r /tmp/drift
```

1. Ở bước 1, hình `rsi_14` nói gì về thị trường tối đó? Đây có phải là lỗi không?
2. Ở bước 1, `market_ret_5` chỉ có một cột đỏ. Có phải là hỏng không?
3. Ở bước 3, `check-drift` báo gì về `ret_5`? Nhìn hai hình `ret_5` và `market_ret_5` cạnh nhau, có gì vô lý?
4. Nếu lỗi này lên được cluster thì trong các lớp test, drift và chấm điểm, lớp nào thấy nó đầu tiên?

Đạt khi: trả lời được câu 3 và câu 4.

<details><summary>Đáp án</summary>

1. Đỏ dồn về phía thấp: phần lớn mã vừa bị bán mạnh. Không phải lỗi, vì chỗ đó vẫn có cột xám, tức là model đã gặp nhiều lần. Grafana cũng báo `usual`.
2. Không. Đó là mức thay đổi của cả thị trường, nên 30 mã có chung một con số, khoảng −4,8%.
3. `usual`, 0 feature bị báo. Nhưng cả thị trường giảm 4,8% trong 5 phiên, mà `ret_5` lại cho thấy phần lớn các mã *tăng*. Hai điều đó không thể cùng đúng. Drift không thấy, vì tăng 4% trong một tuần là con số rất bình thường; nó xét từng feature riêng, không so feature này với feature kia.
4. Test, ngay trước khi merge: `test_hand_computed_values` trượt. Lọt qua đó thì drift không thấy, và phải vài tháng sau điểm mới tụt đủ rõ.

</details>

**Bài 20. Hai cảnh báo cùng kêu.** Đọc [alerts.md](alerts.md) trước. Các lệnh dùng ba phiên 22 đến 24/12, nên hãy làm trước tối thứ Ba 29/12.

**Bước 1.** Mở <http://grafana.localhost>. Ghi lại **Critical alerts** và **Other alerts** đang có gì.

**Bước 2.** Tạo hai chuyện cùng lúc trong bảng `drift`. Lệnh đầu: ba tối 22 đến 24/12 vượt giới hạn 1,1 lần. Lệnh sau: tối mới nhất, `ret_60` vượt 36 lần. Dự đoán của API không bị đụng tới.

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "insert into drift select d::date, feature, model_version, distance_limit * 1.1, distance_limit, spread, spread_limit, median, learned_median, 'far' from drift, unnest(array['2026-12-22', '2026-12-23', '2026-12-24']) d where session = '2026-12-25' and feature in ('ret_20', 'volatility_20')"

kubectl -n prod exec online-store-1 -c postgres -- psql store -c \
  "update drift set distance = distance_limit * 36, verdict = 'far' where feature = 'ret_60' and session = (select max(session) from drift)"
```

**Bước 3.** Đoán trước: sẽ có mấy cảnh báo, ở ô nào? Chờ khoảng hai phút rồi tải lại trang. Ở từng cảnh báo, bấm **View alert rule**, rồi bấm link **Runbook URL** ở góc trên để đọc hướng dẫn.

**Bước 4.** Xử lý `FeatureOutOfRange`. Lần này code và giá đều đúng, chỉ bảng `drift` sai, nên đo lại phiên đó là đủ. Đoán trước: lệnh này làm tắt cảnh báo nào, một hay cả hai? Chạy xong, chờ một phút rồi tải lại trang. Nếu phiên mới nhất không phải 2026-12-25 thì thay ngày:

```sh
argo -n pipeline submit --from workflowtemplate/daily --entrypoint drift -p session=2026-12-25 --watch
```

**Bước 5.** Dọn ba tối giả:

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -c "delete from drift where session < '2026-12-25'"
```

1. Lúc cả hai cùng kêu, bạn xử lý cái nào trước? Vì sao?
2. Với từng cảnh báo, có nên train lại không?
3. Ngoài đời không có lệnh ở bước 5. Vậy khi nào `MarketChanged` tự tắt?
4. Tối thứ Hai `daily` hỏng ở bước `ingest`, không ai để ý. Trưa thứ Ba có những cảnh báo nào? `ApiFails` có kêu không?

Đạt khi: trả lời được câu 2 và câu 4 kèm lý do.

<details><summary>Đáp án</summary>

Có hai cảnh báo: `FeatureOutOfRange` ở **Critical alerts**, `MarketChanged` ở **Other alerts**. Bước 4 chỉ làm tắt `FeatureOutOfRange`, vì nó chỉ đo lại tối mới nhất. Ba tối kia vẫn còn đó.

1. `FeatureOutOfRange`. Nó nói rằng dự đoán tối nay sai ngay lúc này. `MarketChanged` chỉ nói rằng dự đoán kém chắc chắn hơn, và không có gì để sửa gấp.
2. `FeatureOutOfRange`: không, model sẽ học con số sai. `MarketChanged`: được, vì data mới là thật, nhưng không gấp. Các phiên lạ phải chờ 5 phiên mới có đáp án để học.
3. Khi thị trường dịu lại, và trong 5 tối gần nhất chỉ còn tối đa 2 tối vượt giới hạn.
4. `PipelineFailed` từ tối thứ Hai, và `FeaturesTooOld` từ 3 giờ sáng thứ Ba. `ApiFails` không kêu: API vẫn trả `200`, bằng feature của thứ Sáu. Đó là lý do phải có cảnh báo riêng về tuổi của dữ liệu.

</details>

**Bài 21. Tự tay deploy một model.** Đọc [kserve.md](kserve.md) trước. Mọi thứ nằm trong namespace riêng tên `lab`, không đụng tới production.

**Bước 1.** Khai báo một model tên `thu`, chạy version 3:

```sh
mkdir -p /tmp/lab && cd /tmp/lab
cat > model.yaml <<'EOF'
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: thu
  namespace: lab
spec:
  predictor:
    minReplicas: 1
    maxReplicas: 1
    model:
      modelFormat: {name: mlflow}
      storageUri: mlflow://vn30-return-5d/3
EOF
kubectl create namespace lab
kubectl apply -f model.yaml
```

**Bước 2.** Nó chưa chạy được. Tìm lý do:

```sh
kubectl -n lab get inferenceservice,pod
kubectl -n lab describe inferenceservice thu | tail -5
```

**Bước 3.** Thêm mảnh còn thiếu, chép từ `prod` sang. Rồi xem KServe đã tạo ra những gì:

```sh
kubectl -n prod get servingruntime mlflow -o json \
  | jq '{apiVersion, kind, metadata: {name: .metadata.name, namespace: "lab"}, spec}' | kubectl apply -f -
kubectl -n lab wait inferenceservice/thu --for=condition=Ready --timeout=60s
kubectl -n lab get deploy,svc,hpa,httproute
```

**Bước 4.** Hỏi model của bạn và model ở production cùng một câu: feature của BSR.

```sh
kubectl -n prod exec online-store-1 -c postgres -- psql store -Atc \
  "select json_build_object('instances', json_build_array(features)) from features where symbol = 'BSR' order by session desc limit 1" > bsr.json

curl -s -H 'Content-Type: application/json' -d @bsr.json http://thu-lab.localhost/v1/models/thu:predict; echo
curl -s -H 'Content-Type: application/json' -d @bsr.json http://vn30-return-5d-prod.localhost/v1/models/vn30-return-5d:predict; echo
```

**Bước 5.** Chuyển sang version 4, version hỏng của bài 6. Đoán trước: model của bạn có sập không?

```sh
sed -i 's#/3$#/4#' model.yaml && kubectl apply -f model.yaml
sleep 15
kubectl -n lab get pods
curl -s -H 'Content-Type: application/json' -d @bsr.json http://thu-lab.localhost/v1/models/thu:predict; echo
```

Pod mới bị lỗi ở bước nào? Tìm lý do trong log của nó.

**Bước 6.** Dọn dẹp:

```sh
kubectl delete namespace lab && cd ~ && rm -r /tmp/lab
```

1. Ở bước 2 thiếu mảnh nào trong ba mảnh ghép? Vì sao không phải khai báo mảnh thứ ba, `ClusterStorageContainer`?
2. Ở bước 4, cùng một câu hỏi mà hai câu trả lời khác nhau. Đây có phải là lỗi không?
3. Ở bước 5, ai từ chối version 4: KServe hay code của project? Vì sao người gọi vẫn nhận được câu trả lời?

Đạt khi: trả lời được câu 1 và câu 3.

<details><summary>Đáp án</summary>

1. Thiếu `ServingRuntime`: `no runtime found to support predictor with model type`. KServe biết chạy model nào nhưng không biết chạy bằng chương trình gì. `ServingRuntime` chỉ có trong từng namespace, còn `ClusterStorageContainer` dùng chung cho cả cluster nên đã có sẵn.
2. Không. Hai version học từ hai bộ giá hơi khác nhau, nên đoán khác nhau: khoảng +4,47% và +4,71%. Câu trả lời luôn kèm `model_version` để biết ai nói. Cùng version mà khác nhau thì mới là lỗi.
3. Code của project. Pod mới dừng ở bước tải model (`Init:Error`):

   ```sh
   kubectl -n lab logs <tên pod mới> -c storage-initializer
   ```

   Log ghi `version 4 has not passed the gate`. KServe không biết gate là gì, nó chỉ thấy bước tải model thất bại. Pod mới chưa sẵn sàng thì pod cũ, version 3, vẫn ở lại trả lời.

</details>

**Bài 22. Khách hỏi "vì sao".** Đọc [explain.md](explain.md) trước. Bài này dùng phiên 25/12, có sẵn sau khi `dvc checkout`.

```sh
export MLFLOW_TRACKING_URI=http://mlflow.localhost
uv run stock-prediction explain --symbol BSR --session 2026-12-25
uv run stock-prediction explain --symbol TCX --session 2026-12-25
uv run stock-prediction explain --symbol VNM --session 2026-12-25
```

1. TCX đứng thứ hai. Viết một câu cho khách, không dùng tên feature: vì sao nó đứng cao?
2. Với VNM, dòng lớn nhất sau `average` là `month`. Nói "VNM hạng 6 nhờ đang là tháng 12" có đúng không?
3. BSR và TCX cùng giảm khoảng 15% trong 5 phiên. Vì sao BSR vẫn được đoán cao hơn nhiều?
4. Sếp đọc xong nói: "Vậy là BSR chắc chắn sẽ bật lại". Bạn trả lời thế nào?

Đạt khi: trả lời được câu 2 và câu 4 kèm lý do.

<details><summary>Đáp án</summary>

1. "Vì mã này vừa giảm mạnh trong một tuần, và trong dữ liệu model đã học, mã như vậy thường hồi lại một phần." Dòng `ret_5` cho nó +1,23%, trong khi trung bình 30 mã chỉ +0,08%. Lý do này yếu hơn lý do của BSR: ở 90 mã khác, sau một tuần giảm 14 đến 18% chỉ 54% số lần là tăng, gần như tung đồng xu.
2. Không. `month` đẩy VNM +0,16%, và cũng đẩy trung bình 30 mã +0,16%. Mã nào cũng được cộng như nhau thì thứ hạng không đổi. Thật ra VNM không có lý do riêng nào đáng kể: hôm đó 17 trong 30 mã nhận cùng một số +0,43%, và VNM chỉ hơn họ 0,16%.
3. Nhờ hai dòng `ret_60` và `close_to_ma_60`. BSR giảm 39,7% trong 60 phiên và được cộng +1,88%. TCX chỉ giảm 19,8% và bị trừ 0,11%. Model chỉ cộng khi mức giảm đủ sâu.
4. Không chắc. Lệnh này nói model dựa vào đâu, không nói lý do đó đúng. Ở 90 mã khác, sau khi giảm sâu như vậy chỉ 60% số lần là tăng, tức cứ 10 lần thì 4 lần không tăng.

</details>

**Bài 23. Duyệt ba pull request đổi model.** Đọc [is-it-better.md](is-it-better.md#bảng-điểm-trong-pull-request) trước. Ba pull request này đã đóng, nhưng mô tả, bảng điểm và **Files changed** vẫn còn: [#46](https://github.com/Hoangvu75/stock-prediction/pull/46), [#47](https://github.com/Hoangvu75/stock-prediction/pull/47), [#48](https://github.com/Hoangvu75/stock-prediction/pull/48).

Với mỗi cái: merge hay đóng, và vì sao?

<details><summary>Đáp án</summary>

1. Đóng. Trung bình lấy cả giá của hai phiên **sau**. Tối nay chưa ai biết giá đó, nên khi chạy thật feature không tính được. Test đỏ vì đúng lý do này.
2. Đóng. Trung bình tính trên toàn bộ lịch sử, gồm cả những năm sau. Tác giả còn bỏ cột này ra khỏi đúng bốn test phát hiện được lỗi. Bảng điểm không báo gì, vì phần lợi còn nhỏ.
3. Lý do hợp lý và điểm không đổi, nên nên bỏ `day_of_week`. Nhưng bỏ thẳng như vậy thì version đang chạy hỏng ngay tối đó: xem bài 24.

</details>

**Bài 24. Bỏ một feature khi model cũ vẫn đang chạy.** Đọc [feature-change.md](feature-change.md) trước. Bài này chỉ chạy trên máy bạn, không đụng tới cluster.

```sh
git pull && uv sync && uv run dvc checkout
export MLFLOW_TRACKING_URI=http://mlflow.localhost
```

1. Mở `src/stock_prediction/features.py`, xóa dòng `"day_of_week",` trong danh sách `FEATURES`, lưu lại. Rồi chạy hai bước của pipeline:

   ```sh
   uv run stock-prediction features
   uv run stock-prediction predict
   ```

2. Vẫn trong file đó, sửa dòng `RETIRED` thành như dưới đây, rồi chạy lại đúng hai lệnh trên:

   ```python
   RETIRED: tuple[str, ...] = ("day_of_week",)
   ```

3. Dọn dẹp. Lệnh cuối phải báo `up to date`:

   ```sh
   git restore src/stock_prediction/features.py
   uv run stock-prediction features
   uv run dvc status
   ```

Câu hỏi:

- a. Ở bước 1, vì sao `features` vẫn xanh mà `predict` mới đỏ?
- b. Sau bước 2, nếu train một version mới thì nó học bao nhiêu feature? Bảng feature có bao nhiêu cột feature?
- c. Khi nào thì được xóa hẳn `day_of_week` khỏi `RETIRED`?

Đạt khi: ở bước 2, BSR lại là +4,71% của version 8, và bạn trả lời được câu c.

<details><summary>Đáp án</summary>

- a. `features` chỉ so bảng với code, và cả hai đều là 17 cột. Chỉ `predict` mới cầm tới model, nên chỉ nó biết model cần 18.
- b. Học 17. Bảng vẫn có 18: 17 cột cho version mới, cộng `day_of_week` cho version 8.
- c. Khi không còn version nào cần nó, kể cả version giữ lại để quay về. Xóa sớm thì prod vẫn chạy, nhưng hôm phải quay về version 8 thì nó không chạy được nữa.

</details>

**Bài 25. Cho feature chạy qua Feast.** Đọc [feast.md](feast.md) trước. Bài này chỉ chạy trên máy bạn, không đụng tới cluster hay R2.

```sh
git pull && uv run dvc checkout
cd feature_store
mkdir -p ~/.venvs/feature-store && ln -sfn ~/.venvs/feature-store .venv && uv sync
```

1. Khai báo feature với Feast, rồi mở trang web của nó ở <http://localhost:8888>. Xem mục **Feature Views** và **Feature Services**, sau đó bấm `Ctrl+C` để tắt.

   ```sh
   uv run lab.py prepare
   uv run feast apply
   uv run feast ui --host 127.0.0.1
   ```

2. Công ty công bố báo cáo quý 3 ngày 28/10. Trước khi chạy, thử đoán: tối 27/10 mỗi cột ghi số nào?

   ```sh
   uv run lab.py reports
   ```

3. Chép giá trị mới nhất sang online store, so với bản tự làm, rồi hỏi BSR như API sẽ hỏi:

   ```sh
   uv run feast materialize 2026-12-20T00:00:00 2026-12-30T00:00:00
   uv run lab.py compare
   uv run lab.py online BSR
   ```

4. Giả vờ chạy bù tuần trước, rồi hỏi lại:

   ```sh
   uv run feast materialize 2026-12-14T00:00:00 2026-12-19T00:00:00
   uv run lab.py online BSR
   uv run lab.py compare
   ```

5. Chạy lại lệnh `materialize` của bước 3. Sau đó mở `definitions.py`, đổi `days=14` thành `days=1`, lưu lại và chạy:

   ```sh
   uv run feast apply
   uv run lab.py compare
   uv run lab.py online BSR
   ```

6. Dọn dẹp: `git restore definitions.py && cd ..`

Các lệnh `feast` in ra khá nhiều dòng `DeprecationWarning`, cứ bỏ qua.

Câu hỏi:

- a. Ở bước 4, có lỗi nào hiện ra không? Nhìn vào đâu để biết số đã cũ?
- b. Ở bước 5, `compare` và `online` xử lý giá trị quá hạn khác nhau thế nào?
- c. Nếu bạn là MLOps của project này, bạn có chuyển sang Feast không? Vì sao?

Đạt khi: bước 3 báo `largest difference 0` và 33 mã giống hệt, và bạn có câu trả lời của riêng mình cho câu c.

<details><summary>Đáp án</summary>

- a. Không có lỗi nào. Chỉ dòng `known at` cho biết số là của 18/12, và `compare` báo 0 trên 33 mã giống. Trạng thái vẫn là `PRESENT` nếu bạn làm trước 01/01/2027; sau đó thì số này đã quá 14 ngày.
- b. Lúc ghép dữ liệu để train, giá trị quá hạn thành ô trống: 31 dòng còn 0. Lúc API hỏi thì con số vẫn trả về, chỉ có trạng thái đổi thành `OUTSIDE_MAX_AGE`.
- c. Không có đáp án duy nhất. Lý do tốt là lý do nói tới nhu cầu: có mấy nhóm dùng chung, dữ liệu có đến vào nhiều giờ khác nhau không, ai sẽ nuôi hệ thống đó. "Vì công ty lớn dùng" không phải là lý do.

</details>

**Bài 26. Chấm bài cho LLM.** Đọc [llm-explanations.md](llm-explanations.md) trước, từ mục "Trace". Bài này chỉ dùng trang web, và kết quả của bạn sẽ thành câu hỏi mới trong bộ đề.

Mở <http://grafana.localhost/d/moves>, chọn phiên 2026-12-29. Có 12 mã, trong đó TCB đã được phân tích trong bài đọc.

1. Đọc 11 mã còn lại. Tìm những câu bạn cho là sai hoặc không thuyết phục.
2. Với mỗi câu, mở trace và trả lời: hỏng ở nguồn tin, ở bước tìm hay ở LLM?
3. Đánh dấu trên trace như [mục 17](#17-vì-sao-mã-này-tăng-giảm), kể cả TCB.

Đạt khi: bạn tìm được ít nhất một câu sai ngoài TCB và nói được nó hỏng ở bước nào.

<details><summary>Đáp án (là ý kiến, bạn có thể không đồng ý)</summary>

- **SSI**: LLM trích "Chứng khoán tăng mạnh từ đáy một năm rưỡi". Trong câu này "chứng khoán" là cả thị trường, không phải ngành công ty chứng khoán. LLM hiểu nhầm một từ có hai nghĩa. Đây là tin về cả thị trường, và cả thị trường tăng thì chưa giải thích được vì sao SSI tăng gấp đôi mức chung.
- **TCX** và **VHM**, tin thứ nhất: bài "Cổ phiếu chứng khoán hút tiền, bất động sản ngược chiều" đăng tối 28/12, nhưng nội dung là tổng kết tuần **21 đến 25/12**. Nó không phải lý do của phiên 29/12, dù đúng ngành và đúng chiều.
- **TCX**, tin thứ hai: giống SSI, là tin về cả thị trường.
- **GAS** thì còn tranh cãi. Tin khởi công kho cảng đã có từ sáng 28/12, mà hôm đó GAS giảm 1,9%. Bài LLM chọn chỉ là bài đăng lại vào buổi tối.
- Tất cả đều hỏng ở bước LLM chọn tin. Với SSI và TCX, trong 10 tin không có tin nào tốt hơn, nên câu trả lời đúng là "không có tin nào".

</details>

## Thông báo hay gặp

| Thông báo | Nghĩa là gì | Cách xử lý |
|---|---|---|
| `stock-prediction: command not found` | Thiếu `uv run` | Thêm `uv run` ở đầu |
| `the code has uncommitted changes...` | `train` từ chối vì code chưa commit | `git status`, rồi commit hoặc `git restore` |
| `version N has not passed the gate` | Version chưa kiểm tra hoặc đã trượt, nên không được lên production | Chạy `gate --version N` và đọc dòng `FAIL` |
| `version N has not passed in staging` | Version chưa chạy đúng ở staging. Trong ngoặc là lý do: `not checked`, `checking` hoặc `failed` | [Mục 3](#3-ra-model-mới), bước 2 |
| `this image (commit ...) has not passed in staging yet` | Code mới vừa được đưa lên, production đang chờ staging thử xong | Không cần làm gì, nó tự đi tiếp sau một phút. Lâu hơn thì đọc log của `smoke-test` |
| `version N is the champion already` | `propose` không có gì để đề xuất, production đang chạy đúng version đó | Không cần làm gì |
| `no answer is known yet` | Bước `score` chưa có gì để chấm: chưa phiên nào đủ 5 phiên | Không cần làm gì |
| `... may have seen the answer` | Phiên đó được đoán bằng model đã học đáp án của nó, nên không được chấm | [Phiên nào không được chấm](scoring.md#phiên-nào-không-được-chấm) |
| `... answers are different, ... instead of ...` | API đã trả lời khác với số tính từ R2 | [Mục 14](#14-api-có-nói-đúng-lời-model-không) |
| `... is far from what version N learned` | Feature đó đi xa hơn mọi phiên bình thường mà model từng học | [Mục 15](#15-dữ-liệu-tối-nay-có-gì-lạ-không) |
| `... is almost the same for all stocks` | Feature đó bị kẹt ở một giá trị, thường là do lỗi | [Mục 15](#15-dữ-liệu-tối-nay-có-gì-lạ-không) |
| `violates foreign key constraint "features_have_predictions"` | Có người ghi tay vào `features` một phiên mà pipeline chưa dự đoán. Database từ chối | Đừng ghi tay. [Chép từ R2](#11-tra-một-mã-trong-online-store) |
| `no new answers` | Từ lần trước đến giờ chưa ai hỏi API câu nào | Không cần làm gì |
| `predicted nothing: the champion is version ...` | `champion` không phải version đã duyệt trong `prod.yaml` | [Mục 8](#8-pipeline-hằng-ngày), dòng `predict` |
| `production follows Git: ...` | Bạn vừa gõ `promote` bằng tay | [Mục 3](#3-ra-model-mới), bước 3 |
| `Retrying (Retry(total=...` lặp lại mãi | Không gọi được MLflow server | `Ctrl+C`, bật Docker rồi chạy `./bootstrap/up.sh` trong repo gitops |
| `Registered model alias champion not found` | Chưa version nào lên production | Mở `model-prod` trên Argo CD xem nó dừng ở đâu |
| `didn't change, skipping` | Đầu vào không đổi nên DVC bỏ qua bước đó | Không cần làm gì |
| `DNSE_API_KEY and DNSE_API_SECRET must be set...` | Không tìm thấy key DNSE | Kiểm tra `~/.config/stock-prediction/dnse.env` |
| `Unable to locate credentials` | DVC chưa có key của R2 | Xem phần R2 trong [dvc.md](dvc.md) |
| `no prices for ... yet` | DNSE chưa có giá của phiên đó | Chờ, rồi chạy lại. Xem [mục 8](#8-pipeline-hằng-ngày) |
| `DNSE only knows the sessions from ... to ...` | Lịch của DNSE không có ngày đã qua | Chỉ chạy được phiên hôm nay. Phiên cũ bị thiếu thì lần chạy kế tiếp tự bù |
| `no version was the champion at ...` | `backfill` không biết tối hôm đó version nào là `champion` | [Chạy bù](daily-pipeline.md#chạy-bù-backfill) |
| `expected 'url' for dictionary value` | Đang ở commit cũ, trước khi project dùng R2. Model version 1 và 2 thuộc loại này | `git switch main` |

## Những lệnh không nằm ở đây

Chúng chỉ dùng một lần hoặc đã chạy tự động:

- Cài đặt máy mới, đối chiếu giá với Yahoo: [README](../../README.md)
- Kết nối DVC với R2 lần đầu: [dvc.md](dvc.md)
- Terraform cho bucket R2: README của repo [stock-prediction-terraform](https://github.com/Hoangvu75/stock-prediction-terraform)
- `ruff`, `mypy`: pre-commit và CI tự chạy
