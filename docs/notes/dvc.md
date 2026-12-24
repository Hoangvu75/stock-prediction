# DVC

## Nó giải quyết vấn đề gì

Một model sinh ra từ hai thứ: code và dữ liệu. Git giữ được code, nhưng không hợp để giữ file dữ liệu lớn, và repo này public nên không được để lộ giá. Trong khi đó dữ liệu cũ có thể bị sửa: khi một mã chia cổ tức, giá điều chỉnh của mọi ngày trước đó đổi theo. Không giữ lại bản đã dùng thì không bao giờ dựng lại được model cũ.

DVC tách làm hai: **Git giữ hash, DVC giữ dữ liệu.**

| DVC | Tương tự trong DevOps |
|---|---|
| File `.dvc` và `dvc.lock`: chứa hash, nằm trong Git | Manifest ghi image theo digest |
| Cache `.dvc/cache`: chứa dữ liệu thật, trên máy bạn | Image đã kéo về máy |
| Remote: chứa dữ liệu thật, dùng chung | Container registry |
| `dvc push`, `dvc pull` | `docker push`, `docker pull` |
| `dvc.yaml` và `dvc repro` | `Makefile`: chỉ chạy lại bước có đầu vào thay đổi |

## Dùng trong project này

```
ingest ──> data/raw/prices_dnse.parquet         dvc add: ghi hash vào file .dvc
                    │
                    v
           validate ──> features ──> evaluate ──> backtest   dvc repro: ghi hash vào dvc.lock
                                        │            │
                                        v            v
                                  metrics.json  backtest.json   nằm thẳng trong Git
```

| File trong Git | Nội dung |
|---|---|
| [prices_dnse.parquet.dvc](../../data/raw/prices_dnse.parquet.dvc) | Hash của dữ liệu gốc |
| [dvc.yaml](../../dvc.yaml) | Bốn bước: lệnh, đầu vào (`deps`, `params`), đầu ra (`outs`) |
| [params.yaml](../../params.yaml) | Tham số của các model. Đổi tham số thì `evaluate` chạy lại |
| [dvc.lock](../../dvc.lock) | Hash của mọi đầu vào và đầu ra ở lần chạy gần nhất. DVC tự ghi, không sửa tay |
| [metrics.json](../../metrics.json), [backtest.json](../../backtest.json) | Điểm của các model và kết quả mua bán thử, để pull request cho thấy chúng thay đổi ra sao |

**Vì sao `ingest` không nằm trong pipeline?** Hôm nay tải và ngày mai tải sẽ ra kết quả khác nhau, nên không thể "chạy lại ra đúng như cũ". Vì vậy ta chụp lại kết quả bằng `dvc add` và coi nó là điểm bắt đầu.

**Vì sao `uv.lock` là đầu vào của mọi bước?** Đổi phiên bản thư viện có thể đổi kết quả. Cái giá là cập nhật một thư viện không liên quan cũng làm pipeline chạy lại, mất chưa đến một phút.

**Nối với MLflow:** hash của `features.parquet` trong `dvc.lock` chính là tag `features_md5` trong MLflow. Từ một model, bạn tìm được đúng dữ liệu đã train ra nó.

## Các lệnh hay dùng

| Lệnh | Làm gì |
|---|---|
| `uv run dvc status` | Có gì thay đổi so với lần chạy gần nhất? |
| `uv run dvc repro` | Chạy lại những bước cần chạy |
| `uv run dvc metrics diff` | Điểm thay đổi thế nào so với commit gần nhất? |
| `uv run dvc params diff` | Tham số thay đổi thế nào so với commit gần nhất? |
| `uv run dvc add <file>` | Chụp lại phiên bản hiện tại của một file dữ liệu |
| `uv run dvc checkout` | Đưa dữ liệu về đúng phiên bản mà Git đang trỏ tới, lấy từ cache |
| `uv run dvc push`, `uv run dvc pull` | Gửi lên và lấy về từ remote |
| `uv run dvc dag` | Vẽ sơ đồ pipeline. Màn hình đứng lại thì nhấn `q` để thoát |
| `uv run dvc list . data -R --dvc-only` | DVC đang quản những file nào? |

Quy trình khi train trên dữ liệu mới:

```
ingest → dvc add → dvc repro → git commit → dvc push → train
```

`train` đứng cuối vì nó từ chối chạy khi còn thay đổi chưa commit.

## Remote trên Cloudflare R2

Dữ liệu dùng chung nằm trong bucket riêng tư `stock-prediction-dvc`, tạo bằng Terraform ở repo [stock-prediction-terraform](https://github.com/Hoangvu75/stock-prediction-terraform). R2 dùng cùng API với S3, nên DVC coi nó như S3. Bucket nằm ngoài cluster: xóa cluster dựng lại thì dữ liệu vẫn còn.

Cấu hình chia làm ba nơi, vì repo này public:

| Ở đâu | Chứa gì | Trong Git? |
|---|---|---|
| `.dvc/config` | Tên bucket | Có |
| `.dvc/config.local` | Địa chỉ R2 (có Account ID) và đường dẫn tới file key | Không |
| `~/.config/stock-prediction/r2.credentials` | Key | Không, nằm ngoài repo |

Máy mới cần tạo hai phần dưới, một lần duy nhất, từ file `cloudflare.env` (cách lấy ở README của repo Terraform):

```sh
(
  umask 077
  set -a; source ~/.config/stock-prediction/cloudflare.env
  printf '[default]\naws_access_key_id = %s\naws_secret_access_key = %s\n' \
    "$AWS_ACCESS_KEY_ID" "$AWS_SECRET_ACCESS_KEY" > ~/.config/stock-prediction/r2.credentials
  uv run dvc remote modify --local storage endpointurl "https://$CLOUDFLARE_ACCOUNT_ID.r2.cloudflarestorage.com"
  uv run dvc remote modify --local storage credentialpath ~/.config/stock-prediction/r2.credentials
)
uv run dvc pull
```

## Tự thực hành

Làm trên nhánh `main`, sau khi `git status` báo sạch.

**1. Mất dữ liệu rồi lấy lại**

```sh
rm -r data/features
uv run dvc status
uv run dvc checkout
```

**2. Sửa tham số và xem điểm thay đổi**

```sh
sed -i 's/alpha: .*/alpha: 1.0/' params.yaml
uv run dvc params diff
uv run dvc repro
uv run dvc metrics diff
```

Để ý những bước nào được bỏ qua. Xem xong thì trả lại như cũ:

```sh
git restore params.yaml metrics.json backtest.json dvc.lock
uv run dvc checkout
```

**3. Lấy dữ liệu mới, rồi quay về dữ liệu cũ**

```sh
git switch -c data/thu
uv run stock-prediction ingest
uv run dvc status
uv run dvc add data/raw/prices_dnse.parquet
uv run dvc repro
uv run dvc metrics diff
git commit -am "data: thử dữ liệu mới"
```

Quay về bản cũ:

```sh
git switch main
uv run dvc checkout
uv run dvc repro
```

Muốn sang lại bản mới thì `git switch data/thu` rồi `uv run dvc checkout`. Chơi xong, đứng ở `main` và xóa nhánh thử: `git branch -D data/thu`.

**4. Mất cả dữ liệu lẫn cache, như khi đổi máy**

Bài này cất cache sang chỗ khác thay vì xóa, để không mất gì nếu có sự cố:

```sh
uv run dvc status -c                  # phải báo "in sync" rồi mới làm tiếp
mv .dvc/cache ~/dvc-cache-cu
rm -r data/features
uv run dvc checkout                   # lỗi, vì cache trống
uv run dvc pull                       # lấy về từ R2
uv run dvc status
```

Xong thì trả cache cũ về chỗ: `rm -r .dvc/cache && mv ~/dvc-cache-cu .dvc/cache`.

**Câu hỏi**

1. Ở bài 2, vì sao `validate` và `features` được bỏ qua?
2. Ở bài 3, `dvc metrics diff` không in ra gì dù dữ liệu đã đổi. Vì sao? Nếu nó báo điểm thay đổi thì bạn nghi ngờ điều gì?
3. Chạy `git show --stat data/thu`: commit đó có những file nào? Dữ liệu thật nằm ở đâu?
4. Đồng nghiệp clone repo này về rồi chạy `dvc checkout`. Chuyện gì xảy ra?

<details>
<summary>Đáp án</summary>

1. Bạn chỉ sửa `ridge` trong `params.yaml`, và trong `dvc.yaml` chỉ `evaluate` khai báo nó là đầu vào. `backtest` chạy lại vì dự đoán đã đổi.
2. Điểm chỉ tính trên các phiên trước 2026, nên thêm vài phiên mới không ảnh hưởng. Nếu điểm đổi thì **quá khứ đã bị sửa**, thường là do giá điều chỉnh sau khi chia cổ tức. Đó chính là lý do cần DVC.
3. Chỉ có `prices_dnse.parquet.dvc` và `dvc.lock`, mỗi file vài dòng hash. Dữ liệu thật nằm trong `.dvc/cache` trên máy bạn.
4. Lỗi, vì cache của họ trống. Họ cần `dvc pull` để lấy từ R2, và phải được cấp key. Người không có key vẫn đọc được code và hash, nhưng không lấy được giá.

</details>

## Lưu ý khi vận hành

- **Quên `dvc push` là lỗi hay gặp nhất.** Git đã có hash nhưng remote chưa có dữ liệu, giống như deploy một manifest trỏ tới image chưa push. `uv run dvc status -c` cho biết còn thiếu gì.
- **`git switch` không đổi dữ liệu.** Sau khi chuyển nhánh phải chạy `dvc checkout`. `dvc install` có thể tạo Git hook làm việc này tự động.
- **Hash tính trên byte của file, không phải trên số liệu.** Cùng một bảng giá, ghi bằng pyarrow 27 và pyarrow 26 ra hai hash khác nhau. Hash khác nhau chưa chắc số liệu khác nhau, nhưng hash giống nhau thì số liệu chắc chắn giống nhau.
- **Lỗi `requires 'dvc-s3'`:** thiếu gói phụ cho S3. Project cài sẵn bằng `dvc[s3]`.
