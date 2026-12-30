# Ôn lại MLOps

Bài này gom những ý chính của cả project vào một chỗ. Đọc phần 1 đến 3 để nhớ lại, rồi tự trả lời các câu ở phần 4 trước khi mở đáp án. Chỗ nào quên thì theo link về bài gốc.

- [1. Ý quan trọng nhất](#1-ý-quan-trọng-nhất)
- [2. Đường đi của một model](#2-đường-đi-của-một-model)
- [3. Những cặp dễ nhầm](#3-những-cặp-dễ-nhầm)
- [4. Tự kiểm tra bằng tình huống](#4-tự-kiểm-tra-bằng-tình-huống)
- [5. Từ tiếng Anh hay gặp](#5-từ-tiếng-anh-hay-gặp)
- [6. Những thứ project này chưa dạy](#6-những-thứ-project-này-chưa-dạy)

## 1. Ý quan trọng nhất

**Phần mềm thường hỏng thì báo lỗi. Hệ thống ML hỏng thì vẫn trả lời, chỉ là trả lời sai.**

| Đã xảy ra trong project | Hệ thống báo gì |
|---|---|
| Đưa cho LightGBM đủ 18 feature của BSR nhưng ngược thứ tự: +4,71% thành +4,09% | Không có lỗi |
| Ai đó sửa một feature của FPT trong database: +0,43% thành +2,57% | API vẫn trả `200` |
| Đáp án lúc train bị ghi nhầm đơn vị, model đoán từ −232% đến +149% | Điểm vẫn 0,0417, y như model khỏe |
| Hai nơi dùng hai version, bản tin và app nói ngược nhau | Pipeline xanh cả 16 bước |

Gần như mọi thứ trong MLOps đều sinh ra để trả lời một câu: *làm sao biết nó sai, khi không có lỗi nào hiện ra?*

## 2. Đường đi của một model

### Dữ liệu và feature

**Feature** là những gì đã biết vào tối ngày T. **Target** là điều cần đoán, ở đây là giá thay đổi bao nhiêu sau 5 phiên.

Hai lỗi lớn nhất của cả nghề nằm ở bước này:

- **Leakage:** feature nhìn thấy tương lai. Lấy trung bình 20 phiên mà lỡ tính cả 10 phiên *sau* thì tỉ lệ đoán đúng chiều nhảy từ 47,9% lên 72,1%. Điểm đẹp, chạy thật thì sai.
- **Skew:** lúc train và lúc phục vụ tính khác nhau. Cách tránh là một package tính feature dùng cho mọi nơi.

Câu tự hỏi cho mọi feature: *tối ngày T đã có đủ số để tính nó chưa?* Báo cáo quý 3 phải ghép theo ngày **công bố**, không theo ngày hết quý.

Đọc lại: [features-and-leakage.md](features-and-leakage.md), [pandera.md](pandera.md), [feast.md](feast.md).

### Chấm điểm

| Luật | Vì sao |
|---|---|
| Luôn có **baseline** | Đoán đúng chiều 51,3% nghe ổn, cho tới khi biết luôn nói "tăng" cũng đúng 51,1% |
| Chia theo **thời gian**, không trộn ngẫu nhiên | Trộn ngẫu nhiên làm tỉ lệ đúng chiều nhảy từ 50,4% lên 72,1%, vì model đã học ngày hôm trước và hôm sau của ngày phải đoán |
| Tách ba phần: dò tham số, thi, **holdout** | Chọn bộ tham số tốt nhất trên đề nào thì điểm trên đề đó luôn đẹp hơn thực lực. Holdout chỉ dùng một lần |
| Biết **mức nhiễu** trước khi so hai điểm | Chỉ đổi seed, điểm đã tự nhảy từ 0,038 đến 0,048 |

Kết quả của project: 0,042 trên 2022–2025, −0,005 trên holdout 2026. Model yếu, và ta biết chắc là nó yếu. Biết được điều đó cũng là kết quả của việc chấm cho đúng.

Đọc lại: [evaluation.md](evaluation.md), [is-it-better.md](is-it-better.md), [optuna.md](optuna.md), [backtest.md](backtest.md).

### Dựng lại được

Model = **code + dữ liệu + tham số + thư viện**. Thiếu một thứ là không dựng lại được.

| Thứ | Ai giữ |
|---|---|
| Code, tham số, phiên bản thư viện | Git |
| Dữ liệu | DVC: hash trong Git, file thật trên R2 |
| Lần train nào, điểm bao nhiêu, từ commit nào | MLflow tracking |
| Version nào đang được dùng | MLflow registry, đi theo Git |

Đọc lại: [dvc.md](dvc.md), [mlflow.md](mlflow.md).

### Lên production

Mỗi cửa trả lời một câu hỏi khác nhau, nên không bỏ được cửa nào:

| Cửa | Câu hỏi | Lỗi điển hình nó bắt |
|---|---|---|
| [Gate](quality-gate.md) | Model đoán có đủ tốt không, có bị hỏng không? | Học từ đáp án sai |
| [Staging](promotion.md) | Server có trả đúng số của model không? | Khác thư viện, thiếu feature |
| Người duyệt | Thay đổi này có lý do không? | Thứ chưa ai viết thành luật |
| [Canary](canary.md) | Gặp người dùng thật có ổn không? | Chậm hơn, đoán khác hẳn bản cũ |

Không cửa nào nói được model sẽ đoán đúng tương lai.

### Phục vụ

- **Batch:** tính sẵn mỗi tối, ghi vào bảng. Hợp khi biết trước sẽ bị hỏi gì.
- **Online:** hỏi model ngay lúc có người gọi. Bắt buộc với chống gian lận, vì không biết trước ai sẽ quẹt thẻ.
- **Offline store** giữ toàn bộ lịch sử để train. **Online store** giữ giá trị mới nhất để API lấy thật nhanh. Chỉ chép một chiều, từ offline sang online.
- **Prediction log** ghi lại đã trả lời gì, bằng version nào, cho phiên nào. Thiếu nó thì sau này không chấm được.

Đọc lại: [model-server.md](model-server.md), [prediction-api.md](prediction-api.md), [online-store.md](online-store.md), [kserve.md](kserve.md).

### Giám sát

Ba câu hỏi, biết đáp án vào ba lúc khác nhau:

| Câu hỏi | Tên | Biết khi nào |
|---|---|---|
| API có nói đúng lời model không? | [Skew](skew.md) | Ngay tối đó. Lệch một lần cũng phải tìm nguyên nhân |
| Đầu vào có giống lúc model học không? | [Drift](drift.md) | Ngay tối đó |
| Model đoán có đúng không? | [Chấm điểm](scoring.md) | Sau 5 phiên mới có điểm đầu tiên, vài tháng mới tin được |

Điểm đến quá muộn, nên phải canh đầu vào trong lúc chờ. Còn ngưỡng cảnh báo thì lấy từ lịch sử của chính mình: ngưỡng mặc định của Evidently báo drift cả 246 trên 246 tối.

Đọc lại: [alerts.md](alerts.md), [explain.md](explain.md).

### Train lại

Train lại sửa được **một** chuyện: model chưa học dữ liệu mới. Nó không sửa được feature sai, server hỏng hay thị trường khó đoán.

| Tình huống | Việc đúng |
|---|---|
| Feature đang sai | Sửa code hoặc dữ liệu. Train lại lúc này là dạy model tin vào số sai |
| Version mới tệ | Quay về version cũ |
| Thị trường đổi | Để lần train định kỳ lo |
| Cố ý thêm feature | Đưa code mới lên, rồi train |

Đọc lại: [weekly-pipeline.md](weekly-pipeline.md), [feature-change.md](feature-change.md).

### Khi có LLM

Vẫn là những ý trên, đổi tên:

| ML thường | LLM |
|---|---|
| Tập test | Bộ câu hỏi có đáp án, viết **trước** khi viết prompt |
| Baseline | Kẻ luôn nói "không có tin" được 23 trên 36 điểm |
| Tham số trong Git | Prompt trong Git, CI chặn khi điểm giảm |
| Prediction log | Trace: từng bước của một câu trả lời |
| Chấm bằng giá thật | Người đọc đánh dấu câu sai, câu đó vào bộ đề |

Thứ mới hẳn: LLM có thể bịa. Nên việc gì code làm được thì không giao cho LLM, và thứ nó trả về phải có cách kiểm tra, như câu trích so từng chữ với bài báo.

Đọc lại: [llm-explanations.md](llm-explanations.md).

## 3. Những cặp dễ nhầm

| Cặp | Phân biệt |
|---|---|
| Leakage và skew | Leakage: lúc **train** biết điều không được biết. Skew: train và phục vụ **tính khác nhau** |
| Skew và drift | Skew: **ta** làm sai ở đâu đó. Drift: **đầu vào** khác trước, có thể không ai làm gì sai |
| Drift và model kém | Có drift chưa chắc đoán sai. Không drift chưa chắc đoán đúng |
| Dự đoán và điểm | Dự đoán: "BSR tăng 4,71%", có ngay. Điểm: nói đúng tới đâu, 5 phiên sau mới có |
| Điểm của công thức và model đem dùng | Chấm bằng cách học trên quá khứ. Model đem dùng thì học lại trên tất cả, nên không còn đề nào để thi nó |
| Rollback và train lại | Rollback khi **version mới** là thủ phạm. Train lại khi model thiếu dữ liệu mới. Dữ liệu tối nay sai thì cả hai đều vô ích |
| Experiment và registry | Experiment: mọi lần thử. Registry: các version model đã đóng gói, và version nào đang được dùng |
| Trace và run | Run: một lần train hoặc chấm. Trace: đường đi của một câu trả lời |
| Gate và staging | Gate hỏi về **model**. Staging hỏi về **server chạy model** |

## 4. Tự kiểm tra bằng tình huống

Trả lời thành tiếng như đang nói với đồng nghiệp, rồi mới mở đáp án. Đây cũng là kiểu câu hay gặp khi phỏng vấn.

**1.** Model mới được 0,044, model đang chạy được 0,042. Đưa lên không?

<details>
<summary>Đáp án</summary>

Điểm chưa nói lên gì: chỉ đổi seed đã nhảy từ 0,038 đến 0,048. Phải quyết định bằng lý do. Sửa một con số tính sai thì đưa lên, kể cả khi điểm giảm nhẹ. Thêm feature cho vui thì không, vì phải nuôi thêm một nguồn dữ liệu. Muốn chắc hơn thì train mỗi bên 10 lần rồi so trung bình. ([is-it-better.md](is-it-better.md))

</details>

**2.** Đồng nghiệp thêm một feature, tỉ lệ đoán đúng chiều tăng từ 51% lên 72%. Bạn nói gì?

<details>
<summary>Đáp án</summary>

Tìm leakage trước khi mừng. Hỏi ba câu: feature đó tối ngày T đã tính được chưa? Có chia train/test theo thời gian không? Có chuẩn hóa trên toàn bộ dữ liệu trước khi chia không? Với giá cổ phiếu, con số trên 60% gần như chắc chắn là lỗi. ([features-and-leakage.md](features-and-leakage.md))

</details>

**3.** API trả `200` cho mọi lượt gọi, nhanh, không có lỗi. Kể ba cách nó vẫn đang sai.

<details>
<summary>Đáp án</summary>

- Pipeline chết ba ngày, API đoán bằng feature cũ. Nhìn `session` trong câu trả lời.
- Feature trong online store khác bản gốc. `check-answers` tính lại từng câu để tìm ra.
- Code tính feature sai ngay từ gốc. Hai bên cùng sai nên vẫn khớp, chỉ có test hoặc drift thấy được.

([skew.md](skew.md))

</details>

**4.** Cảnh báo drift kêu lúc 21:00. Có train lại không?

<details>
<summary>Đáp án</summary>

Chưa. Hỏi trước: thị trường đổi thật, hay feature hỏng? Nhiều feature liên quan cùng vượt nhẹ (1,0 đến 1,2 lần giới hạn) và tin tức cũng nói vậy thì là thị trường. Một feature vượt rất xa (36 lần) ngay sau khi đổi code thì là lỗi. Trường hợp đầu chờ lần train định kỳ. Trường hợp sau sửa code; train lại sẽ biến số sai thành "bình thường". ([drift.md](drift.md))

</details>

**5.** Một tháng nay `rank_ic` trung bình là −0,05. Sếp bảo quay về version cũ.

<details>
<summary>Đáp án</summary>

20 phiên thì một model vẫn tốt cũng ra điểm âm 37% số lần, nên điểm này chưa chứng minh gì. Hãy tìm dấu hiệu có ngay: feature có lạ không, dự đoán có nằm trong khoảng thường thấy không, API có khớp pipeline không. Quay về chỉ giúp nếu version mới là nguyên nhân. Cách kiểm tra: cho version cũ đoán trên **cùng dữ liệu**. ([scoring.md](scoring.md))

</details>

**6.** Model đã qua gate với điểm đẹp. Vì sao còn cần staging?

<details>
<summary>Đáp án</summary>

Gate kiểm tra file model. Người dùng thì gọi server. Server có thể dùng thư viện khác, thiếu feature, hoặc chạy nhầm version, và vẫn trả `200`. `smoke-test` hỏi server 30 mã rồi so với số tự tính từ file model, phải trùng tuyệt đối. ([promotion.md](promotion.md))

</details>

**7.** Vì sao dự đoán mỗi ngày mà chỉ train mỗi tuần?

<details>
<summary>Đáp án</summary>

Dự đoán cần giá hôm nay làm đầu vào, nên phải làm mỗi ngày. Còn train thì mỗi ngày chỉ thêm khoảng 30 dòng vào hơn 78.000 dòng, model gần như không đổi. Đo thật cho thấy model cũ một năm cũng không kém hơn. Vẫn train hằng tuần để biết chắc dây chuyền còn chạy, vào ngày thật sự cần. Bài toán khác thì nhịp khác: chống gian lận có thể cần train lại sau vài tuần. ([weekly-pipeline.md](weekly-pipeline.md))

</details>

**8.** Máy tắt cả tuần trước. Hôm nay vừa có model mới. Bù dự đoán cho tuần trước bằng model nào?

<details>
<summary>Đáp án</summary>

Bằng model đang được dùng **vào đúng tối đó**. Model mới đã học giá của tuần trước, dùng nó là cho làm lại đề đã xem đáp án. Điểm sẽ đẹp giả và không có lỗi nào hiện ra. ([daily-pipeline.md](daily-pipeline.md#phải-dùng-model-của-tối-hôm-đó))

</details>

**9.** Bạn muốn bỏ một feature vô dụng. Làm theo thứ tự nào?

<details>
<summary>Đáp án</summary>

Code đổi ngay, model đổi sau, nên không được xóa trước. (1) Ngừng cho version mới học nó, nhưng vẫn tính cho version cũ. (2) Train version mới, đưa lên production. (3) Chỉ xóa hẳn khi không còn version nào cần, **kể cả version để quay về**. ([feature-change.md](feature-change.md))

</details>

**10.** Kiểm toán hỏi: model chạy hồi tháng 6 học từ dữ liệu nào, dựng lại được không?

<details>
<summary>Đáp án</summary>

Lịch sử Git của `prod.yaml` cho biết tháng 6 chạy version nào, ai duyệt. MLflow cho biết version đó train từ commit nào. Commit đó giữ code, tham số, `uv.lock` và hash dữ liệu. `dvc pull` lấy đúng dữ liệu về, rồi train lại. ([dvc.md](dvc.md), [weekly-pipeline.md](weekly-pipeline.md#model-này-học-từ-dữ-liệu-nào))

</details>

**11.** Khách báo: cùng mã FPT, cùng phiên, bản tin và app cho hai số khác nhau. Bắt đầu từ đâu?

<details>
<summary>Đáp án</summary>

Đặt hai câu trả lời cạnh nhau và so `session` với `model_version`. Khác version thì tìm vì sao hai nơi dùng hai version. Cùng version, cùng phiên mà khác số thì feature đưa vào đã khác. Khi thử, **mỗi lần chỉ đổi một thứ**. Sửa xong nguyên nhân thì nhớ sửa cả những số sai đã ghi vào bảng. ([incidents.md](incidents.md))

</details>

**12.** Có cần feature store không?

<details>
<summary>Đáp án</summary>

Tùy. Đáng khi nhiều nhóm dùng chung feature, nhiều model, hoặc dữ liệu đến vào nhiều giờ khác nhau (giá, báo cáo, tin tức). Một nhóm, một model, một nguồn mỗi ngày thì vài bảng và một bước chép là đủ. Ta đã thử Feast: ở mọi dòng cả hai cùng có, số ra giống hệt. Nên quyết định không dùng. ([feast.md](feast.md))

</details>

**13.** Ai đó sửa một dòng trong prompt, đọc thử năm câu thấy hay hơn, xin merge.

<details>
<summary>Đáp án</summary>

Prompt là code có thể làm hỏng câu trả lời, nên phải chấm lại trên cả bộ câu hỏi và so với bản đang dùng. Prompt đơn giản nghe rất xuôi tai mà chỉ được 22 trên 36, bản có quy tắc được 34. Và lệch 1 câu thì chưa phải là hơn. ([llm-explanations.md](llm-explanations.md))

</details>

**14.** LLM trả lời sai một câu. Sửa prompt luôn?

<details>
<summary>Đáp án</summary>

Mở trace xem hỏng ở bước nào: không có nguồn tin, bước tìm bỏ sót, hay LLM chọn sai. Mỗi bước sửa một nơi khác nhau. Nếu đúng là LLM chọn sai thì thêm câu đó vào bộ đề **trước**, rồi mới sửa prompt. ([llm-explanations.md](llm-explanations.md#trace-xem-câu-trả-lời-sai-ở-bước-nào))

</details>

## 5. Từ tiếng Anh hay gặp

Phỏng vấn và tài liệu dùng tiếng Anh, nên cần nói được cả hai.

| Từ | Nói đơn giản là |
|---|---|
| Label, target | Đáp án mà model học để đoán |
| Baseline | Cách đoán đơn giản nhất, model phải thắng nó |
| Overfitting | Học vẹt: giỏi trên đề cũ, kém trên đề mới |
| Data leakage | Lúc train biết điều mà lúc chạy thật chưa biết |
| Training-serving skew | Train và phục vụ tính khác nhau |
| Data drift | Đầu vào khác với lúc model học |
| Concept drift | Quy luật đổi: cùng đầu vào nhưng đáp án giờ đã khác |
| Walk-forward validation | Học quá khứ, thi trên đoạn ngay sau, rồi lặp lại |
| Holdout | Phần dữ liệu để dành, chỉ thi một lần |
| Hyperparameter tuning | Dò cấu hình phải đặt trước khi train |
| Experiment tracking | Ghi lại mọi lần train: tham số, điểm, dữ liệu |
| Model registry | Kho version, biết version nào đang được dùng |
| Model signature | Danh sách cột và kiểu mà model cần |
| Data lineage | Lần ngược từ model về dữ liệu và code sinh ra nó |
| Batch / online inference | Tính sẵn / hỏi model ngay |
| Point-in-time join | Ghép dữ liệu theo đúng những gì đã biết vào lúc đó |
| Materialize | Chép từ offline store sang online store |
| Backfill | Làm bù cho những ngày đã qua |
| Feature attribution, SHAP | Tách dự đoán thành phần đóng góp của từng feature |
| Ground truth | Đáp án thật, thường đến muộn |
| Offline evaluation / online evaluation | Chấm trên dữ liệu cũ / chấm khi đang chạy thật |
| Survivorship bias | Chỉ nhìn thấy những mã còn sống sót |

## 6. Những thứ project này chưa dạy

Biết rõ mình chưa làm gì cũng cần như biết mình đã làm gì.

| Chưa làm | Gặp ở đâu |
|---|---|
| Train trên nhiều máy hoặc nhiều GPU | Model ảnh, giọng nói, LLM |
| Feature tính theo từng giây từ luồng sự kiện (Kafka, Flink) | Chống gian lận, gợi ý sản phẩm |
| A/B test theo kết quả kinh doanh | Hệ thống có nhiều người dùng |
| Tổ chức việc dán nhãn dữ liệu | Bài toán mà đáp án phải do người ghi |
| Dịch vụ ML của một cloud (SageMaker, Vertex AI) | Công ty không tự dựng nền tảng |
| Nhiều nhóm dùng chung một nền tảng | Công ty lớn |

Phần lớn là làm lại những ý ở phần 2 với công cụ khác hoặc ở quy mô lớn hơn.
