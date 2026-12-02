# Bé học đếm: trả lời phép tính bằng số ngón tay

![Demo: app đố phép cộng, người dùng giơ ngón tay để trả lời](docs/demo.gif)

## 1. Ý tưởng

App giúp trẻ mầm non tập cộng trong phạm vi 5 ở nhà hoặc ở lớp. Màn hình hiện một phép tính như `2 + 1 = ?`, bé giơ ngón tay trước webcam để trả lời. App đếm số ngón đang giơ (0 đến 5). Câu trả lời chỉ được chốt khi kết quả giữ nguyên trong vài khung hình liên tiếp. Đúng thì app cộng điểm và chuyển sang câu mới, sai thì nhắc bé thử lại.

**Con số cho biết app dùng được:** độ chính xác đếm ngón trên ảnh của một bối cảnh chưa từng thấy khi train phải **≥ 0.80**. Lỗi đếm làm app chấm sai đáp án của bé, nên chỉ số này đo trực tiếp điều người dùng cảm nhận. Nhờ bước chốt theo nhiều khung hình, một lỗi lẻ ở từng ảnh ít khi biến thành một lần chấm sai.

## 2. Dữ liệu (data card)

**Nguồn: tự quay toàn bộ, không dùng dataset tải về.** Một người (tác giả) quay 60 video bàn tay của chính mình bằng điện thoại (720×1280, 30 fps, mỗi video khoảng 5 giây). Video gốc lưu ngoài repo ở `D:\Video_dta`. Tên video mã hoá nhãn theo mẫu `s{bối cảnh}_n{số ngón}_{l|r}`: 5 bối cảnh × 6 cử chỉ (0–5 ngón) × 2 tay. Mỗi bối cảnh là một chỗ quay khác nhau về nền và ánh sáng: s0 bàn trắng, s1 trước laptop, s2 bàn có dây cáp, s3 tường ốp gỗ, s4 bàn có chai nước màu đỏ.

Quy ước cử chỉ: 1 là ngón trỏ, 2 là trỏ + giữa, 3 là trỏ + giữa + áp út, 4 là bốn ngón trừ ngón cái, 5 là cả bàn tay, 0 là nắm tay.

**Trích ảnh** ([src/extract_frames.py](src/extract_frames.py)): mỗi video được chia thành 8 đoạn, mỗi đoạn lấy frame nét nhất (phương sai Laplacian lớn nhất), cạnh dài 640 px. Tổng cộng 480 ảnh trong `data/frames/`.

**Gán nhãn, gồm hai loại:**
- *Số ngón* (nhãn của app): lấy từ tên video, khi rà nhãn kiểm lại bằng mắt.
- *21 điểm bàn tay* (nhãn cho model pose): tạo nhãn nháp bằng MediaPipe Hands ([src/autolabel.py](src/autolabel.py)), rồi rà bằng công cụ tự viết [src/review.py](src/review.py) (kéo điểm, ẩn điểm, bỏ ảnh). MediaPipe tạo được nhãn cho 442/480 ảnh.

**Soát nhãn** (`data/review.csv`):

| Tập | Bối cảnh | Rà tay | Giữ đúng | Sửa điểm | Bỏ |
|---|---|---|---|---|---|
| train | s0, s1, s2 | Không rà, dùng nhãn nháp | – | – | 18 ảnh MediaPipe không thấy tay |
| val | s3 | 100% | 68 | 15 | 11, cộng 2 ảnh chưa gán được |
| test | s4 | 100% | 63 | 27 | 6 |

Thời gian rà nhãn: khoảng 20 phút cho cả test và val.

**Chia dữ liệu theo bối cảnh, không chia theo ảnh** (bảng chia trong [docs/data-split.txt](docs/data-split.txt)): train là s0–s2 (270 ảnh), val là s3 (83 ảnh), test là s4 (90 ảnh). Mọi frame của một video và mọi video của một bối cảnh nằm chung một tập. Vì vậy test là một chỗ quay hoàn toàn mới với model, và không có frame gần giống nhau nào bị rò sang tập khác.

**Hạn chế của bộ dữ liệu cần biết khi đọc kết quả:**
- Chỉ có tay của **một người**, nên chỉ có một màu da và một cỡ tay.
- Các ảnh bị bỏ khi rà **trùng với ảnh MediaPipe không thấy tay**: cả 6 ảnh test bị bỏ và 10/11 ảnh val bị bỏ đều thuộc nhóm này. Đó là các ảnh tay quá gần camera hoặc ngón bị cắt khỏi khung. Bỏ chúng làm tập test dễ hơn thực tế, nhất là với baseline MediaPipe. Vì nhãn số ngón không cần 21 điểm, mục 4 báo thêm kết quả trên **toàn bộ 96 frame** của s4.

**License và riêng tư:** ảnh do tác giả tự quay tay của mình. Không có khuôn mặt hay biển số. Một số ảnh s1 có màn hình laptop đang mở code ở nền.

## 3. Model và train

Có hai model tự fine-tune trên cùng train/val. Phương án đếm của app được chọn bằng val.

**a) YOLO26n-pose, 21 điểm bàn tay** ([src/train.py](src/train.py)): fine-tune từ `yolo26n-pose.pt` (COCO). `kpt_shape: [21, 3]`, `flip_idx` giữ nguyên thứ tự vì lật ảnh chỉ đổi tay trái thành tay phải, thứ tự các điểm không đổi. Cấu hình: `imgsz=320` (tay chiếm gần hết khung, chạy nhanh trên CPU), 80 epoch, batch 16, `degrees=15` (tay xoay nhiều trong video), `fliplr=0.5`, mosaic. Train trên CPU Ryzen 7 5800H mất 41 phút. `best.pt` theo val ở epoch 73: pose mAP50 0.847, mAP50-95 0.455. Log: [docs/train-log.csv](docs/train-log.csv), cấu hình: [docs/train-args.yaml](docs/train-args.yaml), đường cong: [docs/train-results.png](docs/train-results.png).

Từ 21 điểm, số ngón được đếm bằng luật ([src/fingers.py](src/fingers.py)): một ngón coi là giơ khi `|đầu ngón − cổ tay| / |khớp PIP − cổ tay|` vượt ngưỡng, ngón cái dùng tỉ lệ khoảng cách tới gốc ngón út. Hai ngưỡng được dò trên **nhãn train** ([models/count_rule.json](models/count_rule.json)): `t_finger=1.06`, `t_thumb=0.92`, đúng 0.908 trên train.

**b) YOLO26n-cls, phân loại trực tiếp 6 lớp số ngón** ([src/train_cls.py](src/train_cls.py)): fine-tune từ `yolo26n-cls.pt` (ImageNet), cùng ảnh và cùng cách chia, nhãn là số ngón trong tên video. `imgsz=224`, tối đa 40 epoch, `patience=15` (dừng ở epoch 31, best ở epoch 14), `fliplr=0.5`, `degrees=15`. Train mất 3.9 phút. Log: [docs/train-cls-log.csv](docs/train-cls-log.csv).

Lý do thêm model (b): model pose đặt được bàn tay (box mAP50 ≈ 1.0) nhưng **đầu ngón chưa đủ chính xác** để luật phân biệt ngón gập với ngón duỗi. Trên chính ảnh train, pose + luật chỉ đếm đúng 0.485. Model có xu hướng vẽ ngón út hơi duỗi và ngón cái hơi gập ở mọi cử chỉ, nên các cặp 3↔4 và 5↔4 bị lẫn. Loss vẫn đang giảm ở epoch 80, tức là model chưa học đủ. Vì thời gian có hạn, tác giả không train thêm mà thử cách đếm trực tiếp.

**Chọn trên val** ([docs/val-selection.txt](docs/val-selection.txt), [models/app_config.json](models/app_config.json)), 83 ảnh s3:

| Phương án | Cấu hình chốt trên val | Val accuracy đếm ngón |
|---|---|---|
| **YOLO26n-cls** (được chọn cho app) | `best.pt` | **0.795** |
| YOLO26n-pose + luật | `conf=0.05` (dò 0.05–0.7) | 0.530 |
| Baseline zero-shot MediaPipe + luật | `min_detection_confidence=0.1` (dò 0.1–0.7) | 0.819 |

App dùng model cls để đếm và model pose để vẽ 21 điểm cho bé nhìn thấy.

## 4. Đo trung thực

Đo **một lần** trên test (s4) sau khi đã chốt mọi cấu hình trên val. Lệnh `python src/evaluate.py test`, log đầy đủ trong [docs/test-metrics.txt](docs/test-metrics.txt).

Kết quả test: Accuracy đếm ngón = 0.844 (YOLO26n-cls, 90 ảnh test đã rà, 76/90 đúng)

| Trên test s4 | 90 ảnh đã rà | Tất cả 96 frame (gồm 6 ảnh bị bỏ) |
|---|---|---|
| **App: YOLO26n-cls** | **0.844** | **0.833** |
| YOLO26n-pose + luật | 0.422 | 0.406 |
| Baseline MediaPipe + luật | 0.767 (5 ảnh không thấy tay) | 0.729 (10 ảnh không thấy tay) |
| Luật đếm trên 21 điểm đã rà tay (trần của luật) | 0.778 | – |

Model pose trên test: pose mAP50 = 0.937, pose mAP50-95 = 0.492, box mAP50 = 0.976 (90 ảnh, `imgsz=320`).

**Đọc kết quả:**
- App đạt mục tiêu ≥ 0.80 trên bối cảnh mới.
- Trên val, baseline MediaPipe hơn model cls một chút (0.819 so với 0.795). Trên test thì ngược lại (0.767 so với 0.844). Với 83–90 ảnh, mỗi ảnh tương đương khoảng 1.1 điểm phần trăm, nên chênh lệch giữa cls và MediaPipe chưa đủ chắc để khẳng định bên nào hơn. Kết luận chắc chắn hơn là **luật đếm từ 21 điểm là nút thắt**: ngay cả trên nhãn đã rà tay, luật chỉ đạt 0.778 trên test, trong khi model cls học trực tiếp từ ảnh đạt 0.844.

**Ma trận nhầm lẫn của app (hàng là số ngón thật, cột là số app đoán):**
```
that\doan   0   1   2   3   4   5
        0  16   0   0   0   0   0
        1   0  16   0   0   0   0
        2   0   2   9   3   0   0
        3   0   0   0   7   8   0
        4   0   0   0   1  14   0
        5   0   0   0   0   0  14
```
0, 1 và 5 ngón đúng hết. Toàn bộ 14 lỗi nằm ở 2, 3 và 4 ngón, là những cử chỉ chỉ khác nhau ở một ngón gập.

**Phân tích lỗi** (đủ 14 ảnh lỗi trong `docs/errors/`; khung tay trên ảnh lỗi vẽ từ model pose):

![Tất cả ảnh test bị đếm sai](docs/errors/_sheet.jpg)

1. **3 ngón nhìn từ mu bàn tay bị đoán thành 4** (8/14 lỗi, gồm `s4_n3_l_04` đến `_07`, `s4_n3_r_01`, `_05`, `_06`, `_07`). Nhìn từ mu bàn tay, ngón út gập nằm sau ngón áp út, chỉ còn đốt ngón út lộ ra cạnh bàn tay. Model nhầm đốt đó thành một ngón đang giơ. Trên val, 3 ngón cũng là cử chỉ khó nhất với model cls: sai 9/13 ảnh, trong đó 7 ảnh bị đoán thành 5 và 2 ảnh thành 4. Cách sửa: quay thêm cử chỉ 3 ngón nhìn từ mu bàn tay ở nhiều góc.
   ![3 ngón từ mu bàn tay bị đoán thành 4](docs/errors/s4_n3_r_06.jpg)
2. **2 ngón bị đoán thành 3 hoặc 1** (5/14 lỗi: `s4_n2_l_00`, `_07`, `s4_n2_r_01` đoán 3; `s4_n2_r_00`, `_02` đoán 1). Khi ngón cái đè lên ngón áp út và ngón út, đầu ngón cái nằm ngay dưới ngón giữa trông như ngón thứ ba. Khi ngón trỏ và ngón giữa khép sát, hai ngón trông như một. Cách sửa: thêm ảnh hai ngón khép sát nhau và tách xa nhau.
   ![2 ngón bị đoán thành 3 vì ngón cái che ngón gập](docs/errors/s4_n2_l_00.jpg)
   ![2 ngón khép sát bị đoán thành 1](docs/errors/s4_n2_r_00.jpg)
3. **4 ngón bị đoán thành 3** (1/14 lỗi: `s4_n4_l_00`). Lòng bàn tay quay vào camera, bốn ngón khép chặt, ngón út bị khuất một phần sau ngón áp út.
   ![4 ngón khép chặt bị đoán thành 3](docs/errors/s4_n4_l_00.jpg)

**Giới hạn của phép đo:**
- Test chỉ có 90 ảnh của **một người** ở **một bối cảnh**, lấy từ 12 video. Các frame trong cùng một video tương quan với nhau nên số mẫu độc lập ít hơn 90. Chênh lệch dưới khoảng 5 điểm phần trăm không nên coi là có ý nghĩa.
- Đây là độ chính xác trên **từng ảnh**. Trong app, bước chốt theo 4–8 khung hình làm kết quả ổn định hơn, nhưng chưa đo tỉ lệ chấm sai trong lúc dùng thật.
- Nhãn 21 điểm của test bắt đầu từ nhãn nháp MediaPipe rồi rà tay (27/90 ảnh phải sửa). Vì vậy pose mAP có thể hơi thiên về những gì MediaPipe làm tốt.

## 5. App

App lấy kết quả của model và đưa ra quyết định, không chỉ vẽ box:
- Model cls dự đoán số ngón trên mỗi khung hình.
- Chỉ chốt khi N kết quả liền nhau giống nhau (web N=4, app desktop N=8), để kết quả không nhảy theo từng frame. Một thanh đo hiển thị mức ổn định.
- So số đã chốt với đáp án của phép tính. Đúng thì cộng điểm, báo "Đúng rồi!" và ra câu mới. Sai thì nhắc "thử lại", không trừ điểm.
- Có thời gian chờ sau mỗi lần chấm để một cử chỉ không bị tính hai lần.
- Model pose vẽ 21 điểm lên tay để bé thấy máy đang "nhìn" tay mình.

Có hai giao diện:
- **Web** ([src/web.py](src/web.py) và [src/web/index.html](src/web/index.html)): mở webcam trong trình duyệt, gửi ảnh tới server Python chạy trên chính máy đó. Có chế độ đố, chế độ chỉ đếm, và chọn ảnh từ máy. Phần web chỉ dùng thư viện chuẩn của Python.
- **Desktop / dòng lệnh** ([src/app.py](src/app.py)): webcam hoặc file video, lưu được kết quả ra `.gif` hoặc `.mp4`.

Demo: `docs/demo.gif` (đầu báo cáo) chạy app trên 4 video của bối cảnh test với 4 câu đố cố định 1+2, 2+3, 0+2, 3+1. App trả lời đúng cả 4 câu. Lệnh tạo lại demo ở mục 8.

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh công bằng ba cách đếm ngón: cùng train (s0–s2), cùng val (s3) để chọn cấu hình, mỗi cách đo một lượt trên cùng test (s4).

| Cách đếm | Train gì | Val | Test (90) | Test (96) |
|---|---|---|---|---|
| Baseline zero-shot: MediaPipe Hands + luật | Không train, luật dò trên train | 0.819 | 0.767 | 0.729 |
| YOLO26n-pose fine-tune + luật | Pose 21 điểm, 80 epoch | 0.530 | 0.422 | 0.406 |
| **YOLO26n-cls fine-tune** | Phân loại 6 lớp | 0.795 | **0.844** | **0.833** |

Nhận xét:
1. Pose mAP50 cao (0.94 trên test) **không** có nghĩa là đếm ngón tốt. mAP50 chỉ đòi hỏi điểm nằm gần đúng chỗ, còn đếm ngón cần biết đầu ngón nằm trên hay dưới khớp. Đây là lý do nên đo chỉ số của app chứ không chỉ chỉ số của model.
2. Luật đếm dựa trên tỉ lệ khoảng cách bị giới hạn ở khoảng 0.78 ngay cả với điểm hoàn hảo, vì từ mu bàn tay hay khi ngón cái đè lên ngón khác, tỉ lệ khoảng cách không còn phân biệt được gập và duỗi. Phân loại trực tiếp từ ảnh vượt qua được giới hạn này.
3. Phân loại trực tiếp còn train nhanh hơn khoảng 10 lần (4 phút so với 41 phút) và không cần nhãn 21 điểm. Cái giá là mất thông tin ngón nào đang giơ.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- Tay của **trẻ em**: nhỏ hơn, ngón ngắn, và trẻ hay giơ ngón cong. Bộ dữ liệu chỉ có tay của một người lớn.
- **Màu da, ánh sáng yếu, nền màu gần màu da**: chưa có trong dữ liệu.
- **Cách giơ ngón khác quy ước**: nhiều bé đếm 1 bằng ngón cái, hoặc 3 bằng cái + trỏ + giữa. Model phân loại học theo đúng quy ước trong dữ liệu nên sẽ sai với các cách giơ này.
- **Hai tay, hoặc nhiều người trong khung**: model cls nhìn cả ảnh nên không biết đếm tay nào.
- **Tay quá gần hoặc quá xa camera**: các ảnh tay quá gần đã bị loại khỏi test có nhãn 21 điểm, xem mục 2 và 4.

**Nếu có thêm một tuần:**
1. Quay thêm tay của 5–10 người, cả trẻ em (có sự đồng ý của phụ huynh). Chia test theo người.
2. Thêm cử chỉ 3 ngón nhìn từ mu bàn tay và 2 ngón khép sát nhau, hai nhóm lỗi chính.
3. Cắt vùng tay bằng model pose rồi mới đưa vào model cls, để tránh nhiễu nền và xử lý được hai tay.
4. Train pose lâu hơn trên GPU, rồi thử phân loại từ 21 điểm bằng một MLP nhỏ thay cho luật tay.
5. Đo trong lúc dùng thật: tỉ lệ chấm sai và thời gian để chốt một câu trả lời.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10. Trên Windows nên tạo môi trường ở đường dẫn ngắn ngoài repo (xem README).

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython -m pip install -r requirements.txt
```

**Chạy app** (trọng số đã có trong repo: `models/final.pt`, `models/count_cls.pt`, `models/conf.txt`, `models/app_config.json`):

```powershell
& $LabPython src/web.py                      # web: mở http://localhost:8000, bấm "Bật camera"
& $LabPython src/app.py                      # cửa sổ desktop với webcam; q để thoát
& $LabPython src/app.py --source D:/Video_dta/s4_n3_r.mp4 D:/Video_dta/s4_n5_l.mp4 D:/Video_dta/s4_n2_l.mp4 D:/Video_dta/s4_n4_r.mp4 `
    --questions 1+2 2+3 0+2 3+1 --hold 6 --width 300 --gif-step 4 --save docs/demo.gif --no-show
```

**Làm lại toàn bộ pipeline.** Ảnh (`data/frames/`), nhãn (`data/labels/`) và kết quả rà (`data/review.csv`) đã có trong repo, nên có thể bắt đầu từ bước 3. Video gốc chỉ cần cho bước 1 và cho lệnh tạo demo; đặt chúng ở một thư mục rồi truyền đường dẫn vào lệnh.

```powershell
& $LabPython src/extract_frames.py D:/Video_dta --per-video 8   # 1. trích 8 frame nét nhất mỗi video
& $LabPython src/autolabel.py                                  # 2. nhãn nháp 21 điểm bằng MediaPipe
& $LabPython src/review.py --split test                        #    rà tay (cửa sổ OpenCV); tương tự --split val
& $LabPython src/make_dataset.py --allow-unreviewed            # 3. chia theo bối cảnh -> dataset/ (train dùng nhãn nháp)
& $LabPython src/fingers.py                                    # 4. dò ngưỡng luật đếm trên train
& $LabPython src/train.py                                      # 5. YOLO26n-pose -> models/final.pt, docs/train-log.csv
& $LabPython src/train_cls.py                                  # 6. YOLO26n-cls  -> models/count_cls.pt
& $LabPython src/evaluate.py select                            # 7. chọn conf và phương án trên VAL
& $LabPython src/evaluate.py test                              # 8. đo một lần trên TEST -> docs/test-metrics.txt
& $LabPython src/evaluate.py test-all                          #    đo thêm trên cả 96 frame của s4
```

Ở bước 3, `--allow-unreviewed` chỉ cho phép dùng nhãn train chưa rà và bỏ qua 2 ảnh val chưa gán được. Val và test đều đã rà theo `data/review.csv`. Train trên CPU mất khoảng 41 phút cho pose và 4 phút cho cls. Nếu có GPU, thêm `--device 0`. Do khác biệt phần cứng, kết quả train lại có thể lệch nhẹ so với số trong báo cáo.
