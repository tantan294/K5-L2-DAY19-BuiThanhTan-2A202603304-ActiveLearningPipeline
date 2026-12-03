# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (trọng số COCO), dùng chung cho baseline và mọi vòng; cấu hình 50 epoch, ảnh 640, `freeze=23`.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`) 30 ảnh từ ba đoạn ghi R04, R05, R06 (mỗi đoạn 10 ảnh): `car` 92, `truck` 8, `pedestrian` 9 (tổng 109 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do** Dùng `al.py init --seed 42` và giữ nguyên danh sách gợi ý. Công cụ rải 20 ảnh đều qua 7 đoạn ghi của pool (R01, R02, R03, R07, R08, R09 mỗi đoạn 3 ảnh, R10 2 ảnh), các ảnh cùng đoạn cách nhau ít nhất ba giây. Lý do: vòng 0 chưa có model để biết ảnh nào khó, nên ưu tiên độ phủ cảnh (nhiều đoạn ghi, nhiều điều kiện ánh sáng, nhiều kiểu đường) thay vì dồn vào một đoạn. Nhược điểm: lấy mẫu đều theo đoạn ghi không đảm bảo có đủ lớp hiếm — vòng 0 chỉ có 1 `pedestrian` và 7 `truck` (so với 46 `car`).
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có) Làm theo `docs/GUIDELINE.md`. Khi pre-label đặt hai box gần trùng nhau khác lớp trên cùng một xe, giữ một box với lớp đúng theo guideline: ở `d19_030.jpg` (vòng 1), xe bị cắt ở mép trái được model gợi ý vừa `truck` vừa `car`; tôi giữ `car` và xóa box `truck`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.461 | 0.745 | 0.670 | 0.705 | 0.713 | 0.171 | 0.500 |
| round0 | 20 | 0.568 | 0.745 | 0.725 | 0.735 | 0.790 | 0.361 | 0.553 |
| round1 | 35 | 0.583 | 0.796 | 0.752 | 0.774 | 0.842 | 0.391 | 0.516 |
| round2 | 50 | 0.576 | 0.724 | 0.771 | 0.747 | 0.826 | 0.350 | 0.552 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 64 / 3 / 0 / 7 / 4 | `d19_167` (0,930), `d19_172` (0,930), `d19_030` (0,928). Ở `d19_030` model đặt hai box gần trùng `car` và `truck` trên cùng một xe ở mép trái và một box `truck` nhỏ nằm trong box `car`: model chưa phân biệt được car/truck khi xe bị cắt hoặc chồng lên nhau, vì vòng 0 chỉ có 7 `truck`. |
| round2 | 15 / 15 | 41 / 1 / 1 / 11 / 3 | `d19_085` (0,878, 13 box có độ tin cậy ≥ 0,05), `d19_237` (0,752), `d19_093` (0,692). `d19_085` là cảnh đông, nhiều xe nhỏ và xe xa chồng lên nhau nên nhiều box có độ tin cậy quanh 0,5. Số box phải thêm (11) cao hơn vòng 1 cho thấy lỗi chính còn lại là bỏ sót xe nhỏ/xa chứ không phải sai lớp. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có) Model vòng cuối (round2, 50 ảnh) tăng mAP50 từ 0,461 lên 0,576 (+0,115). Theo lớp: `car` 0,713 → 0,826 (+0,113), `truck` 0,171 → 0,350 (+0,179), `pedestrian` 0,500 → 0,552 (+0,052). Recall tăng đều qua các vòng (0,670 → 0,771) nhưng precision vòng 2 giảm (0,796 → 0,724) nên F1 và mAP50 tốt nhất nằm ở round1 (0,583), round2 giảm nhẹ 0,007.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? `truck` cải thiện nhiều nhất về tuyệt đối vì baseline COCO gần như không khớp định nghĩa `truck` của guideline (pickup là `car`, chỉ xe chở hàng là `truck`) và chỉ cần ít nhãn đã kéo AP lên. Tuy vậy `truck` vẫn là lớp kém nhất (0,350): cả ba vòng train chỉ có 18 box `truck`, và lỗi chủ yếu là nhầm với `car`. `pedestrian` gần như không đổi so với baseline và dao động 0,553 → 0,516 → 0,552 vì cả ba vòng train chỉ có 2 box `pedestrian`; khả năng nhận người gần như hoàn toàn đến từ trọng số COCO. Với 8 `truck` và 9 `pedestrian` trong test, một box đúng/sai làm AP lớp đó đổi nhiều điểm, nên dao động giữa round1 và round2 nằm trong mức nhiễu.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi) Theo `results/round2/metrics.json`: `car` FN 16 / FP 24, `truck` FN 4 / FP 7, `pedestrian` FN 5 / FP 1. **Bỏ sót:** `d19_266.jpg` — hai `pedestrian` cao khoảng 38 px đứng sát nhau cạnh nhóm xe không được phát hiện, và ba `car` chồng lên nhau bị gộp thành một box `truck` (0,37). Giả thuyết: tập train chỉ có 2 người nên model không học được người đứng sát xe; cụm xe chồng nhau trông như một vật lớn nên bị gán thành `truck`. **Nhận nhầm:** `d19_168.jpg` — `truck` thật (cao 23 px) bị dự đoán là `car` với độ tin cậy 0,85 (cùng lỗi ở `d19_084`, `d19_253`, `d19_272`). Giả thuyết: `truck` nhỏ ở xa có hình dáng gần với pickup/SUV; với 18 box `truck` trong tập train, model nghiêng về lớp đa số `car`. Ngoài ra `d19_253.jpg` có một FP `pedestrian` (0,38) ở mép phải không có người trong nhãn test.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 rải đều 7 đoạn ghi (mỗi đoạn 2–3 ảnh). Model dồn lựa chọn vào một số đoạn: vòng 1 chọn 6/15 ảnh từ R07, vòng 2 chọn 5/15 từ R01, và chọn cảnh đông xe, nhiều xe nhỏ/chồng nhau hoặc có car/truck dễ nhầm (`d19_030`, `d19_085`). Ảnh model chọn có nhiều box hơn và pre-label đúng phần lớn (vòng 1 giữ nguyên 64/71 box), nên gán nhanh hơn, nhưng gần như không có `pedestrian` (vòng 1: 0, vòng 2: 1) — điểm bất định chỉ dựa trên box model đã thấy, nên lớp model chưa biết phát hiện sẽ ít được chọn.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Bộ test chỉ đến từ R04–R06, không trùng đoạn ghi nào của pool, nên đo được khả năng tổng quát sang cảnh mới nhưng chỉ cho ba cảnh. Ảnh trong cùng một đoạn tương quan cao, nên 30 ảnh có ít hơn 30 mẫu độc lập. `truck` (8 box) và `pedestrian` (9 box) quá ít để AP lớp ổn định: chênh lệch 0,01–0,04 giữa round1 và round2 không đủ để kết luận vòng 2 tệ hơn. Chỉ chạy một lần train cho mỗi vòng nên không có ước lượng độ biến thiên theo seed.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Dừng ở round2 vì đó là số vòng rubric yêu cầu và mAP50 đã chững lại (0,583 → 0,576). Model đã chọn sẵn 15 ảnh cho vòng 3 (`selections/round3.txt`). Nếu có thêm hai giờ: (1) gán vòng 3 và bổ sung ảnh có người, vì điểm bất định không tự chọn được lớp mà model chưa phát hiện — ví dụ thêm một bước chọn ảnh theo lớp hiếm hoặc trộn một phần ảnh ngẫu nhiên; (2) soát lại các box `car`/`truck` nhỏ trong nhãn train cho nhất quán; (3) chạy lại mỗi vòng với 2–3 seed để biết dao động mAP50 là bao nhiêu trước khi so sánh các vòng.
