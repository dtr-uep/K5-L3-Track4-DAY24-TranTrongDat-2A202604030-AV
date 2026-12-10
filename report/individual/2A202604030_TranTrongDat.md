# Báo cáo Day 24 · AV

- Họ tên: Trần Trọng Đạt, MSSV 2A202604030, mã lab CS09
- Python 3.12.10. Số liệu lấy từ lần chạy all lúc 13:30–13:32 (commit gốc 4a4051f, solution sha bea00bb2feda). Commit trước reveal: 690e9e8 (13:32:11).
- Verifier: python verify.py --mssv 2A202604030 --rerun cho kết quả 60/60 mục PASS, gồm chạy lại A, B, C và diagnose khớp trong dung sai 0,0001.
- Dữ liệu: src/av/results.json, src/av/results/A.csv, B.csv, C.csv, nhật ký src/av/results/runs.csv

## A · Lag và độ tươi

Dự đoán (ghi 12:36:11, trước lần chạy A đầu tiên lúc 12:37:04): "Điểm gãy 0.15, lag quá gần thì sẽ quá nhạy với đầu vào mới, lag quá cao thì đánh giá sẽ bị kéo theo thiên kiến từ lag cũ".

Cơ chế và điều kiện: độ trễ của LiDAR là 0,10 s, radar 0,05 s, camera 0,08 s. Runner chỉ xử lý những phép đo có stamp ≤ t − lag, theo thứ tự stamp. Phép đo cũ hơn thời điểm hiện tại của tracker thì bị bỏ (n_late). Lag lớn giúp ít phép đo bị bỏ hơn, nhưng trạng thái cũ hơn nên đầu ra phải ngoại suy xa hơn. Thí nghiệm dùng 4 seed tuning sạch và 4 seed eval. Cấu hình được chọn theo rmse_pos trung bình nhỏ nhất trên tuning.

Trung bình 4 seed. RMSE tính bằng m.

| split | thời gian | lag (s) | rmse_pos (m) | NIS trong dải | HOTA | số đo bỏ |
|---|---|---|---|---|---|---|
| tuning | stamp | 0,00 | 0,648 | 0,962 | 0,718 | 0 |
| tuning | stamp | 0,05 | 0,656 | 0,962 | 0,709 | 0 |
| tuning | stamp | 0,10 | 0,617 | 0,963 | 0,718 | 0 |
| tuning | stamp | 0,15 | 0,686 | 0,961 | 0,701 | 0 |
| tuning | stamp | 0,25 | 0,660 | 0,962 | 0,690 | 0 |
| tuning | stamp | 0,40 | 0,716 | 0,961 | 0,664 | 0 |
| tuning | arrival | 0,15 | 0,695 | 0,963 | 0,646 | 0 |
| eval | stamp | 0,10 | 0,836 | 0,956 | 0,557 | 0 |

Runner chọn stamp, lag 0,10 s. Lợi thế rất nhỏ: lag 0 tốt hơn trên 2 seed, lag 0,10 tốt hơn trên 2 seed còn lại. Eval kém hơn tuning chủ yếu do seed 134…225 (rmse 1,27 m, HOTA 0,375), là seed có lỗi radar bias.

Phép tính v·Δt ở 11 m/s: dùng giờ đến thay cho stamp làm vị trí lệch 11 × 0,10 = 1,10 m với LiDAR, 0,88 m với camera và 0,55 m với radar. Các cảm biến lệch nhau những lượng khác nhau, nên HOTA giảm từ 0,701 xuống 0,646 so với stamp cùng lag 0,15 s. Ở lag 0,40 s, tracker phải ngoại suy 4,4 m quãng đường, nên HOTA giảm còn 0,664.

Số đo bị bỏ bằng 0 ở mọi lag. Stamp nằm trên lưới 0,05 s và độ trễ cố định, nên phép đo có stamp cũ hơn luôn đến cùng bước hoặc sớm hơn phép đo có stamp mới hơn. Vì vậy không có điểm gãy, và tăng lag chỉ làm dữ liệu cũ đi.

Đối chiếu: dự đoán "điểm gãy 0,15 s" sai, vì không có phép đo nào bị bỏ. "Lag nhỏ quá nhạy" cũng sai: lag 0 cho HOTA và MOTA cao nhất. "Lag cao làm kết quả xấu đi" đúng, nhưng cơ chế là trạng thái bị cũ và phải ngoại suy xa hơn.

## B · Quỹ đạo và quyết định

Dự đoán (ghi 12:48:32, trước lần chạy B đầu tiên lúc 12:49:01). Câu này là câu mẫu do trợ lý AI soạn: "CTRV có FDE@6 s lớn nhất vì ω ước lượng từ track nhiễu bị ngoại suy quá đà trong 6 s; đa mode có minFDE nhỏ nhất vì có mode đổi làn khớp xe cắt làn. p* chọn được sẽ thấp hơn 0,2 (khoảng 0,1) vì bỏ sót bị phạt gấp 4 lần báo giả."

Điều kiện: đường thẳng 3 làn, xe cắt làn nhập làn ego lúc khoảng 9–10,5 s, lag 0,10 s. Tuning không có lỗi, eval có lỗi ẩn. ADE và FDE tính trên mode có xác suất cao nhất. Miss là FDE@6 s > 2 m.

Bảng ADE và FDE (m), miss (%), trung bình 4 seed:

| split | mô hình | ADE | FDE@1 s | FDE@3 s | FDE@6 s | miss | minFDE@6 s | brier-minFDE@6 s |
|---|---|---|---|---|---|---|---|---|
| tuning | CV | 1,327 | 0,633 | 1,227 | 2,219 | 32,8 | 2,219 | 2,219 |
| tuning | CTRV | 2,425 | 0,696 | 2,015 | 4,968 | 55,8 | 4,968 | 4,968 |
| tuning | đa mode | 0,758 | 0,401 | 0,702 | 1,234 | 19,7 | 0,806 | 0,964 |
| eval | CV | 1,554 | 0,787 | 1,433 | 2,558 | 37,1 | 2,558 | 2,558 |
| eval | CTRV | 2,519 | 0,849 | 2,116 | 5,004 | 60,5 | 5,004 | 5,004 |
| eval | đa mode | 0,870 | 0,513 | 0,814 | 1,349 | 22,1 | 0,847 | 1,033 |

Chi phí cảnh báo của đa mode theo p* trên tuning. Chi phí = 4 × bỏ sót + báo giả, trung bình mỗi seed.

| p* | chi phí | bỏ sót (seed) | báo giả (TB) |
|---|---|---|---|
| 0,05 | 10,75 | 0/4 | 10,75 |
| 0,10 | 2,75 | 0/4 | 2,75 |
| 0,20 | 3,50 | 1/4 | 2,50 |
| 0,30 | 3,75 | 2/4 | 1,75 |
| 0,50 | 3,25 | 2/4 | 1,25 |

Runner chọn đa mode và p* = 0,1. Trên eval: cảnh báo đúng 4/4 seed, nhưng trung bình 8,0 lần báo giả mỗi seed, nên chi phí là 8,0.

ADE/FDE so với chi phí cảnh báo: ở 1 s ba mô hình gần nhau, khác biệt tăng dần theo horizon. CTRV sai nhiều nhất vì ω nhiễu bị ngoại suy thành cung tròn trên đường thẳng. Đa mode tốt nhất vì kéo quỹ đạo về tâm làn. ADE chỉ đo mode xác suất cao nhất (thường là giữ làn), tức độ chính xác hình học. Chi phí cảnh báo lại phụ thuộc vào việc mode đổi làn, có xác suất thấp, vượt p* có đúng lúc không. Hai chỉ số đo hai khía cạnh khác nhau của quyết định phanh.

p* = 0,1 so với 0,2: ở 0,2 có một seed bị bỏ sót (tốn 4 điểm), trong khi chỉ bớt được 0,25 lần báo giả. Vì vậy 0,1 rẻ hơn (2,75 so với 3,50).

Độ hiệu chỉnh xác suất: brier-minFDE lớn hơn minFDE khoảng 0,16, tức xác suất trung bình của mode đúng chỉ khoảng 0,6. Mode đổi làn bắt đầu từ prior 0,1 và chỉ tăng khi vận tốc ngang đã rõ, nên xác suất hiệu chỉnh kém ở đầu thao tác đổi làn. Hệ quả là cảnh báo đúng chỉ đến 0,1–0,4 s trước lúc xâm nhập, quá muộn để phanh. Hàm chi phí không thưởng cho cảnh báo sớm nên không thấy được vấn đề này. Trên eval, lỗi cảm biến làm vận tốc ngang của các track khác bị nhiễu, nên báo giả tăng khoảng 3 lần.

Đối chiếu: cả ba ý của dự đoán đều đúng: CTRV có FDE@6 s lớn nhất (4,97 m), đa mode có minFDE nhỏ nhất (0,806 m), và p* = 0,1. Dự đoán không lường trước được lead rất ngắn và việc báo giả tăng mạnh trên eval.

## C · Chẩn đoán

Dự đoán (ghi 13:11:12, trước lần chạy C đầu tiên lúc 13:12:55): "Nếu chạy cùng tốc độ các frame tương đối giống nhau, latency khó phát hiện, lộ rõ nhất khi có sự thay đổi lớn về dữ liệu, ví dụ ô tô trước lệch hẳn sang 1 bên, dropout xảy ra nếu như đầu vào không thay đổi trong 1 khoảng thời gian kể cả khi xe trước di chuyển nếu hệ điều hành robot vẫn tiếp tụ gửi là dữ liệu mới nhất hiện có, ngoài ra có thể nhận ra nếu data age bị stale hoặc lâu hơn tần số gửi về của khoảng phân phối ổn định của thiết bị."

Chẩn đoán lúc 13:31:59, commit chẩn đoán trước reveal 690e9e8 lúc 13:32:11, reveal lúc 13:32:47.

Tín hiệu và phần code liên quan: loo_innovations (src/av/av_lab/scaffold.py:321) tính innovation của từng cảm biến so với track dựng từ hai cảm biến còn lại; đây là NIS bỏ từng cảm biến. Hàm diagnose (TODO 8 trong solution.py) phát hiện:
- dropout qua khoảng trống > 1 s trong chuỗi stamp;
- bias qua GLR |Σ nn|²/n;
- latency qua GLR (Σ gn·nn)²/Σ|gn|².

Ngưỡng báo động giả là 150 cho bias và 100 cho latency, chọn từ seed tuning sạch. Độ trắng (innovation_whiteness, TODO 3) không được dùng trong diagnose. run_fixed (scaffold.py:377) áp dụng bản sửa. Runner chọn refine_tau = False.

Bảng đối chiếu trên eval (lỗi thật lấy từ reveal):

| seed | lỗi thật | chẩn đoán | onset (s) | nis_mean trước → sau | MOTA trước → sau | correct | onset_error (s) |
|---|---|---|---|---|---|---|---|
| 125…293 | LiDAR latency 0,45 s | LiDAR latency | 8,40 | 1,030 → 0,950 | 0,657 → 0,683 | đúng | 0,02 |
| 129…188 | LiDAR latency 0,45 s | LiDAR latency | 8,40 | 1,083 → 0,970 | 0,679 → 0,818 | đúng | 0,09 |
| 134…225 | radar bias | radar bias | 8,35 | 1,081 → 1,012 | −0,006 → 0,772 | đúng | 0,02 |
| 750…089 | LiDAR latency 0,45 s | LiDAR latency | 11,40 | 1,048 → 0,961 | 0,766 → 0,826 | đúng | 1,31 |

Trên eval, chẩn đoán đúng 4/4, onset sai từ 0,02 đến 1,31 s. Sau khi bù, nis_mean của cả 4 seed về gần 1 và MOTA đều tăng; tăng mạnh nhất ở seed radar bias (từ −0,006 lên 0,772). Seed 750…089 có onset trễ 1,31 s; ở seed này rmse_pos lại tăng từ 0,709 lên 0,814 m dù MOTA tăng.

Trên tuning, chẩn đoán đúng 4/4. Radar bias: onset sai 0 s, MOTA tăng từ 0,13 lên 0,85 sau khi sửa. Camera latency: onset sai 7,45 s, bản sửa làm MOTA giảm nhẹ từ 0,84 xuống 0,81. LiDAR dropout: onset sai 0,1 s, metric không đổi. Camera bias: onset sai 2,05 s, scale ước lượng sai chiều (0,84 thay vì 1,12) nên RMSE tăng từ 0,63 lên 0,69.

Giới hạn với dropout: số đo không sai mà chỉ bị thiếu, nên không có gì để bù; metric trước và sau sửa giống hệt nhau. Mỗi khoảng mất dữ liệu dài 2,2–3 s. Track chỉ sống nếu hai cảm biến kia vẫn thấy vật; nếu không, tracker coast tối đa 1,5 s rồi xoá track. Trong lúc coast, covariance phình ra làm cổng gating rộng hơn, nên dễ ghép nhầm khi số đo quay lại.

Đối chiếu: ý latency lộ rõ khi có chuyển động tương đối lớn là đúng. Onset của camera latency ra 17,45 s, đúng giai đoạn xe vượt và xe tải rời làn, thay vì 10 s. Ý dropout nhận ra qua dữ liệu thiếu hoặc chậm hơn chu kỳ gửi đúng một phần: khoảng trống stamp phát hiện được ngay (sai 0,1 s), nhưng trường hợp gửi lại dữ liệu cũ không xảy ra trong mô phỏng, và NIS không đổi. Dự đoán không nói tới bias, trong khi bias lại lộ sớm nhất: radar bias bị phát hiện đúng tại onset.

## Giới hạn và tái lập

1. Chỉ có 4 seed tuning và 4 seed eval, nên kết luận chọn lag và p* có độ bất định lớn (lag 0 và 0,10 hoà 2–2).
2. Nhiễu radar trong mô phỏng là Gauss độc lập, cộng ít clutter. Radar thật có multipath, phản xạ giả và nhiễu phụ thuộc góc, nên ngưỡng GLR hiệu chỉnh trên mô phỏng sẽ báo động giả nhiều hơn khi chạy thực tế.
3. Ngưỡng chẩn đoán chọn trên ít seed sạch. Khi radar lỗi, track của LiDAR cũng bị kéo lệch theo, nên điểm GLR của hai cảm biến này gần nhau. Ước lượng scale của camera bias không đáng tin vì phần lớn số đo lỗi đã bị gating loại.

Lệnh chạy lại (trong src/av, bằng python của venv): python run_lab.py all --mssv 2A202604030, sau đó commit, rồi python run_lab.py reveal --mssv 2A202604030 và python verify.py --mssv 2A202604030 --rerun. Kết quả verifier: 60/60 mục PASS.
