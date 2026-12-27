# forgetgate-lab

Mô phỏng exact (số hữu tỉ `Fraction`, thư viện chuẩn thuần) cơ chế **khi nào
agent dùng robot nên quên lịch sử hội thoại**, lấy cảm hứng từ paper *When
Should Robot-Use Agents Forget?* (arXiv:2612.41181, nộp 24/12/2026,
https://arxiv.org/abs/2612.41181).

> **Phạm vi trung thực:** lab này chỉ đọc abstract của paper. Nó **không** tái
> lập robot, policy, giao thức rẽ nhánh phản thực tế hay số liệu của tác giả
> (xóa hội thoại đổi thành công tổng chỉ 1,15 điểm trên hỗn hợp cân bằng,
> che giấu +44,3 điểm sau trượt và −42,0 điểm khi nắm nguyên; Anchor
> Preemption nâng thành công episode trượt theo lịch 12,1% → 64,3%). Lab tự
> hình thức hoá quan sát cốt lõi của abstract ở quy mô nhỏ nhất: **hội thoại
> cũ giúp khi trạng thái vật lý còn khớp, hại khi đã trượt, và hỗn hợp cân
> bằng che giấu cả hai hiệu ứng**.

## Mô hình

- Episode cần `need = 4` đơn vị tiến độ trong ngân sách `budget = 8` bước.
  Xác suất tiến một bước phụ thuộc trạng thái thật (nắm giữ/trượt) và chế độ
  hội thoại (giữ/xóa): giữ-khi-nắm `3/4`, xóa `1/2` (lập kế hoạch lại từ
  camera mới), giữ-khi-trượt `1/8` (đi theo kế hoạch cũ đã sai).
- Năm chính sách: `retain` (giữ suốt), `clear` (xóa ngay), `delay(d)` (giữ
  `d` bước rồi xóa), `anchor` (kiểu Anchor Preemption: trước mỗi bước còn
  giữ hội thoại, kiểm tra tín hiệu frozen-vision — báo động thì dừng `halt`
  bước và xóa giữa chuyển động; độ nhạy `sens`, báo động giả `fp`),
  `biased_check` (như anchor nhưng hội thoại giữ lại làm lệch kiểm tra thị
  giác về phía "vẫn nắm", độ nhạy hiệu dụng nhân `1 − bias`), và `oracle`
  biết trạng thái thật. Biến thể động: nắm giữ có thể trượt giữa chừng với
  hazard mỗi bước. Mọi xác suất tính exact bằng DP — không Monte-Carlo.

## Phát hiện chính (số exact từ `benchmarks/run.py`, 10 bảng, <1 giây)

- **Che giấu là số học, không phải nhiễu**: xóa hội thoại cho **+0,6255**
  sau trượt (0,0112 → 0,6367) và **−0,3360** khi nắm nguyên
  (0,9727 → 0,6367); hỗn hợp cân bằng chỉ còn ròng +0,1447. Hiệu ứng ròng
  theo tỉ lệ trượt `p` là đúng `p·gain − (1−p)·loss`, điểm hoà vốn
  `p* = 0,3495`: dưới tỉ lệ trượt đó, xóa là quyết định sai dù nó cứu
  gần như mọi episode trượt. Báo cáo một con số tổng duy nhất là cách chắc
  chắn nhất để kết luận ngược.
- **Ngân sách bước quyết định dấu của kết luận**: ngân sách 6, xóa *thua*
  trên hỗn hợp cân bằng (ròng −0,0730, hoà vốn `p* = 0,5882`) vì lập kế
  hoạch lại không kịp xong; ngân sách 12, ròng +0,4008 và `p* = 0,0767`.
  Cùng một cơ chế, cùng tham số — chỉ đổi ngân sách là đảo ngược khuyến
  nghị "có nên xóa không".
- **Xóa muộn là chính sách tệ nhất theo từng trạng thái**: `delay(d)` đơn
  điệu tăng khi nắm và đơn điệu giảm khi trượt, và mọi `d ≥ 1` đều thua
  `clear` sau trượt (d=2: 0,4207 so 0,6367) trong khi hỗn hợp cân bằng cũng
  giảm đều theo `d` (0,6367 → 0,4920). Chờ thêm thông tin trước khi xóa
  không mua được gì: bước chờ tiêu đúng ngân sách mà việc khôi phục cần,
  và sau trượt `retain` đốt gần trọn ngân sách (7,9895/8 bước kỳ vọng).
- **Anchor Preemption sống chết ở chi phí dừng và báo động giả, không ở độ
  nhạy**: mặc định (`sens=3/4, fp=1/8, halt=1`) anchor đạt 0,6272 trên hỗn
  hợp cân bằng — hơn `retain` (0,4920) nhưng vẫn thua `clear` (0,6367).
  Bỏ chi phí dừng (`halt=0`) vọt lên 0,7285; `halt=2` tụt xuống 0,5102,
  `halt=3` còn 0,3916, tệ hơn giữ suốt. Báo động giả `fp=1/2` kéo xuống
  0,5181 ngay cả khi `sens=3/4`; ngược lại độ nhạy hoàn hảo `sens=1` với
  `fp=1/8` chỉ được 0,6465. Cảm biến hoàn hảo hai phía + dừng miễn phí khôi
  phục đúng oracle theo từng trạng thái.
- **Hội thoại giữ lại làm mù chính kiểm tra cứu nó**: `bias=1/2` (độ nhạy
  hiệu dụng còn một nửa) kéo anchor 0,6272 → 0,5654, riêng sau trượt
  0,4614 → 0,3378; `bias=1` thì kiểm tra không bao giờ phát hiện trượt và
  chính sách sụp đúng về `retain` sau trượt (0,0112). Đây là lý do kiểm tra
  phải "đóng băng" khỏi hội thoại: tín hiệu bị điều kiện hoá bởi thứ nó cần
  bác bỏ thì không còn là tín hiệu.
- **Khi trượt xảy ra giữa chừng, thứ hạng đảo lại**: episode bắt đầu nắm
  nguyên, hazard trượt mỗi bước `1/8`: `anchor` 0,7109 thắng cả `clear`
  0,6367 (xóa ngay trả giá lập kế hoạch lại trước khi có gì sai) lẫn
  `retain` 0,6261; hazard `1/4` anchor vẫn dẫn (0,6551). Chỉ khi hazard
  `1/2` (trượt gần như chắc chắn) xóa ngay mới thắng lại. Giá trị của
  preemption nằm ở việc *chưa* xóa khi chưa cần.
- **Census 81 ô tham số**: xóa thắng hỗn hợp cân bằng 59/81 ô, giữ thắng
  22/81; 19/81 ô có che giấu mạnh (cả gain lẫn loss > 0,2 mà |ròng| nhỏ hơn
  một phần tư hiệu ứng nhỏ hơn). Anchor mặc định thắng cả hai chính sách
  tĩnh chỉ 22/81 ô và thắng `clear` 36/81, còn cách oracle trung bình
  0,1536 — preemption với cảm biến/dừng mặc định chưa phải đáp án phổ quát,
  nó là đáp án khi dừng rẻ và báo động giả hiếm.

## Chạy

```bash
python3 -m benchmarks.run          # 10 bảng exact
python3 -m unittest discover -s tests
```

## English summary

Exact rational simulation of when a robot-use agent should forget its
dialogue history, inspired by arXiv:2612.41181 (abstract only; the authors'
robot, policies and numbers are not reproduced). An episode needs 4 progress
units in 8 steps; per-step success depends on the true grasp state
(hold/slip) and dialogue mode (retained/cleared). Policies: retain, clear,
delayed clear, Anchor-Preemption-style frozen-vision gating (sensitivity,
false alarms, halt cost), a dialogue-biased check, and an oracle, plus a
mid-task slip-hazard variant. Findings: clearing gains +0.6255 after slips
and loses −0.3360 on holds, so the balanced mix masks both (net +0.1447,
break-even slip share 0.3495); a tight step budget flips the sign of the
clearing verdict; delayed clearing is dominated state-by-state; preemption
lives or dies by halt cost and false alarms rather than sensitivity;
dialogue bias blinds the very check meant to rescue it; and when slips
arrive mid-task, preemption beats both static policies at moderate hazard.
