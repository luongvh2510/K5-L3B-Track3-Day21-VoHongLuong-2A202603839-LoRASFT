# Mask audit · A-0002 · decision 3/4

Người dùng: Lo lx-0260 bi tre, doi sang xe khac phu hop giup toi.

## Phần được tính loss (37 / 1194 token)

```text
<tool_call>
{"name": "assign_vehicle", "arguments": {"shipment_id": "LX-0260", "vehicle_id": "XL-89"}}
</tool_call><|im_end|>
```

## Phần bị loại khỏi loss (trích)

```text
"customer_id": "C-002", "origin_hub": "CT1", "dest_city": "Cần Thơ", "status": "in_transit", "cold_chain": 0, "weight_kg": 1800, "promised_date": "2027-03-13", "vehicle_id": "XL-90"}
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
{"name": "find_vehicles", "arguments": {"hub": "CT1", "vehicle_type": "truck", "min_capacity_kg": 1800}}
</tool_call><|im_end|>
<|im_start|>user
<tool_response>
[{"vehicle_id": "XL-89", "type": "truck", "capacity_kg": 3000}, {"vehicle_id": "XL-87", "type": "truck", "capacity_kg": 5000}]
</tool_response><|im_end|>
<|im_start|>assistant
<think>

</think>


```

| Kiểm tra | Kết quả |
|---|---|
| Tool result có bị tính loss không | False |
| Prompt lúc inference là prefix của text training | True |
| Số token supervised theo mode | {'decision': 37, 'all-assistant': 106, 'everything': 1194} |
| Render cả trajectory: số lượt có prefix đúng | 1/4 |

## Nhận xét của bạn

Ở mode `decision`, loss chỉ được tính trên đúng 37/1,194 token (3.1%) là quyết định cuối cùng của dòng (`<tool_call>` gọi `assign_vehicle` cho tới token dừng `<|im_end|>`), còn toàn bộ system prompt, 6 tool schema, yêu cầu người dùng, các lượt assistant trước, `<tool_response>` và khối `<think>\n\n</think>\n\n` đều bị loại khỏi loss (`-100`). Tool result (`<tool_response>`) tuyệt đối không được tính loss vì đó là dữ liệu phản hồi từ môi trường (database SQLite) chứ không phải lời của model; nếu tính loss lên phần này thì model sẽ học cách tự bịa observation thay vì dựa vào kết quả tool thật. Nếu dùng mode `everything` (1,194/1,194 token = 100%, `tool results supervised = True`), phần lớn gradient sẽ bị kéo sang việc học thuộc prompt hệ thống, câu hỏi người dùng và nội dung `<tool_response>`, làm nhiễu mục tiêu học hành động gọi tool và dễ sinh ảo giác. Đồng thời, vì chat template của Qwen3 chỉ chèn `<think>\n\n</think>\n\n` trước lượt assistant cuối (render cả trajectory một lần chỉ khớp prefix ở 1/4 lượt), việc tách mỗi quyết định thành một dòng giúp đảm bảo `eval prompt is a prefix of the training text = True` cho mọi bước gọi tool.
