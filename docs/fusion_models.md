# Ba bản fusion văn bản + ViT

Code cũ `src/fusion.py` vẫn giữ nguyên: mean fusion và Logistic Regression
stacking tiếp tục hoạt động. Ba bản mới có tên run, file kết quả và checkpoint
riêng; không tự chạy khi gọi `src/run_all.py` không có tham số.

## Kiến trúc

| Bản | Đầu vào fusion | Phần train |
| --- | --- | --- |
| `mlp_fusion` | RoBERTa `<s>` 768 + ViT CLS 768 | LayerNorm riêng, concat, Linear 1536→256, GELU, dropout 0.3, Linear 256→1; 396.801 tham số |
| `cross_attention_fusion` | RoBERTa tối đa 64 token + ViT 577 token, mỗi token 768 chiều | 4 block cross-attention hai chiều, 12 head, FFN 3072, residual + LayerNorm; classifier MLP giống bản nhẹ; khoảng 57 triệu tham số |
| `tfidf_vit_fusion` | TF-IDF tối đa 10.000 chiều + ViT CLS 768 | Concat, Linear 10768→512→128→2, GELU và dropout 0.3 giữa các lớp; 5.579.650 tham số nếu đủ 10.000 từ/ngram |

Cả hai encoder đóng băng hoàn toàn, luôn ở eval mode; chỉ fusion head nhận
gradient. ViT giữ đúng cách letterbox 384×384 và ImageNet normalization của
`src/models/vit.py`. Token ảnh gồm 576 patch + CLS. RoBERTa dùng token đầu chuỗi
trước classification head. Bản cross-attention mask text padding ở chiều ảnh
đọc text; hai nhánh trong một block cùng đọc trạng thái đầu block.

Hai bản RoBERTa dùng BCEWithLogitsLoss. Bản TF-IDF dùng CrossEntropyLoss với hai
logit, softmax lấy xác suất lớp 1 (clickbait). Ngưỡng đánh giá: 0.5 như các mô hình cũ. Early stopping
và ReduceLROnPlateau dựa vào validation loss, không chọn epoch bằng test. Mỗi fold
khởi tạo fusion head mới. Mặc định giữ checkpoint của tất cả fold; nếu dùng
`--keep best`, cả ba bản mới chọn fold bằng validation F1.

## TF-IDF + ViT + MLP

Bản này thay toàn bộ nhánh RoBERTa bằng TF-IDF; không tải RoBERTa/tokenizer.
Đây là baseline dùng **đặc trưng văn bản truyền thống**, còn classifier vẫn là
MLP, không phải Naive Bayes/SVM. Không diễn giải kết quả này thành kết quả của
Naive Bayes/SVM + ViT.

- Vocabulary và IDF chỉ fit trên tiêu đề train của từng fold. Validation/test
  chỉ transform; từ chưa gặp bị bỏ qua. Không có SVD hoặc projection trước concat.
- Mặc định: word unigram/bigram, `max_features=10000`, `min_df=2`, sublinear TF,
  L2 normalization. Đây là cấu hình riêng của baseline này, không khẳng định
  giống hoàn toàn vectorizer của mọi mô hình truyền thống cũ.
- 10.000 là giới hạn vocabulary. Nếu tập train có ít từ/ngram hợp lệ hơn,
  kích thước đầu vào MLP tự giảm thành `V + 768`; `tfidf_features` ghi V vào kết quả.
- ViT được đóng băng, lấy CLS 768 chiều, concat trực tiếp với TF-IDF. Chỉ MLP train.
  TF-IDF chỉ được chuyển sang dense theo minibatch; không tạo ma trận dense toàn dataset.
- `--encoder-source saved` ở bản này chỉ cần checkpoint ViT đúng fold.
  Checkpoint cuối chứa `tfidf.joblib`, ViT và MLP, có thể dự đoán offline.

## Hai nguồn encoder, cần phân biệt khi so sánh

`--encoder-source pretrained` (mặc định): RoBERTa-base công khai và ViT-B/16 SWAG
công khai, chưa fine-tune bằng nhãn clickbait. Hai bản mới dùng cùng nguồn này.
Lần đầu cần tải trọng số nếu máy chưa có cache.

`--encoder-source saved`: tải chính checkpoint text và ảnh của lượt đang chạy
từ `models/<scheme>/<run>/fold<k>/`. Chương trình kiểm tra dataset SHA-256, scheme
và fold; KHÔNG tự lấy best_fold thay cho fold thiếu. `--text-run` mặc định
`roberta-base`, `--image-run` mặc định `vit_b16`.

Hiện các run channel cũ chỉ giữ fold 1. Vì vậy, chưa thể chạy đủ 5 fold bằng
`--encoder-source saved` với các checkpoint đó. Muốn so sánh các kiểu fusion với
encoder đã fine-tune đúng fold, cần chuẩn bị đủ checkpoint mỗi fold bằng `--keep all`.
Không dùng một checkpoint fold 1 cho toàn bộ cross-validation.

Lệnh train lại encoder gốc là `python src/train.py transformer --keep all` và
`python src/train.py vit --keep all`. **Chỉ chạy khi muốn train lại**: pipeline
cũ sẽ thay kết quả/checkpoint của các run đó khi hoàn tất. Nếu cần giữ nguyên
thí nghiệm lịch sử, hãy chạy bước chuẩn bị encoder trong một bản sao project.
Việc thêm code này không chạy hai lệnh trên và không thay kết quả cũ.

Kết quả pretrained và saved có thể đặt cạnh nhau để tham khảo, nhưng không nên
quy toàn bộ chênh lệch cho fusion head nếu trọng số encoder khác nhau. Tương tự,
stacking cũ học trên validation, còn các neural heads mới học trên train.

## Chạy từ thư mục gốc

Dùng Python của môi trường project. Trên PowerShell:

```powershell
# Bản nhẹ; cache vector để không chạy encoder lại mỗi epoch/fold.
.\.venv\Scripts\python.exe src/train.py mlp_fusion --cache-dir data/cache/fusion --checkpoint-dir data/cache/fusion_training

# Bản nặng; không cache token, ít tốn ổ đĩa hơn nhưng encoder chạy lại mỗi epoch.
.\.venv\Scripts\python.exe src/train.py cross_attention_fusion --batch-size 4 --encode-batch-size 4 --accumulation-steps 4 --checkpoint-dir data/cache/fusion_training

# TF-IDF + Frozen ViT + MLP 512 -> 128 -> 2:
.\.venv\Scripts\python.exe src/train.py tfidf_vit_fusion --cache-dir data/cache/fusion --checkpoint-dir data/cache/fusion_training

# Có đủ chỗ trên ổ đĩa: thêm --cache-dir data/cache/fusion vào lệnh bản nặng.
# Với bộ dữ liệu hiện tại, token cache FP16 khoảng 18 GB cho MỘT bộ trọng số
# encoder, cộng overhead. Encoder riêng cho 5 fold có thể cần nhiều lần mức đó.

# Khi đã có đủ encoder checkpoint theo fold:
.\.venv\Scripts\python.exe src/train.py mlp_fusion --encoder-source saved --run-name saved --cache-dir data/cache/fusion
.\.venv\Scripts\python.exe src/train.py cross_attention_fusion --encoder-source saved --run-name saved --batch-size 4
.\.venv\Scripts\python.exe src/train.py tfidf_vit_fusion --encoder-source saved --run-name saved --cache-dir data/cache/fusion

# Xem tham số của từng bản:
.\.venv\Scripts\python.exe src/train.py mlp_fusion --help
.\.venv\Scripts\python.exe src/train.py cross_attention_fusion --help
.\.venv\Scripts\python.exe src/train.py tfidf_vit_fusion --help
```

Các lệnh mặc định chạy 5 fold channel, chưa phải benchmark hoàn tất khi chỉ có
code. `--scheme random` dùng split ngẫu nhiên chung của project. CPU chạy được,
nhưng bản nặng nên chạy trên GPU. `--device cuda` báo lỗi sớm nếu CUDA không có;
`auto` chọn CUDA nếu sẵn, nếu không dùng CPU. Chưa hỗ trợ DirectML trong module này.

Giảm `--batch-size` và `--encode-batch-size` khi thiếu bộ nhớ; tăng
`--accumulation-steps` để giữ effective batch size. Chỉ head được cập nhật, nhưng
uncached training vẫn cần forward qua hai encoder. CUDA BF16 tự bật nếu hỗ trợ;
CPU hoặc GPU không hỗ trợ BF16 dùng FP32 cho tính toán head.

## Cache, checkpoint và chạy tiếp

- Cache được khóa theo hash trọng số thật, tokenizer, preprocessing, mode,
  tiêu đề và nội dung file ảnh. Không chứa nhãn; thay nhãn không cần encode lại.
- Đặc trưng cache ở FP16; đường uncached cũng làm tròn FP16 để nhất quán.
- Pooled cache nhẹ; token cache lớn. Với cache, encoder được chuyển về CPU
  sau khi trích xuất để nhường VRAM cho head.
- Bản TF-IDF cache cả vector văn bản và CLS ảnh, khoảng 0,4 GB cho một lượt
  đầy đủ 18.616 mẫu với 10.000 đặc trưng, chưa tính overhead. Vocabulary/IDF thay
  đổi giữa các fold nên cache được tách theo hash riêng.
- `--checkpoint-dir` lưu head hiện tại, optimizer, scheduler, head tốt nhất và
  RNG cuối mỗi epoch. Chạy lại **cùng lệnh và tham số**, thêm `--resume` để tiếp tục.
  Epoch đang chạy dở sẽ được chạy lại. Fold đã hoàn tất có thể được nạp lại và đánh
  giá mà không train thêm. Đổi dữ liệu/trọng số/siêu tham số sẽ tạo checkpoint khác.
- Chạy lại cùng run sẽ cập nhật kết quả của chính run mới đó. Dùng
  `--run-name trial2` để tạo tên `mlp_fusion_trial2` hoặc
  `cross_attention_fusion_trial2` và giữ lần chạy trước.
- Checkpoint cuối chứa encoder, tokenizer/vectorizer và fusion head nên có thể
  dự đoán offline. Mỗi fold sao chép encoder; cần dự trù thêm dung lượng checkpoint.

## Dự đoán và so sánh

```powershell
.\.venv\Scripts\python.exe src/predict.py mlp_fusion "I found a GIANT snake!" --image data/thumbnail/example.jpg
.\.venv\Scripts\python.exe src/predict.py cross_attention_fusion "I found a GIANT snake!" --image data/thumbnail/example.jpg
.\.venv\Scripts\python.exe src/predict.py tfidf_vit_fusion "I found a GIANT snake!" --image data/thumbnail/example.jpg

# Kiểm tra checkpoint có tái tạo dự đoán đã lưu hay không:
.\.venv\Scripts\python.exe src/predict.py mlp_fusion --check

# Đọc kết quả của cả năm phương pháp; không sửa file kết quả:
.\.venv\Scripts\python.exe src/compare_fusion.py
```

Thay đường dẫn ví dụ bằng thumbnail thật. Với nhiều tiêu đề, lặp `--image` đúng
thứ tự, mỗi tiêu đề một ảnh. Python API: `predict_pairs(run, titles, images)`
hoặc `model.predict(df)` với `title_clean` và `thumbnail_path`. Dự đoán mặc định
trung bình các fold còn lưu, tải lần lượt để hạn chế VRAM; `--fold k` chọn một fold.

Kết quả mới:

```text
results/mlp_fusion.csv
results/cross_attention_fusion.csv
results/tfidf_vit_fusion.csv
results/predictions/<run>__<scheme>.csv
results/predictions/val/<run>__<scheme>.csv
models/<scheme>/<run>/run.json
models/<scheme>/<run>/fold<k>/fusion.pt
models/<scheme>/<run>/fold<k>/encoders/
```

`src/compare_fusion.py` đọc cả `results/fusion.csv`, lọc hai baseline
`roberta+vit_mean` và `roberta+vit_stack`, rồi thêm các run mới nếu đã có. Báo cáo
F1 của lớp clickbait (không phải macro-F1), mean/std qua fold, precision, recall,
accuracy và ROC-AUC. Cần dùng cùng dataset và split cho mọi phép so sánh.

## Kiểm tra code offline

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests dùng RoBERTa/ViT kích thước nhỏ với trọng số ngẫu nhiên và ảnh tổng hợp:
mask padding, gradient hai chiều, encoder đóng băng, cache invalidation,
fit/predict/save/load, resume epoch và từ chối checkpoint sai fold/dataset.
TF-IDF được kiểm tra không học từ validation, thay vocabulary khi fit fold mới,
gradient của MLP hai đầu ra và lưu/nạp cả vectorizer lẫn mô hình.
Tests không chứng minh F1 trên dataset thật; cần chạy các thí nghiệm trên để đo.
