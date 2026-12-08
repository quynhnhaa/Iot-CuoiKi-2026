# RepViT-M1.0 + geometry → multiscale → detail

Thiết kế thực hiện theo yêu cầu người dùng cho cả ba hướng. Giữ dữ liệu VAIPE11 train6984/validation2524, geometry6, ảnh336, seed20261125, sampler/classweights/LR/20epoch/4augmentation views như CE336. Không chấm test, không thay gói Pi.

1. **Baseline:** pretrained `repvit_m1_0.dist_450e_in1k`, bỏ classifierImageNet, finalfeature448 mean+max→512, fusiongeometry64→cosineclassifier11.
2. **Multiscale:** thêm mean+max pooled stage stride8(112channels) vàstride16(224channels), mỗi tầng linear→512; cộng với finalprojection, chia sqrt3 rồi cùngLN/GELU/dropout. Giữcommonhead/fusion/classifier kích thước.
3. **Detail:** dùng multiscale và thêm attention pooling học được trênstride8map. Conv1x1→spatialsoftmax, weighted sum112→512, cộng với ba globalprojections, chia sqrt4. Attention học có thể nhìn nền; không khẳng định đó là OCR/chữ khắc. Một forwardbackbone/ảnh, không hardcropgiữa viên.

Khởi tạo: tạo templatefull với backboneImageNet, lưuinitialstate; mỗi variant lấy các tensor tương ứng từ cùngtemplate, đảm bảobackbone/commonhead giốnghệt trướctrain. Chỉcó headmới khác giữavariants. Mỗivariant resetseed/sampler, chọnbestvalidationmacroF1 riêng. Dữ liệu và ảnhvalidation giốngmốcDINO/Mobile. LRbackbone3e-4/head1e-3, AdamWdecay.01, cosineschedule, batch32 nếuRAMcho phép. Nếu cầnđổibatch đểtránhOOM sẽđổi cảba trướcchạyvàghirõ.

- [x] Kiểm thử forward336/reload, commoninitialization, attentionnormalization/gradient vàgeometry.
- [x] Tảiweights chínhthức, ghi model/pretrainedcfg/hash/environment.
- [x] Chạy3×20epoch, chỉvalidation; đo sạchtrainvàPCforward.
- [x] Kiểmtra histories20/bestcheckpoint/confusion2524; attentionmaps trênảnh lỗi đại diện.
- [x] Báocáo/chạynotebook/cậpnhậtnhậtký; reviewđộclập.

Mãmới: `model/scripts/train_repvit_vaipe_experiments.py`; test: `model/tests/test_repvit_vaipe_experiments.py`; run: `model/runs/recognition/repvit_vaipe11_multiscale_detail_20261125/`.

Đây là thửnghiệm pháttriển mộtseed, validationđãdùngnhiềulần; cần camera/Pimới đểkếtluậntriểnkhai. Sốtham sốRepViTcustom sẽđếm từmodelthực, khônglấy nguyên6.8McủaclassifierImageNet.

Hoàn tất3×20epoch; batch16 cho cảba. BestmacroF1 baseline88,89%,multiscale86,50%,detail82,56%; fusion0/2524argmax disagreements cho cảba. Không chọn modelmới.
