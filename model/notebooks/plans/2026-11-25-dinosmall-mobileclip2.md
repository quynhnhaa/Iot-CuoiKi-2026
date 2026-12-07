# DINOv2-S/14 rồi MobileCLIP2-S0 + geometry

Người dùng chọn chạy hai model theo thứ tự, ưu tiên chất lượng/tốc độ. Không đổi góiPi.

- DINOv2-S từ `timm/vit_small_patch14_dinov2.lvd142m`: ảnh336ImageNetnormalize, CLS+mean+maxpatch384→512, mở6blockscuối+norm tương tự teacher, geometry6→64.
- MobileCLIP2-S0 từ officialOpenCLIP `dfndr2b`: chỉ giữ imageencoder512, native256bilinear/RGB0–1/padgiữtỷlệ, khôngcentercrop, head512 vàgeometry nhưcũ. Khôngtextencoder trongcheckpoint.
- Train20epoch mỗi bản, batch8accumulate4(effective32), seed20261125,4view/sampler/classweights/smoothing nhưmốc, AdamWLRbackbone3e-5/head3e-4/decay.01/cosine. BNMobileCLIPthấy8mẫu, weightedCEmicrobatchkhôngđồngnhấtglobalweightedCE; ghi rõkhácbiệt.
- Validation2524ROI, train6984ROI táchgroup; không suy luận test. ChọnbestvalidationmacroF1, đo cleantrain/PCforward/perclass.
- Source/hash/version/config/initialcheckpoint được lưu; khôngpromote,exporthayupload.

[x]3tests: forwardreload/geometry/freezeblocks/noText/nativeMobileinput.
[x]Train2×20, kiểm tra checkpoint vàmatrices.
[x]Notebook,báocáo,nhậtký,review.

Khác pretrained/nativepreprocessing/lịchLR/microbatch, nên đây là candidatecomparison không phải ablationonlybackbone. Validationđãdùngnhiềulần, cầncameramới vàPi benchmark saukhichọn.

Hoàn tất: DINOsmall bestepoch6F1 95,70%; MobileCLIPbestepoch15F1 94,21%. Khôngpromote, cácgiớihạn perclass/PCtimingđượcghi.
