# Thích nghi captured5 từ VAIPE11: DINO-S và MobileCLIP2-S0

Người dùng yêu cầu làm tương tự model DINO-B đang trong góiPi. Xác minh mã gốc: initVAIPE11, thayhead5, train34normal/repeat12/6epoch, khôngtrain10defective hoặcvideo test.

- Dùng best VAIPE11 riêng của từngencoder, strict-load11head rồi thayclassifier5; giữ mọi trọng số cònlại vàgeostats VAIPE.
- Native preprocessing từngencoder; flips/rotation180/colorjitter.12/.12/.10 vàgeojitter.08 như adaptationcũ.
- DINO mở2blockscuối+norm; Mobile mởlaststage/finalconv/imageprojection. FrozenBN eval, khôngforget buffers sớm.
- Seed20261125, balanced replacement sampler theo5drug,34normal×12entries,6fixedepochs, microbatch8accumulate2(effect16), AdamWLRbackbone2e-5/head5e-4/decay.01/cosine. KhácBN microbatch sooriginal16.
- Khôngvalidation captured vì sốảnh nhỏ, khôngclaim generalization từtrain. Chọnfinalepoch6 khôngtestselection.
- Saukhi cảhaitrain xong mới chấm30frameGTlịch sử trongeval_video_test_3layers: detectorYOLOv7unionboxes+8%margin, frame-levelrecognition trêncùngROI cho3models. Đây khôngphảiperfragmentcounting, khôngchấmdefectbranch. Bộ30frame đãxem trước,khôngphảitestđộclập mới.
- Khôngghiđèsourcecheckpoint, khôngđổi detector/defect/runtime/archive/Hub/Pi.

[x]3tests warmstart/freeze/nativeinput.
[x]Train2×6 vàassertsources/datahygiene.
[x]Historicalevaluation/posthocPCtiming.
[x]Notebook/report/journal, review vàverification.

Mã `model/scripts/train_captured_small_encoders.py`; run `model/runs/recognition/captured5_small_encoders_20261125/`.

Hoàn tất2×6epoch; warmstart/source/final strictload verified, historical3models30/30, chưapromote.
