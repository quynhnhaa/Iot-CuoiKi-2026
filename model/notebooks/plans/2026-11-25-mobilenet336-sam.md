# MobileNet CE336 + SAM

Người dùng đồng ý thử hướng được ưu tiên sau research: SAM trên student CE336 tốt nhất. Không đổi kiến trúc/dữ liệu/augmentation hoặc bật KD.

Thiết kế: SAM không adaptive, rho0.05, optimizer nền AdamW/LRbackbone3e-4/head1e-3/decay.01, cosine20epoch. Giữ initImageNet, seed20261125, batch32,4view, sampler/classweights/smoothing. Hai forward/backward cùng ảnh/dropoutmask; BN dùng batchstats cảhai, chỉ giữ buffers pass1. Restore parameters chính xác trước AdamWstep. BF16 GPU khôngscaler, dừng nếu gradient không hữu hạn. Giới hạn GPUmemory.12 vì tác vụ khác đang dùng chung.

- [x] Test perturb norm/restore, no-gradient/zero-gradient, BNbuffers.
- [x] Run20epoch, chọn bestvalidationmacroF1, không test.
- [x] Kiểmtra checkpoint/cleantrain/perclass/PCtiming; inference3.968.881params không tăng.
- [x] Notebook/báocáo/nhậtký vàreview.

SAM tăng chi phí train, so cùng20epoch/optimizersteps chứ không cùngFLOPs. Mộtrho/seed, validationđãdùngnhiềulần; chưa kết luận camera/Pi hay mọiSAM. Chưa chạy LDAM hoặc DKD trong lượt này. GóiPi không đổi.

Hoàn tất: bestepoch14, validationmacroF1 92,06% vsCE92,55%; không chọn thayCE336.4 SAM tests, tổng 19 tests liên quan passed; notebook thực thi thành công.
