# fixstate-infer (Public) — çıkarım aracı

FixState modelleri (.hlgbin) için bağımsız çıkarım motoru: O(1) sabit durumlu
streaming forward, KV-cache yok. Eğitim kodu içermez.

## Kaynak haritası (hlg/rust içinden çıkarılacaklar)

- `src/lm.rs`, `src/freq_lm.rs` — LM çıkarım yolları
- `src/model.rs`, `src/nn.rs`, `src/multfree.rs` — blok/forward
- `src/binfmt.rs` — .hlgbin okuma
- `src/tokenizer.rs`, `src/cpu.rs` — token/metin yardımcıları
- `src/bin/hlg.rs` içindeki `lm` alt komutu → ayrı `fixstate-infer` bin'i

## Bağımlılık stratejisi

Çekirdek kodun canlı kaynağı **fixstate-train** (private) reposudur; bu repo
public build'in kendi kendine yetmesi için çekirdeğin sürüm-etiketli bir
snapshot'ını vendor'lar. İlk iş: çıkarılan dosyaların train-only
modüllere (`train.rs`, `gpu_train.rs`, `backward.rs`) bağımlılığını koparmak.
