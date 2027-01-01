# EMA Bleeding

Türkçe metin okuma modeli EMA Lightning'in [Blood](https://github.com/anomalyco/blood) diliyle baştan yazılmış hâli. Konuşan
tek bir küçük program: Python, PyTorch ve ekran kartı gerekmez.

[English](README.md) · **Türkçe**

![75 saniyelik Türkçe konuşmayı bir dizüstünde dört iş parçacığıyla üretme süresi: Blood ile yazılan ema-bleeding 2,4 sn, aynı model ONNX Runtime ile 5,0 sn, PyTorch ile çalışan ema-lightning 11,9 sn](docs/demo.gif)

[EMA Lightning](https://huggingface.co/canberkkkkkk/ema-lightning), Canberk Aslan'ın geliştirdiği küçük bir modeldir (8,6
milyon parametre) ve Türkçe metinleri 48 kHz'de seslendirir. Bu proje, modelin çalışması için gereken her şeyin bağımsız bir
uyarlamasıdır: sayıları, tarihleri ve kısaltmaları okunuşa çeviren bölüm, akustik model, sesi üreten çözücü ve bunların
altındaki matris çekirdekleri. Aynı ağırlıkları çalıştırır, aynı sesi çok daha az işle üretir:

| 2017 model bir dizüstünde, cümle cümle, 4 iş parçacığı | ema-lightning 1.3.0, PyTorch | [ema-lightning-onnx](https://huggingface.co/ozcancelik/ema-lightning-onnx), ONNX Runtime | ema-bleeding |
|---|---|---|---|
| Hız | gerçek zamanın 6,3 katı | gerçek zamanın 15,2 katı | **gerçek zamanın 31,1 katı** |
| Akışta ilk sesin gelmesi | 249 ms | 133 ms | **70 ms** |
| Bir saniyelik konuşma için işlemci süresi | 575 ms | 182 ms | **94 ms** |
| En yüksek bellek kullanımı | 431 MB | 172 MB | **62 MB** |
| Açılış süresi | 4,5 sn | 1,6 sn | **0,09 sn** |

Yani PyTorch'tan yaklaşık 5 kat, ONNX Runtime'dan 2 kat hızlı ve ikisinden de az bellek kullanıyor.

PyTorch'un daha hızlı komutlar kullanabildiği yeni bir sunucu işlemcisinde PyTorch'a karşı fark 2,7–3,5 kat, bellek
kullanımı on ikide bir. ONNX Runtime orada ölçülmedi.
[Nasıl ölçüldüğü](docs/benchmarks.md) ve kendi bilgisayarınızda nasıl ölçeceğiniz ayrı bir sayfada (İngilizce).

**Dinleyin:** [Hugging Face sayfasında](https://huggingface.co/tamerkanak/ema-bleeding#listen) ya da örnekleri indirerek:
[kargo bildirimi](docs/samples/kargo.wav), [öykü](docs/samples/liman.wav), [soru](docs/samples/soru.wav).

## Deneyin

Bilgisayarınıza uygun arşivi indirin. İçinde program ve ağırlıklar var, toplam 33 MB kadar.

| Windows 10 veya 11, x64 | Linux, x64, her dağıtım | macOS 15 ve üstü, Apple silicon |
|---|---|---|
| [ema-bleeding-windows-x64.zip](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-windows-x64.zip) | [ema-bleeding-linux-x64.tar.gz](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-linux-x64.tar.gz) | [ema-bleeding-macos-arm64.tar.gz](https://github.com/tamerkanak/ema-bleeding/releases/latest/download/ema-bleeding-macos-arm64.tar.gz) |

Arşivi açın, klasörde bir terminal başlatın ve konuşturun:

```sh
./ema-bleeding -o merhaba.wav "Merhaba! Siparişiniz bugün 14.30'da teslim edilecek, tutarı 1.249,90 TL."
```

Windows'ta programın adı `.\ema-bleeding.exe`. Programlar imzalı değil: macOS'ta ilk açılıştan önce bir kez
`xattr -d com.apple.quarantine ema-bleeding` çalıştırın; Windows da programa güvenip güvenmediğinizi sorabilir.

## Kullanın

```sh
ema-bleeding -f haber.txt -o haber.wav             # istediğiniz uzunlukta bir metin dosyası
ema-bleeding --speed 1.2 --seed 7 -o a.wav "..."   # daha hızlı, ve aynı metnin başka bir okunuşu
ema-bleeding --rate 8000 -o telefon.wav "..."      # saniyede 48000, 24000, 16000 veya 8000 örnek
ema-bleeding --normalize "Saat 14.30'da"           # yalnızca okunuşu gösterir: saat on dört otuzda
```

`--raw`, 16 bitlik örnekleri üretildikçe standart çıktıya yazar; böylece dinlemeye hemen başlanabilir:

```sh
ema-bleeding --raw "Bu ses siz dinlerken üretiliyor." | ffplay -autoexit -nodisp -f s16le -ar 48000 -ch_layout mono -
```

Windows PowerShell 5.1'de Türkçe metni programa boruyla (`|`) göndermeyin, harfler bozulabilir. Metni yukarıdaki gibi doğrudan
yazın ya da UTF-8 bir dosyayı `-f` ile verin.

**Python'dan**, hiçbir şey kurmadan:

```python
import subprocess
pcm = subprocess.run(["./ema-bleeding", "--raw", "-q", "Merhaba!"], stdout=subprocess.PIPE, check=True).stdout
```

**Bir Blood programında** motor, bağımlılığı olmayan bir pakettir:

```sh
blood pkg add github:tamerkanak/ema-bleeding@v0.1.0 --path ema --caps .Fs,.Scheduler
```

```rust
let voice = ema.Voice.open("ema-lightning.safetensors")?
let samples = voice.say("Merhaba, nasılsınız?", ema.Settings {})?

// Ya da parça parça, gerisi üretilirken çalmak için:
let speech = voice.speech("Uzun bir metin...", ema.Settings { rate: 16000 })?
while speech.next(voice) is .Some(part) { play(part) }
```

Eksiksiz bir program: [examples/hello.blood](examples/hello.blood).

## Ses aynı mı?

Ağırlıklar özgün ağırlıklardır ve tam duyarlıktadır. Hiçbir şey nicemlenmedi, budanmadı, atlanmadı. Bir tohum sayısının (`seed`)
arkasındaki gürültü, PyTorch'un o sayı için ürettiği gürültünün aynısıdır; bu yüzden aynı tohum iki programda da aynı okunuşu
verir. Örnekler son bitine kadar eşit değildir: her toplam yuvarlanır ve iki program sayıları farklı sırayla toplar. PyTorch'un
kendi örnekleri de iş parçacığı sayısı değişince aynı nedenle değişir. Bu yüzden asıl soru, her birinin kesin sese ne kadar yakın
olduğudur. Kesin sesi, çift duyarlıkla çalıştırılan özgün model verir. [tools/compare.py](tools/compare.py) bunu ölçer:

- **Ses**, [Freya-TR-Eval](https://huggingface.co/datasets/freyavoice/freya-tr-eval) kümesinin 495 cümlesinde: 16 bitlik
  örneklerden kesin sesle aynı olanların oranı bu motorda %98,75, PyTorch'ta %98,68. Kalanların neredeyse hepsi 65.536
  basamaktan yalnızca bir basamak farklı.
- **Metin**: 495 cümlenin tamamı aynı okunuşa çevrildi. Tarih, fiyat, telefon ve birim dolu 5.000 uydurma cümlede bu oran
  %99,4.

Ayrıntılar [ölçüm sayfasında](docs/benchmarks.md#sound) (İngilizce). Bu motor her bilgisayarda ve kaç iş parçacığıyla çalışırsa
çalışsın bit düzeyinde aynı sesi verir.

## Sınırlar

- Model yalnızca Türkçe konuşur ve tek sesi vardır.
- Bu motor işlemcide çalışır. Ekran kartınız ya da aynı anda seslendirilecek yüzlerce metniniz varsa metinleri toplu işleyen
  [özgün paketi](https://github.com/canberk7/ema-lightning) kullanın.
- x64 işlemcide AVX2 ve FMA gerekir. Intel'de 2013'ten, AMD'de 2015'ten beri var.
- Özgün paket her sözcüğün ne zaman söylendiğini de verir, bu sürüm henüz vermez.
- Blood genç ve sık değişen bir dil. Depo, derlendiği sürümü sabitler.

## Derleyin

[Blood 0.0.29](https://github.com/anomalyco/blood#get-started), Clang ve programın yanında duracak
[ağırlık dosyası](https://huggingface.co/tamerkanak/ema-bleeding/resolve/main/ema-lightning.safetensors) gerekir.

```sh
git clone https://github.com/tamerkanak/ema-bleeding && cd ema-bleeding
blood build ema_bleeding.main -o ema-bleeding
blood test
```

Arşivdeki Linux programı kendi C kitaplığını içinde taşır, bu yüzden her dağıtımda çalışır. Kendi derlediğiniz program %6–8
daha hızlıdır.

Ağırlık dosyasını özgün dosyalardan kendiniz üretmek ve her aşamayı özgün paketle karşılaştıran testleri çalıştırmak için
[CONTRIBUTING.md](CONTRIBUTING.md), hızın nereden geldiği için [How it works](docs/how-it-works.md) sayfasına bakın (ikisi de
İngilizce).

## Emeği geçenler ve lisans

Model, ağırlıkları ve sesi Canberk Aslan'ın eseridir: [model sayfası](https://huggingface.co/canberkkkkkk/ema-lightning),
[kaynak kodu](https://github.com/canberk7/ema-lightning). Araştırmada kullanırsanız
[EMA Lightning](https://github.com/canberk7/ema-lightning/blob/main/CITATION.cff) projesine atıf yapın. Okunuş kuralları Erdem
Tuna'nın [normalizer-tr](https://github.com/erdemtuna/normalizer-tr) projesini izler. Bu depo iki projenin de resmî sürümü
değildir.

Buradaki her şey, iki proje gibi, [Apache 2.0](LICENSE) lisanslıdır; ayrıntılar [NOTICE](NOTICE) dosyasında. Ses yapaydır.
Dinleyenlerin gerçek bir insanın kaydı sanabileceği yerlerde bunu belirtin.
