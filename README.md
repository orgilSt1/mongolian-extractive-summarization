# Монгол хэл дээрх мэдээний бичвэрийг хураангуйлах аргын судалгаа

**GitHub:** https://github.com/orgilSt1/mongolian-extractive-summarization

Ikon.mn сайтын 2400 мэдээ дээр экстрактив хураангуйллын 21 тохиргоог (Lead-3 суурь арга; TF-IDF, TextRank, LexRank алгоритм; Монгол BERT, SBERT загвар; Position болон MMR аргачлал) ижил нөхцөлд харьцуулсан судалгааны код, үр дүн, өгүүллийн зургууд.

**Зохиогчид:** Ядармаа Мөнх-Оргил, Төмөрсүх Тэмүүлэн, Батаа Батзолбоо (удирдагч, b.batzolboo@must.edu.mn)
ШУТИС, Мэдээлэл, холбооны технологийн сургууль, Компьютерын Ухааны салбар

## Хавтасны бүтэц

| Хавтас | Агуулга |
|---|---|
| `training/` | Туршилтын бүх код, тохиргоо, нийтэлсэн үр дүн (`results/`). Дэлгэрэнгүйг [training/README.md](training/README.md)-ээс үзнэ үү. |
| `paper/` | Эцсийн өгүүлэл: `MunkhOrgil_Temuulen_Batzolboo.docx` (Word), `MunkhOrgil_Temuulen_Batzolboo.pdf`, `latex/` (XeLaTeX эх файл). |
| `paper/figures/` | Өгүүллийн зургууд хоёр хувилбараар: `rouge_x100/` (ROUGE × 100, өгүүлэлд ашигласан) ба `rouge_decimal/` (анхны 0–1 утга). `make_paper_figures_x100.py` болон `make_paper_figures.py` скриптүүд `training/results/`-аас тус бүрийг дахин үүсгэнэ. |

## Үндсэн үр дүн (ROUGE-L F1 × 100, Eval-45 багц)

| Арга | ROUGE-L |
|---|---|
| Lead-3 суурь арга | 47.7 |
| LexRank + Position | 45.0 |
| LexRank | 44.1 |
| BERT + Position + MMR | 40.7 |
| BERT | 32.2 |
| SBERT | 29.6 |

BERT загварт Position болон MMR аргачлалыг хослуулахад ROUGE-L 8.5 оноогоор өссөн нь Холмын залруулгын дараа статистикийн ач холбогдолтой цорын ганц ялгаа (p = 0.006) болсон.

## Өгөгдлийн тухай

Ikon.mn сайтын мэдээний текстийн зохиогчийн эрх тухайн сайтад хамаардаг тул **түүхий болон боловсруулсан өгөгдөл, жишиг хураангуй энэ репод ороогүй** (`training/data/raw/`, `training/data/processed/`, `training/data/references/`, `training/results/qualitative_examples.json`). Туршилтыг давтан ажиллуулах бол өгөгдлийг `training/data/raw/ikon_dataset.json` болон `training/data/references/reference_summaries.json` байршилд байршуулаад `training/README.md`-ийн зааврыг дагана уу. Өгөгдлийн бүрэн бүтэн байдлыг `training/data/expected_hashes.json` файлаар шалгадаг.
