# Монгол бичвэрийн extractive хураангуйллын судалгаа

**GitHub:** https://github.com/orgilSt1/mongolian-extractive-summarization

> **English summary.** A reproducible comparison of 21 extractive summarization configurations for Mongolian (Cyrillic) news:
> Lead-3 and TF-IDF / TextRank / LexRank / Mongolian BERT / Mongolian SBERT, each with optional sentence-position scoring and MMR.
> Corpus: 2,750 Ikon.mn articles (2,400 after cleaning). Hyperparameters are selected on a 30-article dev set; ROUGE is computed
> on a disjoint 45-article set against GPT-6 extractive silver references. One command (`python run_all.py`) rebuilds everything
> from the raw data: cleaning, experiments, ROUGE, statistics (Wilcoxon + Holm), summary and figures.

## Товч агуулга
Монгол (кирилл) мэдээний текстэд **21 extractive хураангуйллын тохиргоог** харьцуулсан судалгаа:
- **Суурь 5 арга:** TF-IDF, TextRank, LexRank, Mongolian BERT (`tugstugi/bert-base-mongolian-cased`), Mongolian SBERT (`gmunkhtur/paraphrase-mongolian-minilm-mn_v2`)
- **Арга тус бүрийн 4 хувилбар:** суурь, + Байрлал (Position), + MMR, + Байрлал + MMR
- **Харьцуулах суурь:** Lead-3 (мэдээний эхний 3 өгүүлбэр)
- **Нийт:** 1 + 5 × 4 = 21 тохиргоо, хураангуйн урт k = 3 өгүүлбэр

## Хурдан эхлэх
```bash
# Python 3.11 зөвлөж байна. torch-ийг өөрийн GPU/CPU-д тохирох хувилбараар https://pytorch.org-оос суулгаарай
pip install -r requirements.txt
python run_all.py            # Windows дээр: .\run_all.ps1
```
- Эхний ажиллуулалт BERT/SBERT embedding тооцоолно. NVIDIA GPU (CUDA) дээр 10 орчим минут, CPU дээр хэдэн дахин удаан ажиллана. Загварууд Hugging Face-ээс автоматаар татагдана.
- Дараагийн ажиллуулалтууд `cache/`-аас уншдаг тул хэдхэн минутад дуусна.
- Үр дүн `runs/<огноо_цаг>/` хавтсанд гарна. Хамгийн сүүлийн run-ийн нэр `runs/LATEST.txt` файлд бичигдэнэ. Эхлээд `results_summary.md`-ийг нээж үзээрэй.

## Pipeline
| Алхам | Скрипт | Юу хийдэг вэ |
|---|---|---|
| 1 | `scripts/prepare_data.py` | 2,750 түүхий мэдээг цэвэрлэж 2,400 болгоно. dev-30 болон eval-45 багцыг (seed=42) үүсгэнэ. Оролтын файлууд өөрчлөгдөөгүй эсэх, GPT-6-ийн 45 reference бүгд eval-45-ын өгүүлбэрүүдтэй таарч байгаа эсэхийг шалгана |
| 2 | `scripts/run_all_experiments.py` | dev-30 дээр hyperparameter-ийг сонгоно (τ, α, λ, IDF горим). 21 аргыг бүх 2,400 мэдээ болон eval-45 дээр ажиллуулна |
| 3 | `scripts/run_rouge_evaluation.py` | ROUGE-1/2/L тооцно. Хосолсон Wilcoxon тест хийж, Holm залруулга хэрэглэнэ |
| 4 | `scripts/audit_run.py` | 45 × 21 сонголт бүрэн, зөв эсэх, ROUGE нийцтэй эсэх, neural загварууд ажилласан эсэхийг шалгана |
| 5 | `scripts/write_summary.py` | `results_summary.md` (Монгол хэлээр) болон `results_table.csv` үүсгэнэ |
| 6 | `scripts/generate_figures.py` | 5 график зурна (`figures/`) |

Аль нэг алхам амжилтгүй болбол pipeline зогсоно. Run бүр шинэ хавтсанд бичигддэг тул өмнөх үр дүн дарагдахгүй.

## Хавтасны бүтэц
```
config.yaml                 бүх тохиргоо (run бүр config_used.yaml болгон хуулж хадгална)
run_all.py / run_all.ps1    нэг командаар бүгдийг ажиллуулна
data/raw/                   түүхий 2,750 мэдээ (оролт)
data/references/            GPT-6-ийн 45 extractive silver reference (оролт)
data/expected_hashes.json   оролтын файлуудын SHA-256
src/                        алгоритмууд, үнэлгээ, статистик
scripts/                    pipeline-ийн алхмууд, publish_results.py
results/                    нийтлэсэн эцсийн run (git-д ордог)
runs/, cache/, data/processed/   локал, дахин үүсдэг (git-д орохгүй)
```

## Аргачлалын гол дүрмүүд
- **Hyperparameter-ийн сонголт:** зөвхөн dev-30 дээр, intrinsic хэмжүүрүүдийн (coverage, title similarity, redundancy, order continuity) жинлэсэн шалгуураар сонгоно. Eval-45 болон ROUGE-ийг сонголтод огт ашиглахгүй. Туршсан бүх утга, шалгуурыг `results_summary.md`-ийн 2-р хэсэгт харуулна.
- **Тэнцүү оноо:** оноо тэнцвэл эх текстэд түрүүлж буй өгүүлбэр сонгогдоно.
- **Neural загварууд:** fine-tuning хийхгүй, pretrained embedding-ийг шууд ашиглана. BERT нь SentencePiece (slow) tokenizer ашиглана. Embedding нь masked mean pooling болон L2 normalization-аар гарна.
- **Жишиг хураангуй:** GPT-6-аар сонгуулсан 45 extractive silver reference. Хүний gold reference биш. Дахин үүсгэхгүй, бэлэн оролт гэж үзнэ.

## Давтагдах чадвар
- Нэг компьютер, ижил орчин (`requirements.txt`) дээр үр дүн бүрэн давтагдана. Сонгодог аргууд тодорхойлогдмол (deterministic), embedding cache-аас уншигдана.
- Cache-гүйгээр өөр GPU эсвэл өөр сангийн хувилбар дээр тооцвол embedding маш бага (бутархайн түвшинд) зөрж болно. Ийм тохиолдолд оноо бараг тэнцүү өгүүлбэрүүдийн сонголт ховор өөрчлөгдөх боломжтой.
- Run бүр `config_used.yaml`, `run_info.json` (сангуудын хувилбар), `pip_freeze.txt`-ийг хадгална. Cache бүр загвар, tokenizer, өгүүлбэрийн hash-аа хадгалах бөгөөд таарахгүй бол ашиглагдахгүй.

## Үр дүнг нийтлэх
```bash
python scripts/publish_results.py      # runs/LATEST.txt-д заасан run-ийг results/ руу хуулна
```

## Хязгаарлалт
- Жишиг нь AI-аар үүсгэсэн 45 silver reference. Хүний үнэлгээ хийгдээгүй.
- Зөвхөн Ikon.mn мэдээний домэйн хамрагдсан.
- Coverage болон redundancy нь TF-IDF орон зайн proxy хэмжүүр.
- Сонголтын шалгуурын жингүүдийг гараар тогтоосон. α, λ-г TextRank дээр тохируулаад бүх аргад хэрэглэсэн.

## Өгөгдөл ба лиценз
Ikon.mn-ийн мэдээний текстийн зохиогчийн эрх тухайн сайтад хамаардаг тул `data/raw/`, `data/processed/`, `data/references/` хавтсууд болон `results/qualitative_examples.json` файл энэ репод ороогүй. Туршилтыг давтахын тулд `data/raw/ikon_dataset.json` болон `data/references/reference_summaries.json` файлуудыг байршуулна. Тэдгээрийн бүрэн бүтэн байдлыг `data/expected_hashes.json` шалгана.
Кодын лиценз: *(TODO)*
