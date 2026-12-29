# Track A — Nghiên cứu & Thiết kế Query Relation Graph (`Gq = (Vq, Eq, Aq)`)

> **Trạng thái:** Design Wave 1 (chưa sửa `src/` — chờ `@scientist-reviewer` phản biện trước khi triển khai TDD).  
> **Ràng buộc:** Local-first (`RTX 3060 Laptop 6 GB VRAM`, `32 GB RAM`, **CPU-only** cho parser mặc định), giữ nguyên `original_query`, không bịa citation/số liệu/URL, dữ liệu ngoài là untrusted data.  
> **Lưu ý kiểm toán đường dẫn:** File `src/videntra/query/models.py` **không tồn tại** trong repo hiện tại; định nghĩa dataclass của `QueryGraph` nằm tại [schemas.py](../../src/videntra/query/schemas.py).

---

## 1. Phân tích Khoảng trống Codebase Hiện tại

Đọc trực tiếp [schemas.py](../../src/videntra/query/schemas.py), [rules.py](../../src/videntra/query/rules.py), [llm.py](../../src/videntra/query/llm.py), [translator.py](../../src/videntra/query/translator.py), và [query_understanding.py](../../src/videntra/retrieval/query_understanding.py) cho thấy 8 khoảng trống cấu trúc cốt lõi:

| Thành phần hiện tại | Đường dẫn & Dòng | Chức năng đang có | Hạn chế cụ thể so với `Gq = (Vq, Eq, Aq)` |
| :--- | :--- | :--- | :--- |
| Schema `QueryGraph v1` | [schemas.py:19-116](../../src/videntra/query/schemas.py#L19-L116) | `Entity`, `Predicate`, `LogicNode`, `ParserMetadata` | Không có node type cho `Event`, `Action`, `State`, `TemporalExpr`, `Quantifier`; không có edge list có hướng gõ kiểu rõ ràng (`Eq`) với `explicit`/`inferred`, `hard`/`soft`, `provenance`; `LogicNode` chỉ là cây `AND/OR/NOT` phẳng. |
| Clause splitter & temporal rules | [rules.py:286-600](../../src/videntra/query/rules.py#L286-L600) | `EventClause` tuyến tính với `relation_to_prev ∈ {start, before, after, simultaneous, unknown}`, mask quote, đảo `after`/`before` đầu câu & giữa câu | Chỉ tạo **cạnh chuỗi liền kề** `(idx-1, idx)` ([rules.py:598](../../src/videntra/query/rules.py#L598)); không biểu diễn được **partial order DAG**, sự kiện lồng nhau (`during`/`contains`), sự kiện lặp lại (`repeated`), quan hệ nhân quả (`causal`) hay điều kiện (`conditional`). |
| Entity & action regex | [rules.py:873-944](../../src/videntra/query/rules.py#L873-L944) | Regex `người áo <màu>` / `person in <color>`, map 80 lớp `COCO_SYNONYM_MAP`, 1 hành động chính `action_main` | Chỉ bắt **1 action chính** duy nhất (`re.search`, không phải per-clause SRL) ([rules.py:919](../../src/videntra/query/rules.py#L919)); không có coreference resolution (đại từ `he/she/it/they/họ/anh ta/nó`); không phân biệt hai cá thể khác nhau cùng lớp `person` ngoài pattern cứng `person in X`. |
| Spatial & temporal predicate binding | [rules.py:972-1106](../../src/videntra/query/rules.py#L972-L1106) | 1 `spatial_rel` và 1 `temporal_order` duy nhất cho cả câu | `RuleBasedQueryParser.parse()` chỉ gán **tối đa 1 cạnh thời gian** giữa `event_preds[0]` và `event_preds[1]` ([rules.py:1073-1096](../../src/videntra/query/rules.py#L1073-L1096)); `neg_m` gắn cờ `negation_scope_unresolved` toàn cục mà không cô lập được phạm vi mệnh đề phủ định ([rules.py:1123-1128](../../src/videntra/query/rules.py#L1123-L1128)). |
| Pronouns & multi-sentence opener | [rules.py:494-500](../../src/videntra/query/rules.py#L494-L500) | Ghép heuristic `first_subject` (2 từ đầu câu 0) vào đầu mệnh đề bắt đầu bằng `V-ing` | Không xử lý đại từ (`he`, `she`, `it`, `they`, `his`, `her`, `this`), không liên kết đối tượng xuyên câu (ví dụ *"A man stands behind a couch. He covers it with plastic."*), và không bắt được cấu trúc tiếng Việt chủ ngữ ẩn/đại từ (`anh ấy`, `cô ấy`, `nó`, `chiếc xe đó`). |
| Small-LLM Compact Wire & Reconciliation | [llm.py:175-239, 439-475](../../src/videntra/query/llm.py#L175-L239) | Prompt `compact-v1`, `extractive-v2`, `event-chunk-v1`, `event-chunk-aligned-v2`; `_reconcile_llm_chunk_order_and_relations` | `COMPACT_WIRE` chỉ hỗ trợ `op: "before"` ([llm.py:181](../../src/videntra/query/llm.py#L181)); `EVENT_CHUNK_ALIGNED_V2` giải quyết đại từ nhưng **trả về mảng string phẳng**, làm mất `temporal` DAG, `coreference` IDs, `repeated` multiplicity và `confidence`. Latency `Qwen2.5-1.5B NF4` thực đo trên live unseen ~`1.374,9 ms` (xem `docs/PROGRESS.md` mục 06/12/2026). |
| VI→EN Translator | [translator.py:93-98, 456-490](../../src/videntra/query/translator.py#L93-L98) | Mask quoted literals bằng sentinel số, tách mệnh đề trước khi dịch (`structure_preserving=True`) | `_REL_CONNECTOR_MAP` chỉ có 4 khóa (`before`, `after`, `simultaneous`, `unknown`); không bảo toàn `contains`/`during`, `repeated` (`twice`, `again`, `lần nữa`), hay coreference tag khi dịch từng mệnh đề rời rạc (`t_c = translate_clause_fn(c_raw)` dịch **mù ngữ cảnh** giữa các mệnh đề!). |
| Downstream Extraction | [query_understanding.py:345-478](../../src/videntra/retrieval/query_understanding.py#L345-L478) | `normalize_temporal_operator` gộp về `{before, after, simultaneous, start, unknown}`; `extract_event_chain_from_plan` chuyển đồ thị về chuỗi tuyến tính `EventClause[]` | Mọi cạnh không liền kề `(i, j)` với `|j - i| > 1` bị bỏ qua khi tính `relation_to_prev` ([query_understanding.py:437-450](../../src/videntra/retrieval/query_understanding.py#L437-L450)), khiến kiến trúc phía sau không thể khai thác ràng buộc bắc cầu, lồng nhau hay thực thể dùng chung. |

> **Kiểm tra môi trường CPU hiện tại (đo trực tiếp `.venv`):** `scipy=True`, `networkx=True`, `lightgbm=True`, `transformers=True`, `torch=True`, còn `spacy=False`, `underthesea=False`, `pyvi=False`, `ot=False`. Do đó prototype Track A giai đoạn đầu phải chạy được **zero-new-dependency** trên CPU (`stdlib + networkx` + optional `Qwen2.5-1.5B` fallback hiện có).

---

## 2. Khảo sát Tài liệu Đã Xác minh (Track A)

> Quy tắc liêm chính: mọi bài báo, URL và repo dưới đây đều được kiểm tra trực tiếp qua `search_web`. Trường nào chưa đọc toàn văn hoặc chưa công bố được ghi rõ `Not Reported` / `Not Verified`. Tuyệt đối không so sánh điểm giữa các benchmark/backbone khác nhau.

| Công trình / Toolkit | Venue & Năm | URL Paper / Repo (License) | Formulation / Kiến trúc chính | Eval Protocol & Kết quả / Ablations | Hạn chế & Khả năng chuyển giao | CPU / RTX 3060 6GB |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **HGR** (Chen et al.) | CVPR 2020 | [arXiv:2003.00392](https://arxiv.org/abs/2003.00392) · [cshizhe/hgr_v2t](https://github.com/cshizhe/hgr_v2t) (`Not Reported`) | Tách text thành đồ thị phân cấp 3 tầng (**event → action → entity**) + attention-based graph reasoning hướng dẫn biểu diễn video đa tầng và cộng gộp điểm global-to-local. | Video-text retrieval (bộ clip ngắn như MSR-VTT/VATEX); exact published numbers chưa trích xuất toàn văn (`Not Reported`). | **Chuyển giao:** Phân tầng `Event`/`Action`/`Entity` & matching global-to-local. **Không tương thích:** GNN huấn luyện đồng thời trên toàn video cho global retrieval, không xử lý Allen temporal constraints hay multi-event boundaries. | Khả thi (graph size nhỏ ~5–15 nodes). |
| **HANet** (Wu et al.) | ACM MM 2021 | [arXiv:2107.12059](https://arxiv.org/abs/2107.12059) · [Roc-Ng/HANet](https://github.com/Roc-Ng/HANet) (`Not Reported`) | Phân rã **đối xứng** cả video và text ở 3 mức: event (sentence/video), action (verbs/motion), entity (nouns/appearance); alignment individual-local-global (`frame↔word`, `clip↔context`, `video↔text`). | MSR-VTT, VATEX retrieval (`Not Reported` exact scores trong đợt quét abstract). | **Chuyển giao:** Nguyên tắc **căn chỉnh đối xứng** đa mức hạt giữa `Gq` và `Gv` (khắc phục representation asymmetry). **Không tương thích:** Giả định câu đơn clip ngắn, chưa có coreference/Allen order. | Khả thi với feature cache sẵn. |
| **SGRAM** (Choi et al.) | DLG4NLP@NAACL 2022 & arXiv 2022 | [2022.dlg4nlp-1.4](https://aclanthology.org/2022.dlg4nlp-1.4/) · [arXiv:2210.08675](https://arxiv.org/abs/2210.08675) (`Not Reported`; dùng `SapienzaNLP/spring`) | Pipeline 2 bước: `Text → AMR graph → BART/T5 → Scene Graph`; lập luận AMR nắm vai trò ngữ nghĩa (`ARG0`, `ARG1`) tốt hơn dependency tree phẳng. | Đánh giá scene graph parsing (SPICE / F1; exact scores `Not Reported`). | **Chuyển giao:** Dùng vai trò ngữ nghĩa kiểu AMR/SRL (`ARG0/ARG1/ARG2/LOC/TMP`) thay vì chỉ bắt regex 1 action. **Không tương thích:** Chạy seq2seq AMR parser + BART/T5 nặng, không hỗ trợ tiếng Việt bản địa. | Nặng cho CPU online; chỉ tham khảo schema. |
| **Simple BERT SRL/RE** (Shi & Lin) | arXiv 2019 | [arXiv:1904.05255](https://arxiv.org/abs/1904.05255) (`Not Reported`) | Fine-tune BERT trực tiếp cho Relation Extraction & SRL **không cần** cây cú pháp ngoài (POS/dependency). | CoNLL SRL / RE benchmarks (`Not Reported` exact scores trong abstract). | **Chuyển giao:** Chứng minh semantic role extraction khả thi bằng encoder nhẹ (~110M) mà không cần parser cú pháp cứng. **Hạn chế:** Chưa có tiếng Việt và chưa gắn span thời gian video. | Khả thi CPU (~tens–hundreds ms tùy độ dài), cần cài model riêng. |
| **MATRES** (Ning et al.) & **NeuralTempRel** | ACL 2018 / EMNLP 2019 | [arXiv:1804.07828](https://arxiv.org/abs/1804.07828) · [qiangning/matres](https://github.com/qiangning/matres) · [EMNLP19](https://github.com/qiangning/NeuralTemporalRelation-EMNLP19) (`Not Reported`) | Mô hình đa trục (main/intention/opinion/hypothetical) + tập trung vào **start-points** để tăng IAA (Cohen's Kappa từ ~60s lên ~80s), 4 nhãn `{BEFORE, AFTER, EQUAL, VAGUE}`. | TempEval-3/TimeBank/AQUAINT/Platinum. | **Chuyển giao:** **Cực kỳ quan trọng** — gán nhãn **`VAGUE` (`unknown`)** thay vì ép `BEFORE` khi mơ hồ, và tách quan hệ start-point khi end-point mơ hồ (liên quan trực tiếp `monotonic` vs `strict` order!). | Rất nhẹ (schema/ILP/constraint rules). |
| **TempEval-3** & **OmniEvent** | SemEval 2013 / THU-KEG | [THU-KEG/OmniEvent](https://github.com/THU-KEG/OmniEvent) (`Not Reported`) | Chuẩn trích xuất event, timex, temporal relation (`Before/After/Includes`); `OmniEvent` chuẩn hóa event detection & argument extraction trên PyTorch/HF. | IE benchmarks (`Not Reported`). | **Chuyển giao:** Định nghĩa trigger + arguments + timex (`TemporalExpr`). **Hạn chế:** Hướng văn bản tin tức tiếng Anh/Trung, quá rộng cho truy vấn tìm video. | Toolkit hỗ trợ inference nhẹ nếu cần offline. |
| **PhoNLP** (Nguyen & Nguyen) | NAACL 2021 | [arXiv:2101.01476](https://arxiv.org/abs/2101.01476) · [VinAIResearch/PhoNLP](https://github.com/VinAIResearch/PhoNLP) (`Not Reported`) | Joint multi-task POS + NER + Dependency Parsing cho tiếng Việt trên nền PhoBERT (`UD_Vietnamese-VTB` / `UD_Vietnamese-TueCL` là tài nguyên UD chuẩn). | Tiếng Việt multi-task vượt single-task PhoBERT (`Not Reported` exact F1 ở abstract). | **Chuyển giao:** Nền tảng tốt nhất nếu nâng cấp parser tiếng Việt bản địa (**trước khi dịch VI→EN**). **Hạn chế:** Cần tải PhoBERT + `phonlp` (hiện chưa cài trong `.venv`), thêm latency CPU. | Khả thi offline/optional; quá nặng cho cold-start mặc định. |
| **GLiNER** | NAACL 2024 | [arXiv:2311.08526](https://arxiv.org/abs/2311.08526) · [urchade/GLiNER](https://github.com/urchade/GLiNER) (`Not Reported`) | Bidirectional transformer encoder cho zero-shot NER / entity extraction mở (open-vocabulary), chạy nhanh trên CPU thay vì LLM autoregressive. | Zero-shot NER (`Not Reported`). | **Chuyển giao:** Mở rộng khỏi `COCO-80` đóng kín sang thực thể mở (vật thể, địa điểm, hành động) trên CPU. **Hạn chế:** Chỉ trích xuất node `Entity`/`Location`, chưa giải quyết quan hệ Allen hay coreference. | Rất khả thi CPU (ONNX/bidirectional). |
| **Maverick** | ACL 2024 | [arXiv:2407.21489](https://arxiv.org/abs/2407.21489) · [SapienzaNLP/maverick-coref](https://github.com/SapienzaNLP/maverick-coref) (`Not Reported`) | Pipeline coreference resolution discriminative (~500M params, DeBERTa-v3), nhanh hơn LLM 13B tới ~`170×` trên CoNLL-2012. | CoNLL-2012 (`Not Reported` exact F1 từ abstract). | **Chuyển giao:** Giải bài toán đại từ `he/she/it/they` xuyên mệnh đề tiếng Anh với chi phí nhỏ hơn LLM. **Hạn chế:** Chủ yếu tiếng Anh; chưa cài trong `.venv`. | ~500M params: khả thi CPU (chậm hơn rule), rất nhẹ trên GPU 6GB nếu chạy tách pha. |
| **Vgent** (Shen et al.) | NeurIPS 2025 | [arXiv:2510.14032](https://arxiv.org/abs/2510.14032) (`Not Reported`) | Graph-based Retrieval-Reasoning-Augmented Generation cho long video: giữ quan hệ ngữ nghĩa liên clip + bước kiểm chứng trung gian khử nhiễu retrieval. | Long Video QA/Understanding (`Not Reported`). | **Chuyển giao:** Tư duy kiểm chứng quan hệ liên sự kiện trung gian để khử ứng viên nhiễu. **Không tương thích:** Phụ thuộc LVLM cho QA sinh text, không phải single-shot VPG 6GB. | Quá nặng nếu bê nguyên LVLM; chỉ lấy cơ chế verification. |
| **RAVU** | arXiv 2025 | [arXiv:2505.03173](https://arxiv.org/abs/2505.03173) (`Not Reported`) | Spatio-temporal graph làm bộ nhớ dài hạn cho video + phân rã truy vấn phức tạp thành các bước compositional reasoning tuần tự trên graph. | Multi-hop Video QA (`Not Reported`). | **Chuyển giao:** Tách truy vấn thành chuỗi bước phụ thuộc thực thể để kiểm tra trên đồ thị video. **Không tương thích:** Xây dense spatio-temporal graph toàn video tốn chi phí. | Chỉ dùng phần **query decomposition**; không dựng graph toàn kho. |
| **SGRAF** & **VTG-LLM** | AAAI | [Paranioar/SGRAF](https://github.com/Paranioar/SGRAF) · [gyxxyg/VTG-LLM](https://github.com/gyxxyg/VTG-LLM) (`Not Reported`) | `SGRAF`: lọc & suy luận tương đồng trên đồ thị (image-text matching). `VTG-LLM`: tích hợp kiến thức timestamp vào LLM cho temporal grounding. | Image-text / TVG (`Not Reported`). | **Chuyển giao:** Cơ chế **filtration** (`SGRAF`) để loại bỏ cạnh/node nhiễu có confidence thấp trước khi khớp đồ thị. `VTG-LLM` quá nặng cho serving local 6GB. | Filtration cực nhẹ CPU; LLM serving không phù hợp. |

> **Lưu ý:** Trong bộ tài liệu nội bộ đã kiểm chứng ([vpg_sota_full_chain_methods.md](vpg_sota_full_chain_methods.md)), `VideoComp` (CVPR 2025, `arXiv:2504.03970`) và `MeVTR` (ICCV 2023, `arXiv:2308.11551`) cũng xác nhận rằng mất mát thông tin **thứ tự (`Order`), thay thế thực thể (`Replace`), và phủ hợp toàn chuỗi (`All-Hit`)** là các điểm yếu trung tâm của bi-encoder phẳng.

---

## 3. Thiết kế Schema `Gq = (Vq, Eq, Aq)` cho VIDENTRA

Để **tương thích ngược** với [schemas.py](../../src/videntra/query/schemas.py) (`QueryGraph v1`), `Gq` mở rộng dưới dạng `schema_version = "2.0"` (không phá API cũ): vẫn giữ nguyên `original_query`, `language`, `entities`, `predicates`, `logic`, và bổ sung lớp biểu diễn đồ thị có hướng `nodes (Vq)`, `edges (Eq)`, `attributes (Aq)`.

### 3.1. Tập Đỉnh Gõ Kiểu (`Vq`)

Mỗi đỉnh $v \in V_q$ có cấu trúc:
$$v = (\text{id},\; \text{type},\; \text{label},\; \text{source\_span} = [c_s, c_e],\; \text{clause\_id},\; \text{lang},\; \text{provenance},\; \text{is\_explicit},\; \text{confidence},\; \text{uncertainty\_flags},\; \text{attrs})$$

Các `node_type` bắt buộc:
1. **`Entity`**: Tác nhân/người/thực thể có danh tính xuyên sự kiện (e.g., `person_1`, `dog_1`), hỗ trợ `canonical_ref` sau coreference và `plurality`/`distinct_group` (e.g., hai người khác nhau `person_1 != person_2`).
2. **`Event`**: Mệnh đề sự kiện có khoảng thời gian trong video (e.g., `ev_0`, `ev_1`), mang `clause_text` (giữ gốc + bản dịch EN song song), `polarity ∈ {positive, negative, uncertain}`, `occurrence_index` (cho sự kiện lặp lại: lần 1, lần 2), `modality_hint ∈ {visual, ocr, asr, audio_visual, mixed}`.
3. **`Action`**: Vị từ hành động chuẩn hóa gắn với `Event` (e.g., `cover`, `cut`, `jump`), tách khỏi thực thể để bắt case *"same actor, different action"* hoặc *"same action, repeated"*.
4. **`Object`**: Vật thể tham gia sự kiện (`COCO-80` hoặc **open-vocab noun phrase** không bị khóa vào 80 lớp).
5. **`Attribute`**: Thuộc tính gán cho `Entity`/`Object`/`Location` (màu sắc — giữ cờ mơ hồ `xanh → {blue, green}`, kích thước, trang phục, vật liệu).
6. **`State`**: Trạng thái đầu/cuối của thực thể (`open/closed`, `empty/full`, `raw/cooked`, `standing/sitting`) để liên kết trực tiếp với Track B (State Transition).
7. **`Location`**: Địa điểm/bối cảnh (`kitchen`, `couch`, `outside`, `on stage`).
8. **`TemporalExpr`**: Biểu thức thời gian tường minh (`at the beginning`, `midway`, `for 5 seconds`, `twice`, `01:20–01:35`).
9. **`Quantifier`**: Lượng từ/số đếm/tần suất (`two`, `three times`, `all`, `at least one`, `several`).
*(Tương thích ngược v1: `text_region` → `Object` với `modality="ocr"`; nội dung lời nói → `Object`/`Attribute` với `modality="asr"` và giữ verbatim chuỗi trích dẫn.)*

### 3.2. Tập Cạnh Có Hướng Gõ Kiểu (`Eq`)

Mỗi cạnh $e = (u \xrightarrow{\text{rel}} v) \in E_q$ có siêu dữ liệu:
$$e = (\text{src},\; \text{dst},\; \text{family},\; \text{rel},\; \text{polarity},\; \text{constraint\_strength} \in \{\text{hard}, \text{soft}\},\; \text{is\_explicit},\; \text{provenance},\; \text{source\_span},\; \text{confidence},\; \text{uncertainty\_flags})$$

8 họ quan hệ (`family`):
1. **`semantic_srl`**: `ARG0` (agent/actor), `ARG1` (patient/theme), `ARG2` (recipient/instrument), `LOC` (location), `TMP` (temporal anchor), `MOD` (attribute/state modifier), `TEXT_OF` (OCR literal binding), `SPEECH_OF` (ASR phrase binding).
2. **`temporal_allen`**: Ánh xạ trực tiếp **13 quan hệ cơ bản của Allen's Interval Algebra (1983)** + `vague/unknown` (lấy cảm hứng từ `MATRES`!):
   - Disjoint strict: `before (b)`, `after (bi)`
   - Touching: `meets (m)`, `met_by (mi)`
   - Partial overlap: `overlaps (o)`, `overlapped_by (oi)`
   - Nesting/containment: `during (d)`, `contains (di)`, `starts (s)`, `started_by (si)`, `finishes (f)`, `finished_by (fi)`
   - Simultaneous: `equals (eq)`
   - Uncertainty-preserving: `concurrent_or_overlap` (khi gặp `while/trong khi`, là tập hợp con `{o, oi, d, di, s, si, f, fi, eq}` thay vì ép cứng `eq`!), `precedes_monotonic` (cho cặp câu kể liên tiếp ActivityNet khi GT chồng lấn `31.3%` — **không ép disjoint!**), `unknown` (tương ứng toàn bộ 13 quan hệ $\mathcal{A}$).
3. **`spatial`**: `left_of`, `right_of`, `above`, `below`, `inside`, `near`, `in_front_of`, `behind` (luôn gắn `uncertainty="perspective_ambiguous"` cho `behind`/`left_of`/`right_of` nếu thiếu hệ quy chiếu!).
4. **`coreference`**: `same_entity`, `possessive_of`, `part_of`, `distinct_from` (giúp Track B/C phân biệt *"another man"* vs *"the same man"* — nếu không rõ thì giữ `unknown_identity`, **tuyệt đối không gán `distinct_from`!**).
5. **`causal`**: `causes`, `enables`, `results_in` (từ `because`, `so`, `to`, `để`, `nhờ`, `khiến`, `làm cho`). Thường gán `soft` + `inferred` nếu không có liên từ tường minh.
6. **`conditional`**: `if_then`, `unless` (`if`, `when`, `nếu`, `trừ khi`).
7. **`negation`**: `negates` (trỏ từ toán tử phủ định vào đúng `Action`/`Event`/`Attribute`/`Spatial` node bị phủ định, thay vì phủ định toàn bộ câu!).
8. **`repeated`**: `repeat_of` (`again`, `once more`, `twice`, `lần nữa`, `quay lại`, `tiếp tục` — liên kết hai đỉnh `Event` khác nhau `ev_2 -> repeat_of -> ev_1` để tránh bộ định vị gộp chúng vào cùng 1 span!).

### 3.3. Thuộc tính Toàn cục Đồ thị (`Aq`) & Bất biến An toàn

- `original_query`: chuỗi gốc bất biến (không sửa, không mất dấu).
- `translated_query_en`: bản dịch EN nếu input là tiếng Việt (`None` nếu EN).
- `narrative_vs_chronological_map`: ánh xạ `surface_order_idx <-> topo_order_idx` để giữ nguyên provenance khi đảo `B after A` → `A before B`.
- `provenance`: `{parser_mode, model_revision, schema_version, rule_version, latency_ms, fallback_reason}`.
- `contradictions`: danh sách mâu thuẫn phát hiện tĩnh (mục 3.5).
- `hard_vs_soft_policy`:
  - **`hard`**: **CHỈ** áp dụng khi `is_explicit == True`, `confidence >= τ_hard`, không có cờ `uncertainty`, và không mâu thuẫn với Allen closure (e.g., exact quoted OCR literal, explicit `"A before B"` không đi kèm `while`, explicit `repeat_of`).
  - **`soft`**: mọi quan hệ `inferred`, `simultaneous/while` đa nghĩa, `causal`, `spatial` 2D, `coreference` heuristic, hoặc khi `parser_mode == "fallback"`.
- **Confidence/Uncertainty:** Ghi rõ `confidence_kind = "uncalibrated_heuristic"` cho rule parser (hoặc `"raw_llm_uncalibrated"` cho LLM); **không coi confidence chưa Platt-calibrate là xác suất**.

### 3.4. Kiến trúc Hybrid CPU-First Parser (`GqBuilder`)

```text
Input Query (VI / EN / Mixed, quoted literals masked first!)
   │
   ├─► [Step 0] Quote/Literal Sentinel Shield & Language Detect (reused from rules.py / translator.py)
   │      • Giữ nguyên original_query & char offsets gốc
   │
   ├─► [Step 1] Fast Deterministic Clause & Discourse Parser (CPU < 2 ms, zero new deps)
   │      • Tách câu & mệnh đề phức (hỗ trợ multi-sentence, after/before/while/during/then/again/twice/nếu/vì)
   │      • Nếu là tiếng Việt: phân tích discourse/negation/repeat/literal TRÊN CÂU VI GỐC trước khi dịch!
   │
   ├─► [Step 2] Context-Aware VI→EN Translation (nếu lang == "vi")
   │      • Truyền ngữ cảnh chủ ngữ/coreference ngắn giữa các mệnh đề (sửa lỗi dịch mù từng mảnh của translator.py:471)
   │      • Giữ mapping token/span giữa `vi_span` và `en_span`
   │
   ├─► [Step 3] Lightweight SRL + Open-Vocab Entity/Attribute + Quantifier/State Extractor (CPU)
   │      • Rule/Lexicon SRL pass per-clause (không dừng ở 1 action_main!)
   │      • Phân tách `Entity` (tác nhân) vs `Object` (COCO-80 + open-vocab noun phrases) vs `Location` vs `TemporalExpr`
   │      • Optional plug-in (khi có sẵn & được bật): `PhoNLP` (VI dep), `GLiNER` (CPU open-vocab NER), `Maverick` (EN coref)
   │
   ├─► [Step 4] Rule-Based Coreference + Allen Temporal Graph + Repeated/Negation Binding
   │      • Liên kết đại từ EN (`he/she/it/they/this/that`) & VI (`anh ấy/cô ấy/ông ấy/nó/họ/đó`) với salience stack & ràng buộc số ít/nhiều/người-vật
   │      • Phát hiện `nested` (`while X, Y starts`), `simultaneous` (`concurrent_or_overlap`), `repeated` (`again`, `twice`, lemma trùng giữa mệnh đề không liền kề)
   │      • Cô lập `negation` về đúng mệnh đề/action chứa từ phủ định
   │
   ├─► [Step 5] Complexity/Uncertainty Gate → Optional `Qwen2.5-1.5B` Structured Fallback
   │      • CHỈ gọi LLM khi: câu phức tạp có >1 liên từ lồng nhau / đại từ mơ hồ / câu VI mất liên kết / mâu thuẫn Allen chưa gỡ được
   │      • Đầu ra là **JSON graph compact** được validator kiểm tra grounded spans (`_ground_span`), ID hợp lệ, không bịa OCR/ASR
   │      • Nếu timeout / sai schema / hallucinate span → Graceful Fallback về `Step 4` với cờ `fallback_reason`
   │
   └─► [Step 6] Allen Path Consistency (`O(K^3)`) & Contradiction Checker (Section 3.5)
          • Trả về `QueryRelationGraph Gq` + fallback `EventClause[]` tương thích ngược
```

### 3.5. Phát hiện Mâu thuẫn (Contradiction Detection) & Fallback

1. **Temporal cycle / Allen empty intersection:** Chạy thuật toán path consistency của Allen (1983) trên bảng ràng buộc $R_{ij} \subseteq \mathcal{A}$ kích thước $K \times K$ ($K \le 12 \implies K^3 \le 1.728$ phép toán, `< 0.1 ms` CPU). Nếu tồn tại $R_{ij} = \emptyset$ (ví dụ câu parser tạo `A before B`, `B before C`, `C before A`):
   - Ghi nhận mâu thuẫn vào `Aq.contradictions`.
   - Hạ cấp cạnh `confidence` thấp nhất / `inferred` trong chu trình thành `unknown` (`soft`), **không** crash và **không** áp ràng buộc vô nghiệm vào Track C!
2. **Negation vs Positive contradiction:** Nếu cùng `(Event, Action, Object)` vừa có `negates` vừa có `positive` với `explicit=True`, gắn cờ `polarity_conflict` và hạ về `uncertain`.
3. **Coreference vs Cardinality/Distinctness:** Nếu `person_1` (`male/singular`) bị nối `same_entity` với `they` (plural) hoặc `another man` (`distinct_from`), hủy cạnh `same_entity` và ghi `coref_conflict`.
4. **VI translation loss guard:** So sánh số mệnh đề, số từ phủ định, số literal, số liên từ thời gian trước và sau dịch VI→EN. Nếu lệch (e.g., `Opus-MT` nuốt từ *"rồi"* hoặc *"không"*), khôi phục cạnh `temporal_allen`/`negation` từ bản parse tiếng Việt gốc ở Step 1!

### 3.6. Giải quyết 4 Ca Ngôn ngữ Khó

| Ca khó | Cách VIDENTRA hiện tại xử lý | Cách `Gq` giải quyết |
| :--- | :--- | :--- |
| **Narrative vs Chronological order** (*"She eats after washing her hands"*, *"Trước khi ra ngoài, anh ấy tắt đèn"*) | Đảo tốt cho 1 pattern `after`/`before`, nhưng gãy khi có $\ge 3$ sự kiện xen kẽ hoặc lồng mệnh đề. | Tạo đỉnh `ev_i` theo `surface_order`, gắn cạnh `temporal_allen` có hướng tường minh (`ev_wash before ev_eat`), lưu `narrative_vs_chronological_map`; không phá `source_span`. |
| **Pronouns & Multi-actor** (*"A man talks to a woman. He hands her a cup and she drinks from it."*) | Mất liên kết `He`, `her`, `she`, `it`; `rule_parser` chỉ có `person_1`/`person_main`. | `coreference` edges: `he -> person_man`, `her/she -> person_woman`, `it -> obj_cup`; mỗi mệnh đề giữ `ARG0`/`ARG1`/`ARG2` riêng biệt để Track B/C kiểm tra continuity. |
| **Simultaneous / Nested / Repeated** (*"While cooking, she answers the phone twice and returns to stirring."*) | `relation_to_prev` chỉ cho `simultaneous`, gộp hoặc mất `twice`/`returns`. | `ev_phone_1, ev_phone_2` có cạnh `during -> ev_cook`, `ev_phone_1 before ev_phone_2`, `ev_phone_2 repeat_of ev_phone_1`; `ev_return repeat_of ev_cook` (`soft` nếu chỉ suy diễn). |
| **Vietnamese translation loss** (*"Người đàn ông không mở cửa mà quay lại nhặt túi rồi mới chạy ra"*) | Dịch từng mệnh đề mù ngữ cảnh, `Opus-MT` có thể nuốt *"mà"*, *"rồi mới"*, *"không"*. | Step 1 parse **discourse/negation/temporal/coref trên tiếng Việt gốc** trước khi dịch, gắn `provenance="vi_native_rule"`; bản dịch EN chỉ bổ sung biểu diễn cho encoder thị giác `SigLIP2/PE-Core`. |

---

## 4. Phản biện Trung thực: Khi nào Đồ thị Giàu hơn **GIÚP** vs **HẠI**?

| Kịch bản | Đồ thị `Gq` **GIÚP** | Đồ thị `Gq` **HẠI** |
| :--- | :--- | :--- |
| **Câu ngắn đơn sự kiện (`K=1`)** | Gần như **không** (chỉ trích xuất thêm OCR/ASR/object/negation). | Tăng latency và nguy cơ sinh ràng buộc giả nếu ép gọi LLM/SRL. **Giải pháp:** Bypass `Gq` nặng qua `QueryComplexityGate`. |
| **ActivityNet multi-sentence (`Tune 200q`, `K=3..6`)** | Rule splitter đã đúng `199/200` (`99.5%`) số lượng `K`. `Gq` giúp ở **coreference (`he/she/it`)**, **repeated actions**, **entity continuity**, và phát hiện cặp `simultaneous`/`overlap` thực (`21.1%` cặp GT trên Tune, `31.3%` trên `train_clean`). | Nếu ép cạnh `before` cứng thành **disjoint** (`e_i <= s_j`) sẽ phạt nhầm `31.3%` cặp GT chồng lấn! **Giải pháp:** Dùng `precedes_monotonic` (soft) thay vì hard disjoint cho dấu `.` mặc định. |
| **Câu đơn phức tạp / song ngữ VI–EN (như bộ 320 câu mở rộng)** | Giải quyết đảo trật tự (`after`/`sau khi`), lồng nhau (`while`/`trong khi`), phủ định cục bộ, lặp lại, và mất liên từ do dịch máy. | **Lan truyền lỗi parser (error propagation):** nếu parser gán sai `ARG0`, sai `before↔after`, hoặc sai `distinct_from`, tầng Track C sẽ khóa vào vùng video sai. **Giải pháp:** Mọi cạnh `inferred` phải là `soft` với trọng số có điều chỉnh theo confidence; luôn có ablation đo riêng tác động lỗi parser. |
| **Độ trễ live unseen** | CPU-first regex/discourse + Allen closure chỉ tốn vài ms. | Nếu gọi `Qwen2.5-1.5B` cho mọi câu (`~1.375 ms` đo thực tế), latency tăng gấp `3–4×`. **Giải pháp:** Gate chọn lọc chỉ gọi LLM khi thực sự mơ hồ, và luôn cache theo hash `original_query`. |

---

## 5. Thang Ablation Cụ thể cho Track A

Mọi bước chạy trên **cùng bộ dữ liệu**, **cùng seed**, **cùng retrieval/grounding backend** (ban đầu đo parsing accuracy trên tập synthetic/open-vocab `320q` không chạm GT video, sau đó đo ảnh hưởng E2E trên `Tune 200q` với paired bootstrap `source_group_id`):

| Cấu hình | Mô tả thành phần thêm vào | Metric Parsing (320q / Diagnostic) | Metric E2E (`Tune 200q`) |
| :--- | :--- | :--- | :--- |
| **`A0` — Original** | Toàn bộ `original_query` không tách mệnh đề | Baseline | `VH@1`, `R@5`, `R@20` |
| **`A1` — Existing Decomp** | `split_event_clauses_with_relations` + `translator` hiện tại | `K` acc, relation dir acc, literal keep | `FC@1`, `Strict FC@1`, `PE@0.5` |
| **`A2` — +SRL Roles** | Tách per-clause `ARG0/ARG1/ARG2/Action/Object/Location/Negation` cục bộ | SRL role F1 (trên mini gold diagnostic), negation-scope acc | `ΔFC@1`, `ΔPE@0.5`, latency |
| **`A3` — +Entity & Coref Graph** | Hợp nhất `Entity`, `coreference` (`he/she/it/they/anh ấy/nó`), `distinct_from`, `repeat_of` | Coref accuracy, repeated detection F1 | `ΔFC@1`, actor-swap robustness (`VideoComp`) |
| **`A4` — +Temporal Allen Graph** | Bổ sung `Eq` Allen (13 quan hệ + `precedes_monotonic` + `concurrent_or_overlap` + `unknown`) + path consistency `O(K^3)` | Allen relation acc, cycle catch rate, VI/EN preservation | `ΔFC@1`, `ΔStrict FC@1`, simultaneous/overlap acc |
| **`A5` — Full `Gq` (Hybrid + LLM Gate)** | Thêm optional `Qwen2.5-1.5B` fallback có validator cho ca mơ hồ + contradiction soft downgrade | Toàn bộ chỉ số trên + fallback rate + parser error rate | `ΔFC@1`, `ΔStrict FC@1`, P50/P95 latency |

### Ứng viên Prototype Nhanh cho Wave 2 (TDD)
- **Track A Candidate (`A-PROTO-1`):** `src/videntra/query/relation_graph.py` — module **zero-new-dependency** CPU-first triển khai `QueryRelationGraph v2` (`Vq`, `Eq`, `Aq`), Allen 13-relation table + `O(K^3)` path consistency + contradiction checker, per-clause SRL/negation/repeat rule extractor, context-aware coreference resolver, VI-native pre-translation guard, và `to_legacy_event_clauses()` tương thích ngược. Unit tests nhắm vào: đảo trật tự đa mệnh đề, coreference EN/VI, `while` nested, `twice/again` repeated, phủ định cục bộ, Allen cycle downgrade, và quote shielding.
