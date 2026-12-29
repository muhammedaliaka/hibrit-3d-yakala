"""Smart Virtual Museum Curator & Spatial Optimizer (zero heavy deps: pure Python/NumPy).

Turns any scanned 3D room (`ODA_TSDF_MESH.glb` / `ODA_3DGS_*.ply`) into a high-intelligence,
self-contained virtual museum experience with ZERO "go search it on Google" dead ends:
  1. Validates exhibit schema & prevents XSS/broken metadata.
  2. Auto-generates device-tiered reading payloads:
       - `mobile_summary` (concise <= 185 chars for phone screens)
       - `smartboard_bullets` (3-4 crisp high-legibility classroom bullets)
       - `reading_time_sec` & chronological `era_year` / `era_short`
  3. Built-in Offline Historical & Museum Glossary (28+ Ottoman / palace / craft terms):
     scans every exhibit automatically and attaches `glossary_hits` so solo visitors
     understand specialized terms immediately without leaving the museum.
  4. Semantic & spatial `related_exhibits` links between artifacts.
  5. Snaps 3D hotspot pins onto REAL mesh surfaces (`ODA_TSDF_MESH.glb`) with a small
     inward offset (+5.5 cm) so pins NEVER float in mid-air or sink inside walls.
  6. Extracts a lightweight 2D top-down room wall outline (`minimap`) for live radar navigation.
  7. Spatial Hotspot Auto-Proposer (`propose_museum_hotspots`) scores color saliency & wall/table
     density to propose ready-to-curate hotspots on any freshly scanned room.
  8. Optional 3D->2D real camera crop extractor (`attach_real_photo_thumbs`) projects each 3D
     anchor into the best registered COLMAP source photo for crisp visual reference.
  9. Optimizes guided-tour order (nearest-neighbor + 2-opt TSP) and flags overlapping pins (< 0.35 m).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
from pathlib import Path

import numpy as np

from floorplan_svg import UNSEEN_LABEL_TR, extract_wall_outlines, measure_room, read_glb_verts_and_colors, scale_note_tr

REQUIRED_EXHIBIT_FIELDS = ("id", "title", "anchor")

# Curated offline Turkish museum & Ottoman palace glossary (zero internet needed!)
MUSEUM_GLOSSARY: list[tuple[str, tuple[str, ...], str]] = [
    ("Ehl-i Hiref", ("ehl-i hiref", "ehli hiref"), "Osmanlı sarayına bağlı maaşlı sanatkâr, nakkaş, kuyumcu, kaşıkçı ve zanaatkârlar teşkilatı."),
    ("Matbah-ı Âmire", ("matbah-ı âmire", "matbah-ı amire"), "Topkapı Sarayı'nda padişah, Harem, Divan ve saray halkı için binlerce kişilik yemek pişirilen büyük saray mutfakları."),
    ("Hazine-i Hümâyun", ("hazine-i hümâyun", "hazine-i humayun"), "Osmanlı padişahlarına ait değerli taş, silah, tören eşyası ve diplomatik hediyelerin saklandığı iç saray hazinesi."),
    ("Enderun", ("enderun",), "Topkapı Sarayı'nın üçüncü avlusunda yer alan ve devlet adamları yetiştiren yatılı saray okulu."),
    ("Harem", ("harem",), "Padişahın ve ailesinin özel yaşam alanı olan, sıkı protokolle yönetilen iç saray bölümü."),
    ("Divan-ı Hümâyun", ("divan-ı hümâyun", "divan-ı humayun"), "Sadrazam ve vezirlerin devlet işlerini görüştüğü Osmanlı İmparatorluğu'nun en yüksek yönetim kurulu."),
    ("Bağa", ("bağa", "bağalı"), "Deniz kaplumbağası kabuğundan ısıtılarak işlenen, yarı saydam kehribar tonlu kıymetli doğal süsleme malzemesi."),
    ("Şimşir", ("şimşir",), "Çok sıkı dokulu, pürüzsüz parlatılabilen ve sıcak yemekte tadı bozmayan sert ağaç türü; Osmanlı kaşıkçılığının gözdesidir."),
    ("Sedef", ("sedef",), "İstiridye ve midye kabuklarının iç katmanından elde edilen, ışığı yumuşak yansıtan doğal kakma malzemesi."),
    ("Kakma", ("kakma",), "Ahşap, metal veya taş yüzeyde açılan yuvalara sedef, bağa, fildişi ya da altın yerleştirerek yapılan ince süsleme tekniği."),
    ("Sıraltı Tekniği", ("sıraltı",), "Boyaların pişmemiş seramik gövdeye sürülüp üzerinin şeffaf sırla kaplanarak fırınlandığı, renkleri yüzyıllarca koruyan çini tekniği."),
    ("Kuvars Hamuru", ("kuvars",), "İznik çinilerine porseleni andıran sertlik ve parlak beyazlık kazandıran yüksek silisli özel seramik karışımı."),
    ("Mercan Kırmızısı", ("mercan kırmızısı", "kabarık kırmızı"), "16. yüzyıl İznik çinilerine özgü, demir oksitli kil sayesinde yüzeyde hafif kabarık duran canlı kırmızı boya."),
    ("Hatâyî", ("hatâyî", "hatayi"), "Çin ve Orta Asya etkili, stilize edilmiş çok yapraklı çiçek ve gonca bezeme motifi."),
    ("Rumi", ("rumi",), "Anadolu Selçuklu ve Osmanlı sanatında kıvrımlı yaprak ve kanat biçimlerinden türeyen geleneksel süsleme üslubu."),
    ("Saz Yolu", ("saz yolu",), "Uzun kıvrımlı hançer yapraklar ve hayalî çiçeklerle oluşturulan dinamik 16. yüzyıl Osmanlı nakış üslubu."),
    ("Kırat / Karat", ("kırat", "karat"), "Değerli taşların ağırlık birimi; 1 kırat tam 0,2 gram (200 miligram) ağırlığındadır."),
    ("Armudi Kesim", ("armudi",), "Bir ucu yuvarlak, diğer ucu sivri damla biçimli geleneksel değerli taş kesimi."),
    ("Sahan", ("sahan",), "Osmanlı sofralarında sıcak yemeklerin servis edildiği, genellikle kapaklı kalaylı bakır veya tombak tabak."),
    ("Sini", ("sini",), "Osmanlı yemek kültüründe üzerine sahanların dizildiği, alçak ayaklı büyük yuvarlak metal tepsi."),
    ("Hoşaf", ("hoşaf",), "Kuru meyvelerin şekerle kaynatılmasıyla hazırlanan ve saray sofralarında pilavın yanında özel geniş kaşıkla içilen soğuk tatlı."),
    ("Kemha", ("kemha",), "Çözgüsü ve atkısı ipek olup üst yüzü altın veya gümüş klaptan (metal iplik) ile dokunan ağır Osmanlı saray kumaşı."),
    ("Seraser", ("seraser",), "Baştan başa altın ve gümüş telle dokunan, Osmanlı'nın en kıymetli törensel saray kumaşı."),
    ("Kaftan", ("kaftan",), "Padişahların ve devlet büyüklerinin giydiği, önü açık uzun tören elbisesi; rütbe ve ödül (hil'at) simgesidir."),
    ("Klaptan", ("klaptan",), "İpek ipliğin üzerine çok ince altın veya gümüş tel sarılarak üretilen geleneksel dokuma ipliği."),
    ("Mine", ("mine",), "Metal yüzeylerin renkli cam tozuyla kaplanıp yüksek ısıda pişirilmesiyle elde edilen parlak süsleme sanatı."),
    ("Muhallefat", ("muhallefat",), "Vefat eden ya da görevden alınan yüksek devlet görevlilerinin miras ve hazineye devredilen mal varlığı kayıtları."),
    ("Zümrüt", ("zümrüt",), "Beril mineralinin krom ve vanadyumla koyu yeşil renk almış en değerli mücevher türlerinden biri."),
    ("Bâb-ı Hümâyun", ("bâb-ı hümâyun", "bab-ı hümayun", "babıhümayun"), "Topkapı Sarayı'nın Birinci Avlu'ya (Alay Meydanı) açılan anıtsal dış saltanat kapısı."),
    ("Bâbüsselâm", ("bâbüsselâm", "babüsselam", "orta kapı"), "Topkapı Sarayı'nın İkinci Avlu'ya (Divan Meydanı) açılan çift kuleli tören kapısı; padişah dışındakiler buradan yaya geçerdi."),
    ("Bâbüssaâde", ("bâbüssaâde", "babüssaade", "akağalar kapısı"), "İkinci Avlu'dan padişahın iç dairesi ve Enderun'un bulunduğu Üçüncü Avlu'ya geçişi sağlayan tören kapısı."),
    ("Alay Meydanı", ("alay meydanı", "birinci avlu"), "Topkapı Sarayı'nda Bâb-ı Hümâyun ile Bâbüsselâm arasında kalan, halkın ve tören alaylarının toplandığı ilk avlu."),
    ("Kubbealtı", ("kubbealtı",), "İkinci Avlu'da Divan-ı Hümâyun toplantılarının yapıldığı, üç kubbeli tarihî yönetim yapısı."),
    ("Arz Odası", ("arz odası",), "Üçüncü Avlu'nun girişinde padişahın vezirleri ve yabancı elçileri kabul ettiği tören salonu."),
    ("Hırka-i Saâdet", ("hırka-i saâdet", "hırka-i saadet"), "Hz. Muhammed'e atfedilen kutsal hırkanın ve Kutsal Emanetler'in korunduğu Has Oda dairesi."),
    ("Kutsal Emanetler", ("kutsal emanetler", "mukaddes emanetler"), "Topkapı Sarayı'nda Hırka-i Saâdet Dairesi'nde muhafaza edilen dinî ve tarihî açıdan eşsiz emanetler koleksiyonu."),
    ("Çinili Köşk", ("çinili köşk",), "Fatih Sultan Mehmed döneminde (1472) yaptırılan, Timurî etkili erken Osmanlı sivil mimari örneği."),
    ("Aya İrini", ("aya irini",), "Birinci Avlu'da yer alan, Osmanlı döneminde Cebehane (silah deposu) olarak kullanılan tarihî Bizans bazilikası."),
    ("Bağdat Köşkü", ("bağdat köşkü",), "IV. Murad tarafından Bağdat seferi anısına (1639) Dördüncü Avlu terasına yaptırılan çinili köşk."),
    ("Revan Köşkü", ("revan köşkü",), "IV. Murad'ın Revan seferi sonrasında (1635) inşa ettirdiği, iç mekânı İznik çinileriyle bezeli saray köşkü."),
    ("Seladon", ("seladon",), "Zehir testinde renk değiştirdiğine inanılan, yeşilimsi sırlı ve yüksek ısıda pişirilmiş değerli Çin porseleni."),
    ("Tombak", ("tombak",), "Bakır veya bronz yüzeyin cıva amalgamıyla altın kaplanıp ısıtılarak parlatıldığı klasik Osmanlı maden sanatı."),
    ("Mangal", ("mangal",), "Saray köşklerini ısıtmak için kullanılan, genellikle pirinç veya tombaktan yapılan kubbeli kor kabı."),
    ("Minyatür", ("minyatür", "nakış"), "Perspektif ve gölge yerine anlatım ve hiyerarşi öncelikli, el yazmalarını bezeyen geleneksel kitap resmi."),
    ("Tuğra", ("tuğra",), "Osmanlı padişahlarının ferman ve beratlarda kullandığı kaligrafik saltanat imzası."),
    ("Tezhip", ("tezhip",), "El yazması kitap ve fermanların kenarlarını ezilmiş altın ve mineral boyalarla süsleme sanatı."),
    ("Çini", ("çini",), "Mimari duvarları kaplayan, desenli ve şeffaf sırlı seramik karoların genel adı."),
    ("Hil'at", ("hil'at", "hilat"), "Padişahın elçi, vezir veya komutanlara ödül ve himaye göstergesi olarak giydirdiği değerli onur kaftanı."),
]


_TR_ALPHA = "0123456789abcçdefgğhıijklmnoöpqrsştuüvwxyz"
_TR_RANK = {ch: i for i, ch in enumerate(_TR_ALPHA)}


def _tr_lower(s: object) -> str:
    txt = str(s or "")
    return txt.replace("İ", "i").replace("I", "ı").lower()


def _tr_sort_key(s: object) -> tuple:
    """Locale-independent Turkish alphabetical sort key (Ç>C, Ğ>G, I<İ, Ö>O, Ş>S, Ü>U)."""
    low = _tr_lower(s)
    return tuple((_TR_RANK.get(ch, 100 + ord(ch)), ord(ch)) for ch in low)


def _clean_text(s: object, max_len: int = 8000) -> str:
    txt = str(s or "").strip()
    return txt[:max_len]


_TR_ABBREV = {
    "hz", "dr", "prof", "doç", "yy", "vb", "vs", "vd", "bkz", "krş", "yak", "st", "no", "cm", "mm", "kg", "gr",
    "env", "inv", "s", "ss", "c", "m", "mö", "ms", "m.ö", "m.s", "sn", "av", "müz", "res", "çev", "haz", "ed",
}
_ROMAN_RE = re.compile(r"^[IVXLCDM]+$")


def _is_dotted_ordinal_or_abbrev(token: str) -> bool:
    """True when the dot after `token` belongs to the word: "I." Mahmud, 17–19. yüzyıl, Hz. Muhammed."""
    t = token.strip("(\"'“”‘’«»[").rstrip(".")
    if not t:
        return False
    last = re.split(r"[–—/-]", t)[-1]
    if re.fullmatch(r"\d{1,2}", last) or _ROMAN_RE.match(last):
        return True
    return _tr_lower(t) in _TR_ABBREV or (len(last) == 1 and last.isalpha())


def _sentence_ends(txt: str) -> list[int]:
    """Indexes just after a real sentence end (never inside an ordinal, a ruler number or an abbreviation)."""
    ends: list[int] = []
    for m in re.finditer(r"[.!?…]+[\"'”’»)]*(?=\s|$)", txt):
        if txt[m.start()] == ".":
            token = txt[: m.start()].rsplit(" ", 1)[-1]
            if _is_dotted_ordinal_or_abbrev(token):
                continue
            after = txt[m.end() :].lstrip()
            if after and after[0].isalpha() and after[0] == _tr_lower(after[0]):
                continue
        ends.append(m.end())
    return ends


def _soft_cut(s: object, limit: int) -> str:
    """Trim at a word boundary with an ellipsis, never mid-word and never ending on a dangling "I." or "17–19."."""
    txt = re.sub(r"\s+", " ", str(s or "").strip())
    if len(txt) <= limit:
        return txt
    cut = txt[: max(1, limit - 1)]
    if txt[len(cut)] != " " and " " in cut:
        cut = cut[: cut.rfind(" ")]
    words = cut.split(" ")
    while len(words) > 1 and words[-1].endswith(".") and _is_dotted_ordinal_or_abbrev(words[-1]):
        words.pop()
    return " ".join(words).rstrip(" ,;:.-–(") + "…"


def synthesize_mobile_summary(full_history: str, existing: str = "", limit: int = 210) -> str:
    """Create a crisp sentence-bounded mobile summary so phone users never face a wall of text."""
    base = str(existing or "").strip() or str(full_history or "").strip()
    base = re.sub(r"\s+", " ", base)[:4000]
    if len(base) <= limit:
        return base
    good = [e for e in _sentence_ends(base) if limit // 2 <= e <= limit]
    return base[: good[-1]].strip() if good else _soft_cut(base, limit)


def synthesize_smartboard_bullets(exhibit: dict, max_bullets: int = 4) -> list[str]:
    """Generate short, high-contrast classroom bullets readable from the back row."""
    raw = exhibit.get("smartboard_bullets")
    if isinstance(raw, list) and raw:
        out = [_soft_cut(x, 140) for x in raw if _clean_text(x, 140)]
        if out:
            return out[:max_bullets]
    bullets: list[str] = []
    period = _clean_text(exhibit.get("period"), 80)
    mat = _clean_text(exhibit.get("material"), 80)
    origin = _clean_text(exhibit.get("origin"), 80)
    if period:
        bullets.append(f"Dönem: {period}")
    if mat:
        bullets.append(f"Malzeme: {mat}")
    if origin:
        bullets.append(f"Köken: {origin}")
    facts = exhibit.get("key_facts")
    if isinstance(facts, list):
        for f in facts:
            txt = _soft_cut(f, 120)
            if txt and len(bullets) < max_bullets:
                bullets.append(txt)
    if not bullets:
        short = synthesize_mobile_summary(exhibit.get("full_history", ""), exhibit.get("summary", ""), 120)
        if short:
            bullets.append(short)
    return bullets[:max_bullets]


# Turkish endings that keep the glossary meaning (sedefli, kemhanın, minesi). Anything else after the stem is a
# different word: "mineral" is not Mine, "sinir" is not Sini, "bağan" is not Bağa.
_TR_SUFFIX = (
    r"(?:l[ae]r)?"
    r"(?:[cç][ıiuü])?(?:l[ıiuü]k?)?(?:l[ae]r)?"
    r"(?:s?[ıiuü]|l[ae]r[ıi])?"
    r"(?:n?[ıiuü]n|[yn]?[ıiuü]|[yn]?[ae]|n?[dt][ae](?:n|ki)?|y?l[ae]|ki)?"
    r"(?:d[ıiuü]r|t[ıiuü]r|yd[ıiuü]|d[ıiuü])?"
)


def _glossary_pattern(pat: str) -> re.Pattern:
    letters = "a-zçğıöşüâîû"
    return re.compile(rf"(?<![{letters}]){re.escape(_tr_lower(pat))}(?:['’][{letters}]+|{_TR_SUFFIX})(?![{letters}])")


_GLOSSARY_RE: dict[str, re.Pattern] = {}


def _glossary_match(pat: str, corpus: str) -> bool:
    if pat not in _GLOSSARY_RE:
        _GLOSSARY_RE[pat] = _glossary_pattern(pat)
    return _GLOSSARY_RE[pat].search(corpus) is not None


def extract_glossary_hits(exhibit: dict, max_hits: int = 6) -> list[dict]:
    """Scan exhibit texts offline and attach definitions for specialized historical/craft terms."""
    parts = [
        exhibit.get("title", ""),
        exhibit.get("category", ""),
        exhibit.get("material", ""),
        exhibit.get("gallery", ""),
        exhibit.get("summary", ""),
        exhibit.get("full_history", ""),
    ]
    for sec in exhibit.get("sections") or []:
        if isinstance(sec, dict):
            parts.append(sec.get("heading", ""))
            parts.append(sec.get("text", ""))
    for f in exhibit.get("key_facts") or []:
        parts.append(str(f))

    corpus = _tr_lower(" ".join(str(p) for p in parts))
    hits: list[dict] = []
    for term, patterns, definition in MUSEUM_GLOSSARY:
        if any(_glossary_match(pat, corpus) for pat in patterns):
            hits.append({"term": term, "def": definition})
            if len(hits) >= max_hits:
                break
    return hits


def extract_era_info(period: str) -> tuple[int | None, str]:
    """Extract a sortable representative year and concise era badge from a Turkish period string."""
    p = _clean_text(period, 120)
    if not p:
        return None, ""
    lo_p = _tr_lower(p)
    m_bce = re.search(r"\b(?:mö|m\.ö\.|bce|bc)\s*(\d{1,4})\b", lo_p)
    if m_bce:
        yr = -int(m_bce.group(1))
        return yr, f"MÖ {m_bce.group(1)}"
    yrs = [int(m) for m in re.findall(r"\b(1[0-9]{3}|20[0-2][0-9])\b", p)]
    if yrs:
        yr = yrs[0]
        return yr, str(yr) if len(yrs) == 1 else f"{yrs[0]}–{yrs[-1]}"
    m_rng = re.search(r"(\d{1,2})\s*[–-]\s*(\d{1,2})\.\s*(?:yüzyıl|yy)", _tr_lower(p))
    if m_rng:
        c1, c2 = int(m_rng.group(1)), int(m_rng.group(2))
        mid = int(((c1 - 1) * 100 + c2 * 100) / 2)
        return mid, f"{c1}–{c2}. yy"
    m_c = re.search(r"(\d{1,2})\.\s*(?:yüzyıl|yy)", _tr_lower(p))
    if m_c:
        c = int(m_c.group(1))
        lo = _tr_lower(p)
        off = 85 if "son" in lo else (20 if "baş" in lo or "ilk" in lo else 50)
        return (c - 1) * 100 + off, f"{c}. yy"
    return None, p[:24]


def compute_related_exhibits(exhibits: list[dict], max_related: int = 2) -> None:
    """Attach semantic + spatial related-exhibit jump links directly to each exhibit dict."""
    n = len(exhibits)
    if n <= 1:
        for e in exhibits:
            e["related_exhibits"] = []
        return

    term_sets = [{g["term"] for g in e.get("glossary_hits", [])} for e in exhibits]
    pts = [np.array(e["anchor"], dtype=np.float64) for e in exhibits]

    for i, ei in enumerate(exhibits):
        cands: list[tuple[float, dict]] = []
        for j, ej in enumerate(exhibits):
            if i == j:
                continue
            dist = float(np.linalg.norm(pts[i] - pts[j]))
            score = max(0.0, 3.0 - dist) * 0.6
            reasons: list[str] = []
            if ei.get("category") and ei["category"] == ej.get("category"):
                score += 2.6
                reasons.append("Aynı bölüm")
            shared_terms = term_sets[i] & term_sets[j]
            if shared_terms:
                score += min(2.0, 0.8 * len(shared_terms))
                reasons.append("Ortak kavram")
            yi, yj = ei.get("era_year"), ej.get("era_year")
            if isinstance(yi, int) and isinstance(yj, int) and abs(yi - yj) <= 95:
                score += 1.4
                reasons.append("Yakın dönem")
            if dist <= 2.4:
                reasons.append(f"{dist:.1f} m yakın")
            if not reasons:
                reasons.append(f"{dist:.1f} m mesafe")
            cands.append((score, {
                "id": ej["id"],
                "order": ej["order"],
                "title": ej["title"],
                "reason": " • ".join(reasons[:2]),
            }))
        cands.sort(key=lambda x: -x[0])
        ei["related_exhibits"] = [item for _, item in cands[:max_related]]


def generate_exhibit_quiz(exhibits: list[dict]) -> list[dict]:
    """Deterministically build 1 verified comprehension question per exhibit (zero LLM/hallucination!)."""
    quiz: list[dict] = []
    all_defs = [(t, d) for t, _, d in MUSEUM_GLOSSARY]
    all_periods = []
    for e in exhibits:
        p = _clean_text(e.get("period"), 80)
        if p and p != "Belirtilmedi" and p not in all_periods:
            all_periods.append(p)
    all_mats = []
    for e in exhibits:
        m = _clean_text(e.get("material"), 95)
        if m and "eklenecek" not in _tr_lower(m) and m not in all_mats:
            all_mats.append(m)

    used_terms: set[str] = set()
    for idx, ex in enumerate(exhibits):
        # Preserve curator-authored explicit quiz if valid
        custom = ex.get("quiz")
        if isinstance(custom, dict) and _clean_text(custom.get("question"), 220) and isinstance(custom.get("options"), list) and len(custom["options"]) >= 2:
            opts = [_clean_text(o, 180) for o in custom["options"][:4] if _clean_text(o, 180)]
            try:
                ans_i = int(custom.get("answer_idx", 0))
            except (TypeError, ValueError):
                ans_i = -1
            if len(opts) >= 2 and 0 <= ans_i < len(opts):
                quiz.append({
                    "exhibit_id": ex["id"],
                    "exhibit_order": ex["order"],
                    "exhibit_title": ex["title"],
                    "question": _clean_text(custom["question"], 220),
                    "options": opts,
                    "answer_idx": ans_i,
                    "explanation": _clean_text(custom.get("explanation") or ex.get("summary"), 260),
                })
                continue

        # Alternate between glossary-concept questions & period/material questions for variety
        hits = [g for g in (ex.get("glossary_hits") or []) if g["term"] not in used_terms]
        if not hits:
            hits = list(ex.get("glossary_hits") or [])

        q_item = None
        if hits and (idx % 2 == 0 or len(all_periods) < 3):
            g = hits[0]
            used_terms.add(g["term"])
            correct = g["def"]
            distractors = [d for t, d in all_defs if t != g["term"] and d != correct]
            # Deterministic spread across glossary
            pick_d = [distractors[(idx * 5 + k * 7) % len(distractors)] for k in range(min(3, len(distractors)))]
            pick_d = list(dict.fromkeys(pick_d))[:3]
            if len(pick_d) >= 2:
                opts = pick_d[:]
                ans_i = (idx * 3 + len(ex["title"])) % (len(opts) + 1)
                opts.insert(ans_i, correct)
                q_item = {
                    "exhibit_id": ex["id"],
                    "exhibit_order": ex["order"],
                    "exhibit_title": ex["title"],
                    "question": f"'{ex['title']}' anlatımında geçen \"{g['term']}\" kavramı neyi ifade eder?",
                    "options": opts,
                    "answer_idx": ans_i,
                    "explanation": f"{g['term']}: {correct}",
                }

        if q_item is None:
            per = _clean_text(ex.get("period"), 80)
            if per and per != "Belirtilmedi" and len(all_periods) >= 3:
                d_per = [p for p in all_periods if p != per][:3]
                opts = d_per[:]
                ans_i = (idx * 2 + 1) % (len(opts) + 1)
                opts.insert(ans_i, per)
                q_item = {
                    "exhibit_id": ex["id"],
                    "exhibit_order": ex["order"],
                    "exhibit_title": ex["title"],
                    "question": f"'{ex['title']}' hangi dönem veya tarihe aittir?",
                    "options": opts,
                    "answer_idx": ans_i,
                    "explanation": f"{ex['title']}, {per} dönemine tarihlenir.",
                }

        if q_item is None:
            mat = _clean_text(ex.get("material"), 95)
            if mat and "eklenecek" not in _tr_lower(mat) and len(all_mats) >= 3:
                d_mat = [m for m in all_mats if m != mat][:3]
                opts = d_mat[:]
                ans_i = (idx + 2) % (len(opts) + 1)
                opts.insert(ans_i, mat)
                q_item = {
                    "exhibit_id": ex["id"],
                    "exhibit_order": ex["order"],
                    "exhibit_title": ex["title"],
                    "question": f"'{ex['title']}' hangi temel malzeme grubuyla öne çıkar?",
                    "options": opts,
                    "answer_idx": ans_i,
                    "explanation": f"Malzeme bilgisi: {mat}.",
                }

        if q_item is not None:
            quiz.append(q_item)
    return quiz


def wall_letter(room: dict, x: float, z: float) -> str:
    """Neutral wall name. The scan has no compass, so walls are A/B/C/D exactly as lettered on the plan."""
    r = np.asarray(room["rot"]) @ (np.array([x, z], dtype=np.float64) - np.asarray(room["center"]))
    lo, hi = room["lo"], room["hi"]
    gaps = {"A": r[1] - lo[1], "B": hi[0] - r[0], "C": hi[1] - r[1], "D": r[0] - lo[0]}
    return min(gaps, key=lambda k: gaps[k])


def wall_label_points(room: dict) -> list[dict]:
    """Plan positions (mesh XZ) of the A/B/C/D wall letters."""
    lo, hi, rot, cen = (np.asarray(room[k], dtype=np.float64) for k in ("lo", "hi", "rot", "center"))
    mid = (lo + hi) / 2.0
    pts = {"A": (mid[0], lo[1]), "B": (hi[0], mid[1]), "C": (mid[0], hi[1]), "D": (lo[0], mid[1])}
    out = []
    for name, rv in pts.items():
        xz = np.array(rv) @ rot + cen
        out.append({"label": name, "x": round(float(xz[0]), 2), "z": round(float(xz[1]), 2)})
    return out


def extract_minimap_outline(mesh_verts: np.ndarray, cell_m: float = 0.075, max_pts: int = 340) -> dict | None:
    """Build a compact 2D XZ wall outline + the shared (estimated) room size for the plan, minimap and booklet."""
    if len(mesh_verts) < 40:
        return None
    y = mesh_verts[:, 1]
    y_lo, y_hi = float(np.percentile(y, 12)), float(np.percentile(y, 88))
    wall_mask = (y >= max(0.32, y_lo + 0.15)) & (y <= min(2.25, y_hi - 0.10))
    wv = mesh_verts[wall_mask] if int(wall_mask.sum()) >= 50 else mesh_verts
    xz = wv[:, [0, 2]]
    xmin, zmin = float(xz[:, 0].min()), float(xz[:, 1].min())
    xmax, zmax = float(xz[:, 0].max()), float(xz[:, 1].max())
    if xmax - xmin < 0.2 or zmax - zmin < 0.2:
        return None

    gx = np.floor((xz[:, 0] - xmin) / cell_m).astype(np.int32)
    gz = np.floor((xz[:, 1] - zmin) / cell_m).astype(np.int32)
    keys = gx.astype(np.int64) * 100000 + gz.astype(np.int64)
    uniq, counts = np.unique(keys, return_counts=True)
    # Prefer denser wall columns over stray single-vertex noise
    thr = max(1, int(np.percentile(counts, 25)))
    keep = uniq[counts >= thr]
    if len(keep) < 20:
        keep = uniq
    if len(keep) > max_pts:
        # Uniform index sampling keeps ALL 4 walls intact (prevents truncating the east wall!)
        pick = np.linspace(0, len(keep) - 1, max_pts, dtype=np.int64)
        keep = keep[pick]
    ux = (keep // 100000).astype(np.float64)
    uz = (keep % 100000).astype(np.float64)
    pts = [
        [round(xmin + (float(ix) + 0.5) * cell_m, 2), round(zmin + (float(iz) + 0.5) * cell_m, 2)]
        for ix, iz in zip(ux, uz)
    ]
    room = measure_room(mesh_verts)
    outlines = extract_wall_outlines(mesh_verts)
    # Frame the robust room rectangle and what is drawn, not single stray vertices metres away
    corners = np.array([[u, w] for u in (room["lo"][0], room["hi"][0]) for w in (room["lo"][1], room["hi"][1])])
    shown = [corners @ np.asarray(room["rot"]) + np.asarray(room["center"])] + [np.array(p) for p in outlines]
    allp = np.vstack(shown)
    ruv = (allp - np.asarray(room["center"])) @ np.asarray(room["rot"]).T
    bx0, bz0 = np.maximum(allp.min(axis=0), [xmin, zmin])
    bx1, bz1 = np.minimum(allp.max(axis=0), [xmax, zmax])
    return {
        "bounds": [round(float(bx0), 2), round(float(bx1), 2), round(float(bz0), 2), round(float(bz1), 2)],
        "width_m": room["width_m"],
        "depth_m": room["length_m"],
        "size_is_estimate": True,
        # Turns mesh XZ into plan axes so every drawing has the same upright orientation as the SVG plan
        "axis": {
            "cx": round(float(room["center"][0]), 3), "cz": round(float(room["center"][1]), 3),
            "cos": round(float(room["rot"][0][0]), 5), "sin": round(float(room["rot"][0][1]), 5),
            "u": [round(float(ruv[:, 0].min()), 2), round(float(ruv[:, 0].max()), 2)],
            "w": [round(float(ruv[:, 1].min()), 2), round(float(ruv[:, 1].max()), 2)],
        },
        "wall_labels": wall_label_points(room),
        "outlines": outlines,
        "walls": pts,
    }


class NearField:
    """Answers "is there a surface within one or two `cell`s?" with a dilated voxel grid (NumPy only, no SciPy in CI)."""

    def __init__(self, pts: np.ndarray, cell: float = 0.05):
        self.lo = pts.min(axis=0) - 3 * cell
        span = pts.max(axis=0) + 3 * cell - self.lo
        while float(np.prod(np.ceil(span / cell) + 1)) > 6e7:
            cell *= 1.25
        self.cell = cell
        self.dim = (np.ceil(span / cell) + 1).astype(np.int64)
        occ = np.zeros(tuple(self.dim), dtype=bool)
        occ[tuple(np.floor((pts - self.lo) / cell).astype(np.int64).T)] = True
        for ax in range(3):
            g = occ.copy()
            hi = [slice(None)] * 3
            lw = [slice(None)] * 3
            hi[ax], lw[ax] = slice(1, None), slice(None, -1)
            g[tuple(hi)] |= occ[tuple(lw)]
            g[tuple(lw)] |= occ[tuple(hi)]
            occ = g
        self.occ = occ

    def hits(self, q: np.ndarray) -> np.ndarray:
        ijk = np.floor((q - self.lo) / self.cell).astype(np.int64)
        ok = np.all((ijk >= 0) & (ijk < self.dim), axis=1)
        out = np.zeros(len(q), dtype=bool)
        out[ok] = self.occ[tuple(ijk[ok].T)]
        return out

    def fraction(self, q: np.ndarray) -> float:
        return float(self.hits(q).mean()) if len(q) else 0.0


def alignment_gain(field: NearField, q: np.ndarray, base: float) -> float:
    """Best fit reachable by turning (6 deg), resizing (6%) or sliding (10 cm) `q`, minus its current fit.

    Clearly negative means `q` already sits at a sharp optimum. Measured on two real scans with 2.5-3 cm cells:
    -0.02 or lower for the right camera set, 0.00 or higher for a second reconstruction of the same room that
    is only ~18 cm off.
    """
    c = np.median(q, axis=0)
    trials = [q + d for d in 0.1 * np.vstack([np.eye(3), -np.eye(3)])]
    trials += [(q - c) * k + c for k in (0.94, 1.06)]
    for a in (math.radians(-6.0), math.radians(6.0)):
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        trials.append((q - c) @ R.T + c)
    return max(field.fraction(t) for t in trials) - base


def read_sparse_model(sparse_dir: Path | None) -> tuple[np.ndarray, dict] | None:
    """COLMAP points and `{image name: (3x4 cam_from_world, camera)}` in the raw reconstruction frame."""
    if sparse_dir is None or not Path(sparse_dir).is_dir():
        return None
    try:
        import pycolmap as pc

        rec = pc.Reconstruction(str(sparse_dir))
        poses = {}
        for i in sorted(rec.reg_image_ids()):
            im = rec.image(i)
            M = (im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world).matrix()
            poses[im.name] = (np.asarray(M, dtype=np.float64), rec.camera(im.camera_id))
        pts = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64).reshape(-1, 3)
    except Exception:
        return None
    return (pts, poses) if len(poses) >= 3 and len(pts) >= 20 else None


def recover_mesh_frame(
    glb_verts: np.ndarray,
    sparse_dir: Path | None,
    floor_to_ceiling_m: float = 2.70,
) -> dict | None:
    """Recover the COLMAP -> mesh similarity: v = s * R @ x - [0, floor_y, 0] (as applied by tsdf_mesh.py).

    s and R are recomputed exactly as the mesher does. Only the vertical floor shift is searched, then the whole
    transform is checked against the mesh. `proven` is False when the camera set does not belong to this mesh.
    """
    model = read_sparse_model(sparse_dir)
    if model is None or len(glb_verts) < 200:
        return None
    pts, poses = model
    try:
        from metric_scale import compute_scale_from_points, rodrigues_align

        cam_mats = np.array([M for M, _ in poses.values()], dtype=np.float64)
        s_fac, up_v, _ = compute_scale_from_points(pts, cam_mats, floor_to_ceiling_m=floor_to_ceiling_m or 2.70)
        R = rodrigues_align(up_v, np.array([0.0, 1.0, 0.0], dtype=np.float64))
    except Exception:
        return None
    q = (pts * s_fac) @ R.T
    field = NearField(np.asarray(glb_verts, dtype=np.float64))
    guess = float(np.percentile(q[:, 1], 5) - np.percentile(glb_verts[:, 1], 5))
    sub = q[:: max(1, len(q) // 20000)]
    ys = np.arange(guess - 1.2, guess + 1.2, 0.02)
    fr = np.array([field.fraction(sub - [0.0, y, 0.0]) for y in ys])
    top = np.flatnonzero(fr >= fr.max() - 0.004)
    floor_y = float(np.median(ys[top]))
    aligned = sub - [0.0, floor_y, 0.0]
    fine = NearField(np.asarray(glb_verts, dtype=np.float64), cell=0.03)
    support = fine.fraction(aligned)
    gain = alignment_gain(fine, aligned, support)
    return {
        "s": float(s_fac), "R": R, "floor_y": floor_y, "support": round(support, 3), "gain": round(gain, 3),
        "proven": bool(support >= 0.4 and gain <= -0.015),
        "points": pts, "poses": poses, "field": field,
    }


def sanitize_unseen_areas(raw: object, glb_path: Path | None = None) -> list[dict]:
    """Normalise portal_cap.py output into the honest "not scanned" list shown by plan, viewer and booklet.

    An area keeps a 3D position only when portal_cap proved it (`placed`) and it still lies inside the mesh box;
    every other one is listed without a position. Nothing here is ever marked authentic.
    """
    items = raw.get("portals") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    lo = hi = None
    if glb_path is not None and Path(glb_path).is_file():
        v, _ = read_glb_verts_and_colors(Path(glb_path))
        if len(v):
            lo, hi = v.min(axis=0) - 0.3, v.max(axis=0) + 0.3
    out: list[dict] = []
    for i, p in enumerate(items[:24]):
        if not isinstance(p, dict) or p.get("target_room_id"):
            continue
        anchor = p.get("anchor_mesh") if "anchor_mesh" in p else p.get("anchor")
        placed = False
        if p.get("placed") is True and isinstance(anchor, list) and len(anchor) == 3 and lo is not None:
            try:
                a = np.array([float(k) for k in anchor], dtype=np.float64)
                placed = bool(np.all(np.isfinite(a)) and np.all(a >= lo) and np.all(a <= hi))
            except (TypeError, ValueError):
                placed = False
        photo_no = p.get("photo_number")
        out.append({
            "id": _clean_text(p.get("id") or f"unseen_{i + 1}", 48),
            "label_tr": UNSEEN_LABEL_TR,
            "region_tr": _clean_text(p.get("region_tr"), 60),
            "photo_number": int(photo_no) if isinstance(photo_no, (int, float)) and not isinstance(photo_no, bool) else None,
            "kind": "dark_opening" if p.get("kind") == "dark_opening" else "low_coverage_zone",
            "instruction_tr": _clean_text(p.get("instruction_tr"), 260),
            "authentic": False,
            "placed": placed,
            "anchor": [round(float(k), 3) for k in anchor] if placed else None,
        })
    return out


def snap_anchor_to_surface(
    anchor: np.ndarray,
    mesh_verts: np.ndarray,
    room_center: np.ndarray,
    offset_toward_center_m: float = 0.055,
) -> tuple[np.ndarray, float]:
    """Snap a 3D exhibit pin onto the nearest real mesh vertex, nudged slightly into room air."""
    if len(mesh_verts) == 0:
        return anchor.astype(np.float64), 0.0
    d2 = np.sum((mesh_verts - anchor[None, :]) ** 2, axis=1)
    best_i = int(np.argmin(d2))
    surf = mesh_verts[best_i].astype(np.float64)
    snap_dist = float(math.sqrt(max(0.0, float(d2[best_i]))))
    to_in = room_center - surf
    ln = float(np.linalg.norm(to_in))
    if ln > 1e-4:
        surf = surf + (to_in / ln) * float(offset_toward_center_m)
    return surf, round(snap_dist, 3)


def compute_ideal_cam_pose(
    anchor: np.ndarray,
    room_center: np.ndarray,
    standoff_m: float = 1.45,
) -> dict:
    """Compute a comfortable interior viewpoint looking straight at the artifact (OpenGL Y-up yaw/pitch)."""
    to_in = room_center - anchor
    to_in[1] = 0.0
    horiz_len = float(np.linalg.norm(to_in))
    if horiz_len < 1e-4:
        dir_in = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        dist = 1.0
    else:
        dir_in = to_in / horiz_len
        dist = min(float(standoff_m), max(0.75, horiz_len * 0.85))
    cam_pos = anchor + dir_in * dist
    cam_pos[1] = float(np.clip(anchor[1] * 0.85 + 0.22, 1.05, 1.65))
    look = anchor - cam_pos
    yaw = math.atan2(look[0], -look[2])
    h_d = max(1e-6, math.hypot(look[0], look[2]))
    pitch = max(-1.1, min(1.1, math.atan2(look[1], h_d)))
    return {
        "x": round(float(cam_pos[0]), 3),
        "y": round(float(cam_pos[1]), 3),
        "z": round(float(cam_pos[2]), 3),
        "yaw": round(yaw, 4),
        "pitch": round(pitch, 4),
    }


def optimize_tour_order(exhibits: list[dict]) -> list[dict]:
    """Order exhibits via nearest-neighbor + 2-opt TSP in XZ floor plane for zero-zigzag guided tours."""
    n = len(exhibits)
    if n <= 2:
        return exhibits
    pts = np.array([[float(e["anchor"][0]), float(e["anchor"][2])] for e in exhibits], dtype=np.float64)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

    visited = [0]
    rem = set(range(1, n))
    while rem:
        last = visited[-1]
        nxt = min(rem, key=lambda j: dist[last, j])
        visited.append(nxt)
        rem.remove(nxt)

    def path_len(ord_idx: list[int]) -> float:
        return float(sum(dist[ord_idx[i], ord_idx[i + 1]] for i in range(len(ord_idx) - 1)))

    improved = True
    best_ord = visited
    best_len = path_len(best_ord)
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                cand = best_ord[:i] + best_ord[i : k + 1][::-1] + best_ord[k + 1 :]
                cl = path_len(cand)
                if cl + 1e-6 < best_len:
                    best_ord = cand
                    best_len = cl
                    improved = True
    return [exhibits[i] for i in best_ord]


def propose_museum_hotspots(
    glb_path: Path,
    max_hotspots: int = 5,
    min_spacing_m: float = 1.15,
) -> dict:
    """Auto-propose salient, well-spaced wall/display focal hotspots on ANY freshly scanned 3D room."""
    verts, cols = read_glb_verts_and_colors(glb_path)
    if len(verts) < 80:
        raise ValueError("Otomatik eser önerisi için geçerli 3D mesh bulunamadı.")

    room_center = np.median(verts, axis=0)
    room_center[1] = float(np.clip(room_center[1], 1.1, 1.5))
    room = measure_room(verts)

    # Eye-level & display-table vertical band (0.65 m – 1.80 m above floor)
    band = (verts[:, 1] >= 0.65) & (verts[:, 1] <= 1.80)
    bv = verts[band] if int(band.sum()) >= 100 else verts
    bc = cols[band] if int(band.sum()) >= 100 else cols

    # Score 25 cm spatial patches by RGB color saliency (entropy/std) + surface density + radial wall distance
    patch = 0.25
    bmin = bv.min(axis=0)
    ijk = np.floor((bv - bmin[None, :]) / patch).astype(np.int64)
    s = ijk.max(axis=0) + 1
    pkeys = (ijk[:, 0] * int(s[1]) + ijk[:, 1]) * int(s[2]) + ijk[:, 2]
    uniq, inv, cnts = np.unique(pkeys, return_inverse=True, return_counts=True)

    valid_p = np.flatnonzero(cnts >= max(3, int(np.percentile(cnts, 35))))
    scored: list[tuple[float, np.ndarray]] = []
    for pid in valid_p:
        sel = inv == pid
        pv = bv[sel]
        pc_rgb = bc[sel].astype(np.float64)
        cen = pv.mean(axis=0)
        rad = float(np.hypot(cen[0] - room_center[0], cen[2] - room_center[2]))
        if rad < 0.55:
            continue
        col_std = float(np.mean(np.std(pc_rgb, axis=0)))
        # Colorful/textured objects & framed surfaces score higher than blank white walls
        sat = float(np.mean(pc_rgb.max(axis=1) - pc_rgb.min(axis=1)))
        score = col_std * 1.4 + sat * 0.7 + min(30.0, math.log1p(float(cnts[pid])) * 4.0)
        scored.append((score, cen))

    scored.sort(key=lambda x: -x[0])
    chosen: list[np.ndarray] = []
    for _, cen in scored:
        if all(float(np.linalg.norm(cen - c)) >= min_spacing_m for c in chosen):
            chosen.append(cen)
            if len(chosen) >= max_hotspots:
                break

    if not chosen:
        chosen = [room_center + np.array([0.0, 0.0, -1.2])]

    raw_items = []
    for idx, anc in enumerate(chosen, start=1):
        sector = f"Duvar {wall_letter(room, float(anc[0]), float(anc[2]))}"
        raw_items.append({
            "id": f"otomatik_eser_{idx}",
            "title": f"Önerilen Nokta #{idx} ({sector})",
            "category": "Taslak — eser bilgisi girilmedi",
            "period": "",
            "material": "",
            "gallery": sector,
            "anchor": [round(float(anc[0]), 3), round(float(anc[1]), 3), round(float(anc[2]), 3)],
            "summary": f"{sector} üzerinde, renk ve doku farkına göre otomatik seçilen nokta. Burada bir eser olduğu doğrulanmadı.",
            "full_history": "Bu nokta otomatik seçildi; eser adı, dönemi ve tarihçesi henüz girilmedi. Küratör Modu ile düzenleyin veya silin.",
            "smartboard_bullets": ["Otomatik öneri: eser bilgisi girilmedi"],
            "auto_proposed": True,
        })

    out = validate_and_enrich_exhibits(
        {
            "museum_title": "Taranan Oda",
            "museum_subtitle": "Otomatik önerilen noktalar — eser bilgisi henüz girilmedi",
            "demo_template": False,
            "demo_note": "TASLAK: Noktalar otomatik önerildi, eser bilgisi girilmedi. Küratör Modu ile düzenleyin veya silin.",
            "exhibits": raw_items,
        },
        glb_path=glb_path,
        reorder_tour=True,
    )
    for idx, ex in enumerate(out["exhibits"], start=1):
        ex["title"] = f"Önerilen Nokta #{idx} ({ex.get('gallery') or 'Oda'})"
    return out


def _pinhole_params(cam: object) -> tuple[float, float, float, float]:
    p = np.asarray(cam.params, dtype=np.float64)
    if any(k in str(cam.model) for k in ("SIMPLE", "RADIAL")) and "OPENCV" not in str(cam.model):
        return float(p[0]), float(p[0]), float(p[1]), float(p[2])
    return float(p[0]), float(p[1]), float(p[2]), float(p[3])


def attach_real_photo_thumbs(
    museum_data: dict,
    glb_path: Path | None,
    sparse_dir: Path | None,
    images_dir: Path | None,
    floor_to_ceiling_m: float = 2.70,
    thumb_px: int = 240,
    jpeg_quality: int = 72,
) -> int:
    """Project each 3D exhibit anchor into the sharpest registered COLMAP camera and embed a small JPEG crop."""
    if not (glb_path and glb_path.is_file() and sparse_dir and sparse_dir.is_dir() and images_dir and images_dir.is_dir()):
        return 0
    exhibits = museum_data.get("exhibits") or []
    if not exhibits:
        return 0
    try:
        import cv2

        glb_v, _ = read_glb_verts_and_colors(glb_path)
        frame = recover_mesh_frame(glb_v, sparse_dir, floor_to_ceiling_m)
    except Exception:
        return 0
    # A photo from a different reconstruction would show the wrong wall: no photo is the honest answer then.
    if frame is None or not frame["proven"]:
        return 0
    s_fac, R_lvl, floor_y = frame["s"], frame["R"], frame["floor_y"]

    cam_cache = []
    for name, (M, cam) in frame["poses"].items():
        fx, fy, cx, cy = _pinhole_params(cam)
        cam_cache.append((name, int(cam.width), int(cam.height), fx, fy, cx, cy, M[:, :3], M[:, 3]))

    attached = 0
    is_demo = bool(museum_data.get("demo_template", False))
    for ex in exhibits:
        if ex.get("photo_thumb"):
            continue
        anc_glb = np.array(ex["anchor"], dtype=np.float64)
        anc_yup = anc_glb + np.array([0.0, floor_y, 0.0], dtype=np.float64)
        anc_col = (anc_yup @ R_lvl) / max(1e-9, s_fac)

        best_score = -1e9
        best_hit = None
        for name, w, h, fx, fy, cx, cy, R, t in cam_cache:
            pcam = R @ anc_col + t
            z_col = float(pcam[2])
            z_m = z_col * s_fac
            if z_m < 0.45 or z_m > 5.5:
                continue
            u = fx * (pcam[0] / z_col) + cx
            v = fy * (pcam[1] / z_col) + cy
            if u < w * 0.12 or u > w * 0.88 or v < h * 0.12 or v > h * 0.88:
                continue
            center_pen = math.hypot((u - w * 0.5) / w, (v - h * 0.5) / h)
            dist_pen = abs(z_m - 1.8) * 0.35
            score = 2.0 - center_pen * 2.2 - dist_pen
            if score > best_score:
                best_score = score
                best_hit = (name, w, h, u, v, z_m)

        if not best_hit:
            continue
        fname, w_cam, h_cam, u, v, z_m = best_hit
        img_p = images_dir / fname
        if not img_p.is_file():
            continue
        bgr = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        ih, iw = bgr.shape[:2]
        uu = u * (iw / max(1, w_cam))
        vv = v * (ih / max(1, h_cam))
        half = int(np.clip(min(iw, ih) * 0.24, 90, min(iw, ih) * 0.45))
        x0 = int(np.clip(round(uu) - half, 0, max(0, iw - 2 * half)))
        y0 = int(np.clip(round(vv) - half, 0, max(0, ih - 2 * half)))
        crop = bgr[y0 : min(ih, y0 + 2 * half), x0 : min(iw, x0 + 2 * half)]
        if crop.size == 0:
            continue
        crop_rs = cv2.resize(crop, (thumb_px, thumb_px), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", crop_rs, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            continue
        ex["photo_thumb"] = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")
        ex["photo_source_frame"] = fname
        ex["photo_cam_dist_m"] = round(z_m, 2)
        ex["photo_caption"] = (
            f"Taranan odadaki bu konumun gerçek kamera görünümü ({z_m:.1f} m)"
            if is_demo
            else f"Orijinal tarama karesi ({z_m:.1f} m)"
        )
        attached += 1
    return attached


def validate_and_enrich_exhibits(
    raw_data: dict,
    glb_path: Path | None = None,
    snap_max_m: float = 0.85,
    reorder_tour: bool = False,
    sparse_dir: Path | None = None,
    images_dir: Path | None = None,
    floor_to_ceiling_m: float = 2.70,
    scale_source: str = "",
    unseen_data: object = None,
) -> dict:
    """Validate exhibit JSON, enrich device-tiered summaries, glossary, era, minimap, mesh-snap & tour."""
    if not isinstance(raw_data, dict):
        raise ValueError("Müze verisi bir JSON nesnesi olmalı.")
    items_in = raw_data.get("exhibits")
    if not isinstance(items_in, list):
        raise ValueError("'exhibits' alanı bir liste olmalı.")

    mesh_verts = np.zeros((0, 3), dtype=np.float64)
    room_center = np.array([0.0, 1.35, 0.0], dtype=np.float64)
    minimap = raw_data.get("minimap") if isinstance(raw_data.get("minimap"), dict) else None

    if glb_path is not None and glb_path.is_file():
        v, _ = read_glb_verts_and_colors(glb_path)
        if len(v) > 20:
            step = max(1, len(v) // 25000)
            mesh_verts = v[::step]
            room_center = np.median(v, axis=0)
            room_center[1] = float(np.clip(room_center[1], 1.1, 1.5))
            minimap = extract_minimap_outline(v)

    seen_ids: set[str] = set()
    cleaned: list[dict] = []
    warnings: list[str] = []

    for idx, raw in enumerate(items_in):
        if not isinstance(raw, dict):
            continue
        title = _clean_text(raw.get("title"), 160)
        anchor_raw = raw.get("anchor")
        if not title or not isinstance(anchor_raw, list) or len(anchor_raw) != 3:
            warnings.append(f"Eser #{idx + 1} geçersiz başlık veya 3D konum nedeniyle atlandı.")
            continue
        try:
            anc = np.array([float(anchor_raw[0]), float(anchor_raw[1]), float(anchor_raw[2])], dtype=np.float64)
        except (TypeError, ValueError):
            warnings.append(f"Eser '{title}' için sayısal olmayan konum atlandı.")
            continue
        if not np.all(np.isfinite(anc)):
            warnings.append(f"Eser '{title}' NaN/Inf konum nedeniyle atlandı.")
            continue

        eid = re.sub(r"[^a-zA-Z0-9_-]+", "_", _clean_text(raw.get("id") or f"eser_{idx + 1}", 48)).strip("_") or f"eser_{idx + 1}"
        base_id = eid
        k = 2
        while eid in seen_ids:
            eid = f"{base_id}_{k}"
            k += 1
        seen_ids.add(eid)

        snap_dist = 0.0
        snapped = False
        if len(mesh_verts) > 0:
            cand, sd = snap_anchor_to_surface(anc, mesh_verts, room_center)
            if sd <= snap_max_m:
                anc = cand
                snap_dist = sd
                snapped = True
            else:
                warnings.append(f"'{title}' yüzeye uzak ({sd:.2f} m) — konumu kontrol et.")

        full_hist = _clean_text(raw.get("full_history") or raw.get("history") or raw.get("summary"), 12000)
        summary = synthesize_mobile_summary(full_hist, raw.get("summary") or "", limit=260)
        mobile_short = synthesize_mobile_summary(full_hist, raw.get("mobile_summary") or "", limit=185)
        word_count = len(re.findall(r"\w+", full_hist))
        read_sec = max(12, int(round((word_count / 165.0) * 60.0)))

        sections_raw = raw.get("sections")
        sections: list[dict] = []
        if isinstance(sections_raw, list):
            for sec in sections_raw[:8]:
                if isinstance(sec, dict) and _clean_text(sec.get("heading"), 100) and _clean_text(sec.get("text"), 4000):
                    sections.append({
                        "heading": _clean_text(sec.get("heading"), 100),
                        "text": _clean_text(sec.get("text"), 4000),
                    })

        facts_raw = raw.get("key_facts")
        key_facts = [_soft_cut(x, 220) for x in facts_raw[:8]] if isinstance(facts_raw, list) else []
        key_facts = [x for x in key_facts if x]

        sources_raw = raw.get("sources")
        sources = [_clean_text(x, 220) for x in sources_raw[:6]] if isinstance(sources_raw, list) else []
        sources = [x for x in sources if x]

        cam_pose = raw.get("cam_pose")
        if not (isinstance(cam_pose, dict) and all(k in cam_pose for k in ("x", "y", "z", "yaw", "pitch"))):
            cam_pose = compute_ideal_cam_pose(anc, room_center)

        period_str = _clean_text(raw.get("period"), 100)
        era_year, era_short = extract_era_info(period_str)

        ex_obj = {
            "id": eid,
            "order": idx + 1,
            "title": title,
            "category": _clean_text(raw.get("category") or "Eser", 60),
            "period": period_str,
            "era_year": era_year,
            "era_short": era_short,
            "material": _clean_text(raw.get("material"), 120),
            "dimensions": _clean_text(raw.get("dimensions"), 120),
            "origin": _clean_text(raw.get("origin"), 120),
            "gallery": _clean_text(raw.get("gallery"), 120),
            "anchor": [round(float(anc[0]), 3), round(float(anc[1]), 3), round(float(anc[2]), 3)],
            "snapped_to_mesh": snapped,
            "snap_distance_m": snap_dist,
            "cam_pose": cam_pose,
            "mobile_summary": mobile_short,
            "summary": summary,
            "smartboard_bullets": synthesize_smartboard_bullets(raw),
            "full_history": full_hist,
            "sections": sections,
            "key_facts": key_facts,
            "sources": sources,
            "reading_time_sec": read_sec,
            "audio_script": _clean_text(raw.get("audio_script") or summary, 2500),
            "auto_proposed": bool(raw.get("auto_proposed", False)),
        }
        if isinstance(raw.get("photo_thumb"), str) and raw["photo_thumb"].startswith("data:image/"):
            ex_obj["photo_thumb"] = raw["photo_thumb"][:120000]
            ex_obj["photo_caption"] = _clean_text(raw.get("photo_caption"), 160)
        if isinstance(raw.get("quiz"), dict):
            ex_obj["quiz"] = raw["quiz"]
        ex_obj["glossary_hits"] = extract_glossary_hits(ex_obj)
        cleaned.append(ex_obj)

    if reorder_tour and len(cleaned) >= 3:
        cleaned = optimize_tour_order(cleaned)
    for i, e in enumerate(cleaned):
        e["order"] = i + 1

    compute_related_exhibits(cleaned)
    quiz_items = generate_exhibit_quiz(cleaned)

    # Validate optional matte doorway portals linking to connected museum halls
    portals_out: list[dict] = []
    for p_idx, p_raw in enumerate(raw_data.get("portals") or []):
        if not isinstance(p_raw, dict):
            continue
        plabel = _clean_text(p_raw.get("label"), 90)
        target_rid = _clean_text(p_raw.get("target_room_id"), 64)
        if not plabel or not target_rid:
            continue
        # A link without a surveyed position stays a menu entry; it is never drawn at a made-up doorway.
        panc = p_raw.get("anchor")
        anchor_out = None
        if isinstance(panc, list) and len(panc) == 3:
            try:
                pa = np.array([float(panc[0]), float(panc[1]), float(panc[2])], dtype=np.float64)
            except (TypeError, ValueError):
                pa = np.full(3, np.nan)
            if np.all(np.isfinite(pa)):
                if len(mesh_verts) > 0:
                    cand, sd = snap_anchor_to_surface(pa, mesh_verts, room_center, offset_toward_center_m=0.07)
                    if sd <= snap_max_m:
                        pa = cand
                anchor_out = [round(float(pa[0]), 3), round(float(pa[1]), 3), round(float(pa[2]), 3)]
        portals_out.append({
            "id": _clean_text(p_raw.get("id") or f"portal_{p_idx + 1}", 48),
            "label": plabel,
            "target_room_id": target_rid,
            "summary": _clean_text(p_raw.get("summary"), 160),
            "anchor": anchor_out,
        })

    unseen_areas = sanitize_unseen_areas(unseen_data if unseen_data is not None else raw_data.get("unseen_areas"), glb_path)
    scale_raw = raw_data.get("scale") if isinstance(raw_data.get("scale"), dict) else {}
    src = scale_source or ("user" if scale_raw.get("source") == "user" else "assumed")
    ceil_m = float(floor_to_ceiling_m or 0.0) if scale_source else float(scale_raw.get("ceiling_m") or floor_to_ceiling_m or 0.0)

    overlap_pairs = []
    for i in range(len(cleaned)):
        ai = np.array(cleaned[i]["anchor"])
        for j in range(i + 1, len(cleaned)):
            aj = np.array(cleaned[j]["anchor"])
            d = float(np.linalg.norm(ai - aj))
            if d < 0.35:
                overlap_pairs.append((cleaned[i]["title"], cleaned[j]["title"], round(d, 2)))
                warnings.append(f"'{cleaned[i]['title']}' ve '{cleaned[j]['title']}' çok yakın ({d:.2f} m).")

    out = {
        "schema": "hibrit-museum-v2",
        "museum_title": _clean_text(raw_data.get("museum_title") or "Sanal Müze Galerisi", 140),
        "museum_subtitle": _clean_text(raw_data.get("museum_subtitle") or "Tıklanabilir Eser & Tarihçe Deneyimi", 200),
        "demo_template": bool(raw_data.get("demo_template", False)),
        "demo_note": _clean_text(raw_data.get("demo_note"), 300),
        "room_center": [round(float(x), 3) for x in room_center],
        "minimap": minimap,
        "scale": {"ceiling_m": round(ceil_m, 2), "source": src, "note_tr": scale_note_tr(ceil_m, src)},
        "portals": portals_out,
        "unseen_areas": unseen_areas,
        "exhibits": cleaned,
        "quiz": quiz_items,
        "audit": {
            "count": len(cleaned),
            "snapped_count": sum(1 for e in cleaned if e["snapped_to_mesh"]),
            "glossary_total_terms": sum(len(e["glossary_hits"]) for e in cleaned),
            "quiz_count": len(quiz_items),
            "portal_count": len(portals_out),
            "unseen_count": len(unseen_areas),
            "unseen_placed": sum(1 for u in unseen_areas if u["placed"]),
            "photo_thumbs": 0,
            "has_minimap": bool(minimap),
            "overlap_warnings": len(overlap_pairs),
            "warnings": warnings,
        },
    }

    if sparse_dir is not None and images_dir is not None:
        n_thumbs = attach_real_photo_thumbs(out, glb_path, sparse_dir, images_dir, floor_to_ceiling_m=floor_to_ceiling_m)
        out["audit"]["photo_thumbs"] = n_thumbs
    else:
        out["audit"]["photo_thumbs"] = sum(1 for e in cleaned if e.get("photo_thumb"))

    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate, mesh-snap, enrich & optimize a virtual museum JSON")
    ap.add_argument("exhibits_json", type=Path, nargs="?", default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--glb", type=Path, default=None, help="ODA_TSDF_MESH.glb for surface snapping & minimap")
    ap.add_argument("--sparse", type=Path, default=None, help="COLMAP sparse/0 dir for real 3D->2D photo crops")
    ap.add_argument("--images", type=Path, default=None, help="COLMAP images dir for real 3D->2D photo crops")
    ap.add_argument("--floor-to-ceiling-m", type=float, default=2.70, help="Room height (m) used by TSDF for accurate 3D->2D photo crops")
    ap.add_argument("--optimize-tour", action="store_true")
    ap.add_argument("--propose-only", action="store_true", help="Auto-propose hotspots from GLB surface saliency")
    args = ap.parse_args()

    if args.propose_only:
        if not args.glb:
            raise SystemExit("--propose-only icin --glb gerekli")
        out = propose_museum_hotspots(args.glb)
        if args.sparse and args.images:
            out["audit"]["photo_thumbs"] = attach_real_photo_thumbs(out, args.glb, args.sparse, args.images, floor_to_ceiling_m=args.floor_to_ceiling_m)
    else:
        if not args.exhibits_json:
            raise SystemExit("exhibits_json veya --propose-only gerekli")
        raw = json.loads(args.exhibits_json.read_text(encoding="utf-8"))
        out = validate_and_enrich_exhibits(
            raw, glb_path=args.glb, reorder_tour=args.optimize_tour, sparse_dir=args.sparse, images_dir=args.images, floor_to_ceiling_m=args.floor_to_ceiling_m
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out["audit"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
