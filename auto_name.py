"""
auto_name.py — usulkan nama cluster wajah secara otomatis dari panggilan (vokatif) di dialog.

Tahap 1 (cukup JSON pipeline_ocr.py):
    python auto_name.py --ocr output
    -> auto_name/name_candidates.csv  : kandidat nama + bukti. Cek sekilas, hapus yang bukan nama.

Tahap 2 (+ hasil pass1/pass2):
    python auto_name.py --ocr output --index output/pass1/index.json \
        --clusters output/pass2/clusters.json --names output/pass2/names.json
    -> auto_name/proposals.csv        : usulan nama per cluster + skor + perbandingan dgn nama manual
    -> auto_name/names_auto.json      : format names.json; nama manual SELALU menang atas usulan

Logika voting: bubble "효림아, ..." di panel P -> semua cluster wajah di panel P dapat suara "효림"
(dibagi rata). Karakter yang dipanggil muncul konsisten; yang lain tersebar. Opsi --exclude-nearest
membuang karakter terdekat dari bubble (kemungkinan besar pembicaranya) kalau index punya box.
"""
import argparse, csv, json, re
from collections import Counter, defaultdict
from pathlib import Path

HANGUL = "[가-힣]"
VOC = re.compile(rf"(?<!{HANGUL})({HANGUL}{{2,3}})(아|야)(?!{HANGUL})")
TITLE = re.compile(rf"(?<!{HANGUL})({HANGUL}{{2,3}})\s?(씨|선배님|선배|오빠|언니|누나|형|쌤)(?!{HANGUL})")
STOP = set("""
뭐 누구 어디 이거 그거 저거 이게 그게 저게 거기 여기 저기 우리 저희 너희 그쪽 당신 자기 아니 그래 진짜 정말
처음 지금 오늘 내일 어제 이제 다시 그냥 아직 벌써 완전 제발 역시 사장 선생 부장 과장 팀장 회장 손님 친구
남자 여자 아저씨 아줌마 동생 후배 애들 그렇 이상 최고 괜찮 싫 좋 몰라 알아 바보 멍청 새끼 인간 자식
""".split())

def has_batchim(syl: str) -> bool:
    return (ord(syl) - 0xAC00) % 28 != 0

# ─────────────────────────────────────────── Tahap 1: temukan kandidat nama
DUPES = Counter()

def load_ocr(ocr_dir, chapters=None):
    seen = set()
    for f in sorted(Path(ocr_dir).glob("ch*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if chapters and not (chapters[0] <= d["chapter"] <= chapters[1]):
            continue
        for p in d["panels"]:
            for b in p["bubbles"]:
                if b["class"] != "dialog_bubble" or not b.get("text"):
                    continue
                key = b.get("id") or (d["chapter"], p["panel"], tuple(b["box"]))
                if key in seen:                  # file JSON ganda / backup ikut terbaca
                    DUPES[f.name] += 1
                    continue
                seen.add(key)
                yield d["chapter"], Path(p["panel"]).stem, b

# ─── Filter nama berbasis Kiwi (opsional) ───
def make_name_check(oov_score):
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        print("kiwipiepy tidak terpasang -> filter nama dilewati (pip install kiwipiepy)")
        return None
    kiwi = Kiwi()
    def check(cand):
        toks = kiwi.tokenize(cand)
        tags = [t.tag for t in toks]
        if any(t.startswith(("V", "E", "J", "X", "M", "IC", "NP", "NNB")) for t in tags):
            return False, "kata kerja/fungsi: " + "+".join(tags)
        if len(toks) == 1 and tags[0] == "NNP":
            return True, "NNP"
        if len(toks) >= 2 and all(t.tag in ("NNG", "NNP") and len(t.form) == 1 for t in toks):
            return True, "tak dikenal kamus (terpecah)"
        if len(toks) == 1 and tags[0] == "NNG":
            sc = toks[0].score
            return sc <= oov_score, f"NNG skor {sc:.1f}" + (" (jarang -> mungkin nama)" if sc <= oov_score else " (kata umum)")
        return False, "+".join(tags)
    return check

def find_mentions(text):
    out = []
    for m in VOC.finditer(text):
        name, part = m.groups()
        # 아 hanya setelah suku kata berbatchim (효림아), 야 hanya setelah tanpa batchim (리나야)
        if (part == "아") == has_batchim(name[-1]) and name not in STOP:
            out.append((name, "voc"))
    for m in TITLE.finditer(text):
        if m.group(1) not in STOP:
            out.append((m.group(1), "title"))
    return out

def discover(ocr_dir, min_count, chapters=None, check=None, include=(), exclude=()):
    mentions, stats = [], defaultdict(lambda: {"n": 0, "ch": set(), "pat": Counter(), "ex": []})
    for ch, panel, b in load_ocr(ocr_dir, chapters):
        for name, pat in find_mentions(b["text"]):
            mentions.append({"chapter": ch, "panel": panel, "box": b["box"], "name": name, "text": b["text"]})
            s = stats[name]; s["n"] += 1; s["ch"].add(ch); s["pat"][pat] += 1
            if len(s["ex"]) < 3: s["ex"].append(b["text"])
    # nama lengkap 3 suku kata -> nama panggilan 2 suku kata kalau keduanya muncul (정철규 -> 철규)
    alias = {n: n[1:] for n in stats if len(n) == 3 and n[1:] in stats}
    for m in mentions:
        m["name"] = alias.get(m["name"], m["name"])
    keep = {n for n, s in stats.items() if n not in alias and
            s["n"] + sum(stats[a]["n"] for a, g in alias.items() if g == n) >= min_count}
    verdict = {n: check(n) if check else (True, "tanpa filter") for n in keep}
    for n in keep & set(include):
        verdict[n] = (True, "dipaksa --include")
    for n in keep & set(exclude):
        verdict[n] = (False, "dibuang --exclude")
    names = {n for n in keep if verdict[n][0]}
    return [m for m in mentions if m["name"] in names], stats, alias, keep, verdict

def write_candidates(path, stats, alias, keep, verdict):
    rows = []
    for n in keep:
        full = [a for a, g in alias.items() if g == n]
        n_total = stats[n]["n"] + sum(stats[a]["n"] for a in full)
        chs = set(stats[n]["ch"]).union(*(stats[a]["ch"] for a in full))
        ok, why = verdict[n]
        rows.append([n, "/".join(full), n_total, len(chs), dict(stats[n]["pat"]),
                     "nama" if ok else "bukan", why, " | ".join(stats[n]["ex"])])
    rows.sort(key=lambda r: (r[5] != "nama", -r[2], -r[3]))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["kandidat", "nama_lengkap", "jumlah", "n_chapter", "pola", "status", "alasan", "contoh"])
        w.writerows(rows)
    return rows


# ─────────────────────────────────────────── Mode gazetteer: daftar nama dari luar
PARTICLES = "가|는|은|을|를|한테|에게|랑|하고|도|의|만"
TITLES = "씨|선배님|선배|오빠|언니|누나|형|쌤"
ADDR = "너|넌|니|네가|네게|좀"
INSULT = "ㅂㅅ|ㅄ|ㅅㄲ|새끼|새꺄|병신|븅신|붕신|멍청|바보"

def load_gazetteer(path, check):
    """Satu nama per baris: nama_lengkap[,panggilan]. Panggilan '-' = hanya nama lengkap."""
    entries = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = [x.strip() for x in line.split(",")]
        full, alias = parts[0], (parts[1] if len(parts) > 1 else "")
        names = [w.strip() for w in alias.split("|") if w.strip()]
        if names and names[0] == "-":
            given = None
        elif names:
            given = names[0]
        else:
            given = full[1:] if len(full) >= 2 else None
        extras = [w for w in names[1:] if w != "-"]
        # panggilan yg juga kata umum (지성, 수정, 한결...) atau 1 suku kata (동, 혁) dibatasi:
        # hanya vokatif -아 / gelar, tanpa -야 dan tanpa sebutan orang ketiga
        restricted = bool(given) and (len(given) == 1 or check is None or not check(given)[0])
        entries.append({"full": full, "given": given, "restricted": restricted, "extras": extras})
    return entries

def _free(spans, a, b):
    return all(b <= s or a >= e for s, e in spans)

def gazetteer_mentions(ocr_dir, chapters, entries):
    pats = []
    for e in entries:
        f, g = re.escape(e["full"]), e["given"]
        # nama lengkap = vokatif hanya kalau diikuti tanda baca/akhir kalimat, kata sapaan (너/니/좀),
        # makian vokatif (ㅂㅅ아, 새끼야) atau tawa. "정철규 저ㅅㄲ는..." / "양진수 이 ㅅㄲ는..." = sebutan.
        pats.append((e, "voc", re.compile(rf"(?<!{HANGUL}){f}(?:아|야)?(?=\s*[!?~,.…]|\s*$)")))
        pats.append((e, "voc", re.compile(rf"(?<!{HANGUL}){f}(?=\s+(?:{ADDR})|\s+(?:{INSULT})\S*(?:아|야)(?![가-힣])|\s+[ㅋㅎ]+)")))
        pats.append((e, "voc", re.compile(rf"(?<!{HANGUL}){f}\s?(?:{TITLES})(?!{HANGUL})")))
        # "야 지수원 정신차려!!": seruan 야 sebelum nama = panggilan, walau nama diikuti kata lain
        pats.append((e, "voc", re.compile(rf"(?<!{HANGUL})야[\s,.~!]+{f}(?!{HANGUL})")))
        pats.append((e, "ref", re.compile(rf"(?<!{HANGUL}){f}(?:이)?(?:{PARTICLES})?(?!{HANGUL})")))
    for e in entries:                      # nama panggilan setelah nama lengkap (hindari tumpang tindih)
        g = e["given"]
        if not g:
            continue
        voc = "아" if has_batchim(g[-1]) else "야"
        if not (e["restricted"] and voc == "야"):
            pats.append((e, "voc", re.compile(rf"(?<!{HANGUL}){re.escape(g)}{voc}(?!{HANGUL})")))
        pats.append((e, "voc", re.compile(rf"(?<!{HANGUL}){re.escape(g)}\s?(?:{TITLES})(?!{HANGUL})")))
        if not e["restricted"]:
            suf = "(?:이)?" if has_batchim(g[-1]) else ""
            pats.append((e, "ref", re.compile(rf"(?<!{HANGUL}){re.escape(g)}{suf}(?:{PARTICLES})(?!{HANGUL})")))
    for e in entries:
        for x in e.get("extras", []):
            voc = "아" if has_batchim(x[-1]) else "야"
            pats.append((e, "alias", re.compile(rf"(?<!{HANGUL}){re.escape(x)}{voc}(?!{HANGUL})")))
    mentions = []
    for ch, panel, b in load_ocr(ocr_dir, chapters):
        spans = []
        for e, kind, pat in pats:
            for m in pat.finditer(b["text"]):
                if _free(spans, m.start(), m.end()):
                    spans.append((m.start(), m.end()))
                    mentions.append({"chapter": ch, "panel": panel, "box": b["box"], "name": e["full"],
                                     "kind": kind, "text": b["text"]})
    return mentions

def write_gazetteer_stats(path, entries, mentions):
    rows = []
    for e in entries:
        ms = [m for m in mentions if m["name"] == e["full"]]
        chs = sorted({m["chapter"] for m in ms})
        rows.append([e["full"], e["given"] or "", sum(m["kind"] in ("voc", "alias") for m in ms),
                     sum(m["kind"] == "ref" for m in ms), len(chs), chs[0] if chs else "",
                     chs[-1] if chs else "", "ya" if e["restricted"] else "",
                     " | ".join(m["text"] for m in ms[:3])])
    rows.sort(key=lambda r: -(r[2] + r[3]))
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["nama", "panggilan", "vokatif", "sebutan", "n_chapter", "pertama", "terakhir",
                    "dibatasi", "contoh"])
        w.writerows(rows)
    return rows


# ─────────────────────────────────────────── Saran alias otomatis
def gazetteer_line(e, extra):
    head = e["given"] if e["given"] else "-"
    return f'{e["full"]},{head}|' + "|".join(e.get("extras", []) + [extra])

def suggest_aliases(ocr_dir, chapters, entries, check, min_voc=3):
    """(1) Kandidat turunan: 2 suku kata pertama nama lengkap (지수원 -> 지수), dinilai dari
    seberapa sering dipakai sebagai panggilan (-아/-야). (2) Vokatif berulang yang tidak cocok
    dengan nama mana pun (mis. 붕신) -> kemungkinan julukan/makian, pemiliknya harus ditentukan manual."""
    texts = [(ch, b["text"]) for ch, _, b in load_ocr(ocr_dir, chapters)]
    known = set()
    for e in entries:
        known.add(e["full"])
        if e["given"]:
            known.add(e["given"])
        known.update(e.get("extras", []))

    derived = defaultdict(list)
    for e in entries:
        if len(e["full"]) >= 3 and e["full"][:2] not in known:
            derived[e["full"][:2]].append(e)

    rows = []
    for c, owners in derived.items():
        voc = "아" if has_batchim(c[-1]) else "야"
        pv = re.compile(rf"(?<!{HANGUL}){re.escape(c)}{voc}(?!{HANGUL})")
        rest = "|".join(re.escape(o["full"][2:]) for o in owners)
        pa = re.compile(rf"(?<!{HANGUL}){re.escape(c)}(?!{rest})")   # jangan hitung nama lengkapnya
        nv = na = 0
        chs, ex = set(), []
        for ch, t in texts:
            k = len(pv.findall(t))
            nv += k
            na += len(pa.findall(t))
            if k:
                chs.add(ch)
                if len(ex) < 3:
                    ex.append(f"{ch}: {t}")
        if nv == 0:
            continue
        if len(owners) > 1:
            status, line = "ambigu (turunan >1 nama)", ""
        elif nv >= min_voc and len(chs) >= 2:
            status, line = "kuat", gazetteer_line(owners[0], c)
        else:
            status, line = "lemah", gazetteer_line(owners[0], c)
        rows.append({"nama": "/".join(o["full"] for o in owners), "kandidat": c, "sumber": "turunan nama",
                     "vokatif": nv, "total": na, "porsi_vokatif": round(nv / max(na, 1), 2),
                     "n_chapter": len(chs), "rentang": f"{min(chs)}-{max(chs)}", "status": status,
                     "baris_gazetteer": line, "contoh": " | ".join(ex)})

    _, stats, _, keep, verdict = discover(ocr_dir, 2, chapters, check)
    for n in keep:
        why = verdict[n][1]
        nv = stats[n]["pat"].get("voc", 0)
        if n in known or n in derived or nv < 2 or why.startswith("kata kerja/fungsi"):
            continue
        # kata benda umum berakhiran vokal + 야 hampir selalu kopula ("무슨 소리야", "난리야"),
        # bukan panggilan. Konsonan + 아 ("붕신아") tetap dipertahankan.
        if not has_batchim(n[-1]) and "kata umum" in why:
            continue
        chs = sorted(stats[n]["ch"])
        rows.append({"nama": "", "kandidat": n, "sumber": "vokatif tak dikenal", "vokatif": nv,
                     "total": stats[n]["n"], "porsi_vokatif": round(nv / max(stats[n]["n"], 1), 2),
                     "n_chapter": len(chs), "rentang": f"{chs[0]}-{chs[-1]}",
                     "status": "tentukan pemilik", "baris_gazetteer": "",
                     "contoh": " | ".join(stats[n]["ex"])})

    order = {"kuat": 0, "lemah": 1, "tentukan pemilik": 2}
    rows.sort(key=lambda r: (order.get(r["status"], 3), -r["vokatif"]))
    return rows

# ─────────────────────────────────────────── Tahap 2: voting ke cluster
def load_index(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and all(k.isdigit() for k in d):
        rows = [d[k] for k in sorted(d, key=int)]
    elif isinstance(d, dict):
        rows = next(v for v in d.values() if isinstance(v, list) and v and isinstance(v[0], dict))
    else:
        rows = d
    out = []
    for r in rows:
        ch = r.get("chapter") or r.get("c")
        pn = r.get("panel") or r.get("p")
        src = str(r.get("src") or r.get("crop") or r.get("path") or "")
        m = re.search(r"(ch\d+)[/\\](panel_\d+)", src)
        if (not ch or not pn) and m:
            ch, pn = ch or m.group(1), pn or m.group(2)
        if not ch or not pn:
            raise SystemExit(f"Format index.json tidak dikenali. Key baris pertama: {list(rows[0].keys())}")
        out.append((ch, Path(pn).stem, r.get("box") or r.get("bbox")))
    return out

def load_clusters(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    row2c = {}
    for i, c in enumerate(d["clusters"]):
        for r in c.get("all_rows", c["rows"]):
            row2c[int(r)] = c.get("id", i)
    return row2c

def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

def neighbors(panel, w):
    m = re.match(r"(.*?)(\d+)$", panel)
    if not m:
        return []
    pre, num = m.group(1), m.group(2)
    return [f"{pre}{int(num) + d:0{len(num)}d}" for d in range(-w, w + 1) if d and int(num) + d >= 0]

def vote(mentions, index, row2c, exclude_nearest, window=0):
    by_panel = defaultdict(list)
    for row, (ch, pn, box) in enumerate(index):
        if row in row2c:
            by_panel[(ch, pn)].append((row2c[row], box))
    votes, evid = defaultdict(Counter), defaultdict(list)
    skipped = from_window = 0
    for m in mentions:
        chars = by_panel.get((m["chapter"], m["panel"]), [])
        if not chars and window:              # panel sendiri kosong -> coba panel tetangga
            for nb in neighbors(m["panel"], window):
                chars = chars + by_panel.get((m["chapter"], nb), [])
            from_window += bool(chars)
        if exclude_nearest and len({c for c, _ in chars}) > 1 and all(b for _, b in chars):
            bx, by = center(m["box"])
            near = min(chars, key=lambda cb: (center(cb[1])[0] - bx) ** 2 + (center(cb[1])[1] - by) ** 2)
            chars = [cb for cb in chars if cb[0] != near[0]]
        cl = {c for c, _ in chars}
        if not cl:
            skipped += 1
            continue
        for c in cl:
            votes[c][m["name"]] += (0.5 if m["kind"] == "alias" else 1.0) / len(cl)
            if len(evid[c]) < 3: evid[c].append(f'{m["chapter"]}: {m["text"]}')
    return votes, evid, skipped, from_window

def propose(votes, min_votes, min_share):
    out = {}
    for c, cnt in votes.items():
        (best, v1), *rest = cnt.most_common() + [("", 0.0)]
        v2 = rest[0][1] if rest else 0.0
        share = v1 / sum(cnt.values())
        ok = v1 >= min_votes and share >= min_share and v1 > v2
        out[c] = {"name": best, "votes": round(v1, 2), "share": round(share, 2),
                  "runner_up": rest[0][0] if rest and rest[0][1] else "",
                  "status": "usulan" if ok else "ambigu"}
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ocr", default="output", help="folder JSON pipeline_ocr.py (ch006.json, ...)")
    ap.add_argument("--index"); ap.add_argument("--clusters"); ap.add_argument("--names")
    ap.add_argument("--out", default="auto_name")
    ap.add_argument("--min-count", type=int, default=2, help="minimal kemunculan agar dianggap nama")
    ap.add_argument("--min-votes", type=float, default=2.0)
    ap.add_argument("--min-share", type=float, default=0.5)
    ap.add_argument("--exclude-nearest", action="store_true", help="buang karakter terdekat dari bubble")
    ap.add_argument("--chapters", help="batasi, mis. ch006-ch015")
    ap.add_argument("--no-filter", action="store_true", help="matikan filter nama Kiwi")
    ap.add_argument("--gazetteer", help="file daftar nama (mis. gazetteer_byeolisam.txt) -> ganti tahap 1")
    ap.add_argument("--window", type=int, default=0,
                    help="kalau panel tidak punya wajah, pakai panel tetangga +-N (fallback)")
    ap.add_argument("--suggest-alias", action="store_true",
                    help="mode gazetteer: sarankan alias baru + vokatif berulang yang belum dikenal")
    ap.add_argument("--min-alias-voc", type=int, default=3, help="minimal panggilan agar alias berstatus kuat")
    ap.add_argument("--use-ref", action="store_true",
                    help="mode gazetteer: sebutan orang ketiga ikut voting (default hanya vokatif)")
    ap.add_argument("--include", default="", help="paksa jadi nama, pisahkan koma: 하늘,여진")
    ap.add_argument("--exclude", default="", help="buang dari nama, pisahkan koma: 붕신")
    ap.add_argument("--oov-score", type=float, default=-17.0,
                    help="NNG dgn skor Kiwi <= ini dianggap kata tak umum (kemungkinan nama)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    if not any(Path(a.ocr).glob("ch*.json")):
        raise SystemExit(f"Tidak ada file ch*.json di '{a.ocr}'. Jalankan pipeline_ocr.py dulu sampai selesai.")
    rng = tuple(a.chapters.split("-")) if a.chapters else None
    check = None if a.no_filter else make_name_check(a.oov_score)
    if a.gazetteer:
        entries = load_gazetteer(a.gazetteer, check)
        allm = gazetteer_mentions(a.ocr, rng, entries)
        if DUPES:
            print(f"PERINGATAN: {sum(DUPES.values())} bubble ganda dilewati (id sama) dari: {dict(DUPES)}")
        rows = write_gazetteer_stats(out / "gazetteer_hits.csv", entries, allm)
        mentions = allm if a.use_ref else [m for m in allm if m["kind"] in ("voc", "alias")]
        with open(out / "mentions.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["nama", "jenis", "chapter", "panel", "teks", "benar?"])
            for m in sorted(allm, key=lambda m: (m["name"], m["chapter"], m["panel"])):
                w.writerow([m["name"], m["kind"], m["chapter"], m["panel"], m["text"], ""])
        n_found = sum(1 for r in rows if r[2] + r[3])
        print(f"Gazetteer: {n_found}/{len(entries)} nama muncul, {sum(m['kind'] in ('voc', 'alias') for m in allm)} vokatif"
              f" ({sum(m['kind'] == 'alias' for m in allm)} via alias),"
              f" {sum(m['kind'] == 'ref' for m in allm)} sebutan -> {out/'gazetteer_hits.csv'}")
        if a.suggest_alias:
            sug = suggest_aliases(a.ocr, rng, entries, check, a.min_alias_voc)
            cols = ["nama", "kandidat", "sumber", "vokatif", "total", "porsi_vokatif", "n_chapter",
                    "rentang", "status", "baris_gazetteer", "contoh"]
            with open(out / "alias_suggestions.csv", "w", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader(); w.writerows(sug)
            cnt = Counter(r["status"] for r in sug)
            print(f"Saran alias: {dict(cnt)} -> {out/'alias_suggestions.csv'}")
            for r in sug[:15]:
                print(f"  [{r['status']:<16}] {r['kandidat']:<5} -> {r['nama'] or '?':<8} "
                      f"panggil {r['vokatif']:>3}  {r['n_chapter']} ch  {r['baris_gazetteer']}")
        for r in rows[:25]:
            if r[2] + r[3]:
                print(f"  {r[0]:<5} vok {r[2]:>3}  sebut {r[3]:>3}  {r[4]:>2} ch  {r[5]}-{r[6]}"
                      + ("  (dibatasi)" if r[7] else ""))
    else:
        split = lambda x: [w.strip() for w in x.split(",") if w.strip()]
        mentions, stats, alias, keep, verdict = discover(a.ocr, a.min_count, rng, check,
                                                         split(a.include), split(a.exclude))
        if DUPES:
            print(f"PERINGATAN: {sum(DUPES.values())} bubble ganda dilewati (id sama) dari: {dict(DUPES)}")
        rows = write_candidates(out / "name_candidates.csv", stats, alias, keep, verdict)
        n_name = sum(r[5] == "nama" for r in rows)
        print(f"Tahap 1: {len(rows)} kandidat, {n_name} lolos sebagai nama, {len(mentions)} panggilan dipakai"
              f" -> {out/'name_candidates.csv'}")
        for r in rows[:20]:
            print(f"  [{r[5]:<5}] {r[0]:<6} {r[2]:>4}x  {r[3]} ch  {r[6]}")
    if not (a.index and a.clusters):
        print("\nTahap 2 butuh --index dan --clusters.")
        return

    index, row2c = load_index(a.index), load_clusters(a.clusters)
    if a.exclude_nearest and not any(b for _, _, b in index):
        print("PERINGATAN: index.json tidak punya box karakter -> --exclude-nearest tidak berpengaruh")
    votes, evid, skipped, from_window = vote(mentions, index, row2c, a.exclude_nearest, a.window)
    prop = propose(votes, a.min_votes, a.min_share)
    manual = {}
    if a.names:
        manual = {int(k): v for k, v in json.loads(Path(a.names).read_text(encoding="utf-8"))
                  .get("cluster_names", {}).items() if v}

    by_name = defaultdict(list)
    for c, p in prop.items():
        if p["status"] == "usulan": by_name[p["name"]].append(c)
    with open(out / "proposals.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["cluster", "usulan", "status", "suara", "porsi", "saingan", "nama_manual", "cocok", "gabung_dengan", "bukti"])
        for c, p in sorted(prop.items(), key=lambda kv: -kv[1]["votes"]):
            man = manual.get(c, "")
            match = "" if not man else ("ya" if p["name"] and (p["name"] in man or man in p["name"]) else "cek")
            # fragmen: suara sedikit tapi porsinya jelas -> tetap disarankan gabung
            merge = [x for x in by_name.get(p["name"], []) if x != c] if p["share"] >= a.min_share else []
            w.writerow([c, p["name"], p["status"], p["votes"], p["share"], p["runner_up"], man, match,
                        " ".join(map(str, merge)), " | ".join(evid[c])])

    n_ok = sum(p["status"] == "usulan" for p in prop.values())
    print(f"\nTahap 2: {len(prop)} cluster dapat suara, {n_ok} usulan kuat, {skipped} panggilan tanpa wajah di panel"
          + (f", {from_window} diselamatkan dari panel tetangga" if a.window else ""))
    evald = [(c, prop[c]) for c in manual if c in prop and prop[c]["status"] == "usulan"]
    hangul = [(c, p) for c, p in evald if re.search(HANGUL, manual[c])]
    if hangul:
        hit = sum(p["name"] in manual[c] or manual[c] in p["name"] for c, p in hangul)
        print(f"Presisi vs nama manual (Hangul): {hit}/{len(hangul)}")
    if len(evald) > len(hangul):
        print(f"{len(evald) - len(hangul)} nama manual ditulis latin -> bandingkan sendiri di kolom 'cocok' = cek")
    merges = {n: cs for n, cs in by_name.items() if len(cs) > 1}
    if merges:
        print("Kandidat gabung (nama sama):", "; ".join(f"{n}: {cs}" for n, cs in merges.items()))

    names_auto = {"cluster_names": {str(c): manual.get(c) or (p["name"] if p["status"] == "usulan" else "")
                                    for c, p in prop.items()},
                  "source": "auto_name.py (nama manual diprioritaskan)"}
    for c, v in manual.items():
        names_auto["cluster_names"].setdefault(str(c), v)
    (out / "names_auto.json").write_text(json.dumps(names_auto, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {out/'proposals.csv'}, {out/'names_auto.json'}")

if __name__ == "__main__":
    main()
