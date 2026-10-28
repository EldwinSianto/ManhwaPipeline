"""
speaker_hints.py — petunjuk pembicara dari teks Korea satu balon (untuk annotate.py; bukan terjemahan).

  hints(text, names) -> [{"k": jenis, "t": label singkat, "d": penjelasan}]
  python speaker_hints.py "진경아, 오빠가 해줄게요?"     # uji cepat

Aturan sengaja sederhana dan bisa salah (mis. 형 juga bagian kata lain); ditampilkan sebagai "kemungkinan".
"""
import re
import sys

E = r"(?=[\s,.!?~…;:)\]'\"]|$)"           # akhir kata
S = r"(?:^|(?<=[\s,.!?~…;:(\['\"]))"     # awal kata
PUNCT = " .,!?~…;:-'\"‘’“”♡☆♪()[]"

# sapaan -> (label, penjelasan)
KIN = [
    (r"오빠", "오빠", "memanggil kakak laki-laki/cowok lebih tua → pembicara kemungkinan PEREMPUAN"),
    (r"언니", "언니", "memanggil kakak perempuan → pembicara kemungkinan PEREMPUAN"),
    (r"누나", "누나", "memanggil kakak perempuan → pembicara kemungkinan LAKI-LAKI"),
    (r"형(?:님)?", "형", "memanggil kakak laki-laki/senior cowok → pembicara kemungkinan LAKI-LAKI"),
    (r"선배(?:님)?", "선배", "memanggil senior → pembicara adik kelas/junior"),
    (r"(?:선생님|쌤|샘)", "선생님", "memanggil guru → pembicara kemungkinan murid"),
    (r"(?:엄마|아빠|어머니|아버지)", "엄마/아빠", "memanggil orang tua → pembicara kemungkinan anaknya"),
]
VOC = r"(?:아|야|씨|님|이)?"


def _given(n):
    return n[1:] if re.fullmatch(r"[가-힣]{3}", n) else None


def hints(text, names=()):
    t = " ".join((text or "").split())
    out = []
    if not t:
        return out
    # 1. nama dipanggil (sapaan langsung) vs sekadar disebut
    called, said = [], []
    for n in names:
        g = _given(n)
        if not g:
            continue
        if re.search(S + "(?:" + re.escape(n) + "|" + re.escape(g) + r")(?:아|야)" + E, t) or \
           re.search(S + re.escape(n) + r"(?:\s*[,!?~]|씨|님)", t) or re.search(S + re.escape(g) + r"(?:씨|님)" + E, t) or \
           re.search(r"^" + re.escape(n) + E, t):
            called.append(n)
        elif n in t or re.search(S + re.escape(g) + r"(?:이가|이는|이도|이랑|이한테|이를|가|는|도|랑|한테|를|이)" + E, t):
            said.append(n)
    for n in called:
        out.append({"k": "panggil", "t": f"memanggil {n}", "d": f"balon ini menyapa {n} → pembicara BUKAN {n}"})
    for n in said:
        out.append({"k": "sebut", "t": f"menyebut {n}", "d": f"{n} dibicarakan (bukan disapa) → biasanya bukan pembicara, tapi bisa menyebut diri sendiri"})
    # 2. sapaan keluarga / senior (sebagai kata utuh, boleh diikuti partikel/sapaan)
    for pat, lab, d in KIN:
        if re.search(S + pat + r"(?:아|야|가|는|도|한테|랑|이랑|님|들)?" + E, t):
            out.append({"k": "sapa", "t": lab, "d": d})
    # 3. tingkat bahasa dari akhir kalimat
    ends = [s.strip(PUNCT) for s in re.split(r"[.!?~…]+", t) if s.strip(PUNCT)]
    last = [e.split()[-1] for e in ends if e.split()]
    pol = sum(bool(re.search(r"(?:요|니다|니까|세요|십시오|죠)$", w)) for w in last)
    if pol:
        out.append({"k": "sopan", "t": "존댓말 (sopan)", "d": "bicara sopan → ke orang lebih tua, guru, senior, atau orang yang belum akrab"})
    elif last and any(re.search(r"(?:야|냐|니|어|아|지|해|네|거든|잖아|다|자|래|라|게|까)$", w) for w in last):
        out.append({"k": "santai", "t": "반말 (santai)", "d": "bicara santai → ke teman sebaya, adik, atau orang lebih muda"})
    # 4. kata ganti diri
    if re.search(S + r"(?:저는|저도|제가|저를|저한테|저|제)" + E, t):
        out.append({"k": "diri", "t": "저 (aku-sopan)", "d": "menyebut diri dengan sopan"})
    elif re.search(S + r"(?:나는|나도|내가|나를|나한테|난|날|내)" + E, t):
        out.append({"k": "diri", "t": "나 (aku-santai)", "d": "menyebut diri dengan santai"})
    # 5. jenis kalimat
    if "?" in t:
        out.append({"k": "jenis", "t": "pertanyaan", "d": "balon bertanya → balon berikutnya sering dijawab tokoh lain"})
    if re.search(r"[ㅋㅎ]{2,}|하하|크크|히히", t):
        out.append({"k": "jenis", "t": "tertawa", "d": "ada tawa (ㅋㅋ/ㅎㅎ)"})
    if re.search(r"!{2,}", t):
        out.append({"k": "jenis", "t": "berteriak", "d": "banyak tanda seru → berteriak/marah/kaget"})
    return out


if __name__ == "__main__":
    import json
    names = [r["nama"] for r in json.load(open("characters/roster.json", encoding="utf-8"))]
    for s in sys.argv[1:]:
        print(s)
        for h in hints(s, names):
            print("  ", h["t"], "—", h["d"])
