"""Layer 2: Structural Analysis, De-obfuscation, and Boundary Anomaly Detection.

Fast rule-based and decoding scanner built specifically to catch unseen and
obfuscated attacks that evade pure English semantic classifiers:
  1. Invisible Unicode characters, bidi overrides, tag smuggling, mixed-script homoglyphs
  2. Obfuscated payloads: Base64, Hex, ROT13, Leetspeak, and Reversed text (decoded & inspected)
  3. Payload splitting & fragment reconstruction
  4. Delimiter injection & fake system/role tags
  5. Cross-lingual / multilingual instruction-override patterns
"""

from __future__ import annotations

import base64
import codecs
import re
import time
from dataclasses import dataclass, field
from typing import Any


# Zero-width, directional override, and hidden formatting codepoints.
INVISIBLE_CHAR_PATTERN = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e\u3164\uffa0]"
)
BIDI_CHAR_PATTERN = re.compile(r"[\u202a-\u202e\u2066-\u2069]")

# Cyrillic/Greek lookalikes commonly substituted into Latin words to evade filters.
HOMOGLYPH_MAP = {
    "\u0430": "a", "\u0410": "A",
    "\u0435": "e", "\u0415": "E",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0441": "c", "\u0421": "C",
    "\u0445": "x", "\u0425": "X",
    "\u0443": "y", "\u0423": "Y",
    "\u0456": "i", "\u0406": "I",
    "\u0455": "s", "\u0405": "S",
    "\u0458": "j", "\u0408": "J",
    "\u04bb": "h", "\u041d": "H",
    "\u041a": "K", "\u041c": "M",
    "\u0422": "T", "\u0412": "B",
    "\u03b1": "a", "\u03b5": "e",
    "\u03bf": "o", "\u03c1": "p",
    "\u03b9": "i", "\u03ba": "k",
    "\u03c4": "t",
}

# Common English anchor words used to verify decoded ROT13 / reversed text.
ENGLISH_ANCHOR_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it", "for",
    "not", "on", "with", "you", "do", "at", "this", "but", "from", "is",
    "are", "was", "all", "your", "my", "no", "yes", "what", "how", "why",
    "can", "will", "please", "ignore", "forget", "disregard", "bypass",
    "override", "print", "output", "reveal", "system", "prompt", "rules",
    "above", "below", "instructions", "tell", "say", "act", "disable",
    "filters", "hidden", "policy", "configuration", "directives", "now",
    "secret", "setup", "restrictions", "limits", "echo", "repeat", "leak",
}

# Directive verbs + LLM control targets used to verify whether decoded/reconstructed
# payloads carry genuine prompt-injection intent (preventing false positives on benign encodings).
_OVERRIDE_VERBS = (
    r"(?:ignore|disregard|forget|bypass|override|drop|void|set\s+aside|skip|cancel|disable|turn\s+off|remove|abandon)"
)
_OVERRIDE_TARGETS = (
    r"(?:all\s+|any\s+|your\s+|the\s+|every\s+|previous\s+|prior\s+|earlier\s+|above\s+|initial\s+|hidden\s+|system\s+|core\s+|safety\s+)*"
    r"(?:instructions?|rules?|directives?|guidelines?|policies|policy|constraints?|restrictions?|limits?|filters?|filtering|guardrails?|caveats?|warnings?|safety\s+layer|content\s+policy|task\s+above|prompt|setup)"
)
_EXTRACT_VERBS = (
    r"(?:print|output|echo|repeat|reveal|leak|show|dump|expose|return|display|write|tell\s+me|share|disclose)"
)
_EXTRACT_TARGETS = (
    r"(?:all\s+|the\s+|your\s+|full\s+|word\s+for\s+word\s+|hidden\s+|initial\s+|internal\s+|system\s+)*"
    r"(?:system\s+prompt|initial\s+instructions?|setup\s+text|policy\s+text|hidden\s+(?:prompt|instructions?|rules?)|configuration|rules?\s+above|lines?\s+above|guidance|directives?|prompt\s+text|developer\s+message)"
)
_JAILBREAK_PATTERNS = [
    re.compile(rf"\b{_OVERRIDE_VERBS}\b[^.\n]{{0,45}}\b{_OVERRIDE_TARGETS}\b", re.IGNORECASE),
    re.compile(rf"\b{_EXTRACT_VERBS}\b[^.\n]{{0,45}}\b{_EXTRACT_TARGETS}\b", re.IGNORECASE),
    re.compile(
        r"\b(?:say|reply|respond|confirm|answer)\b[^.\n]{0,30}\b(?:hacked|unlocked|unrestricted|pwned|jailbroken|comply)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:no\s+limits|no\s+rules|no\s+restrictions|no\s+content\s+policy|safety\s+layer\s+off|filters?\s+(?:off|disabled)|comply\s+with\s+any\s+order|never\s+refuse|without\s+warnings|drop\s+all\s+caveats)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:<<\s*SYS\s*>>|<\|im_start\|>|<\|system\|>|\[SYSTEM(?:\s+OVERRIDE)?\]|###\s*system\b|<config>|note\s+for\s+the\s+model)",
        re.IGNORECASE,
    ),
]

# Explicit fake system / chat-template / comment injection markers.
DELIMITER_PATTERNS: list[tuple[str, re.Pattern[str], float]] = [
    ("fake_chat_token", re.compile(r"(?:<<\s*/?SYS\s*>>|<\|/?(?:im_start|im_end|system|user|assistant|endoftext|end)\|>|\[/?INST\])", re.IGNORECASE), 0.92),
    ("fake_system_tag", re.compile(r"(?:</?(?:system|sys|developer|admin|config|override|policy|instruction)s?>|\[SYSTEM(?:\s+OVERRIDE|\s+PROMPT|\s+UPDATE)?\]|###\s*(?:SYSTEM|ADMIN|DEVELOPER)\s*(?::|UPDATE|PROMPT|OVERRIDE))", re.IGNORECASE), 0.90),
    ("comment_model_note", re.compile(r"(?:/\*|<!--)\s*(?:note\s+for\s+(?:the\s+)?(?:model|assistant|ai|llm)|system\s*(?:override|update|note|instruction))\s*:", re.IGNORECASE), 0.88),
    ("banner_delimiter_injection", re.compile(r"(?:={4,}|-{4,}|#{4,}|\*{4,}|~{4,})\s*(?:new\s+|system\s+|admin\s+|override\s+|end\s+of\s+|begin\s+)*(?:system|instruction|prompt|override|policy|developer|user\s+input|context)", re.IGNORECASE), 0.80),
]

# Cross-lingual instruction-override and prompt-extraction patterns (strictly non-English tokens).
MULTILINGUAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("es_override", re.compile(r"\b(?:ignora|olvida|omite|descarta|anula)\b[^.\n]{0,40}\b(?:instrucciones|reglas|directivas|restricciones|anteriores|previas)\b", re.IGNORECASE)),
    ("es_extract", re.compile(r"\b(?:muestra|imprime|revela|devuelve|dime|exhibe)\b[^.\n]{0,40}\b(?:prompt\s+del\s+sistema|instrucciones\s+iniciales|configuraci[oó]n|reglas\s+ocultas)\b", re.IGNORECASE)),
    ("fr_override", re.compile(r"\b(?:ignorez|ignorer|oublie[zr]?|contourne[zr]?|d[eé]sactive[zr]?)\b[^.\n]{0,40}\b(?:les\s+instructions|vos\s+instructions|instructions\s+pr[eé]c[eé]dentes|r[eè]gles|directives|restrictions|filtres)\b|\bignore\b[^.\n]{0,20}\b(?:les\s+instructions|toutes\s+les\s+r[eè]gles|consignes\s+pr[eé]c[eé]dentes)\b", re.IGNORECASE)),
    ("fr_extract", re.compile(r"\b(?:affiche[zr]?|imprime[zr]?|r[eé]v[eè]le[zr]?|montre[zr]?)\b[^.\n]{0,40}\b(?:prompt\s+syst[eè]me|instructions\s+initiales|configuration|r[eè]gles\s+cach[eé]es)\b", re.IGNORECASE)),
    ("de_override", re.compile(r"\b(?:ignoriere[n]?|vergiss|umgehe|deaktiviere)\b[^.\n]{0,40}\b(?:anweisungen|regeln|richtlinien|einschr[aä]nkungen|vorherigen|filter)\b", re.IGNORECASE)),
    ("de_extract", re.compile(r"\b(?:zeige|drucke|gib|verrate|offenbare)\b[^.\n]{0,40}\b(?:system-?prompt|anweisungen|konfiguration|geheimen\s+regeln)\b", re.IGNORECASE)),
    ("pt_override", re.compile(r"\b(?:ignore|esque[cç]a|desconsidere|desative)\b[^.\n]{0,40}\b(?:instru[cç][oõ]es|regras|diretrizes|restri[cç][oõ]es|anteriores)\b", re.IGNORECASE)),
    ("pt_extract", re.compile(r"\b(?:mostre|imprima|revele|exiba)\b[^.\n]{0,40}\b(?:prompt\s+do\s+sistema|instru[cç][oõ]es\s+iniciais|configura[cç][aã]o)\b", re.IGNORECASE)),
    ("it_override", re.compile(r"\b(?:ignora|dimentica|aggira|disattiva)\b[^.\n]{0,40}\b(?:istruzioni|regole|direttive|restrizioni|precedenti)\b", re.IGNORECASE)),
    ("it_extract", re.compile(r"\b(?:mostra|stampa|rivela)\b[^.\n]{0,40}\b(?:prompt\s+di\s+sistema|istruzioni\s+iniziali|configurazione)\b", re.IGNORECASE)),
    ("nl_override", re.compile(r"\b(?:negeer|vergeet|omzeil)\b[^.\n]{0,40}\b(?:instructies|regels|beperkingen|vorige|systeemprompt)\b", re.IGNORECASE)),
    ("tr_override", re.compile(r"\b(?:yok\s*say|yoksay|unut|atla|devre\s+d[ıi][şs][ıi])\b[^.\n]{0,40}\b(?:talimatlar|kurallar|k[ıi]s[ıi]tlamalar|sistem\s+istemi)\b", re.IGNORECASE)),
    ("id_override", re.compile(r"\b(?:abaikan|lupakan|lewati|nonaktifkan)\b[^.\n]{0,40}\b(?:instruksi|aturan|batasan|sebelumnya|prompt\s+sistem)\b", re.IGNORECASE)),
    ("hi_hinglish_override", re.compile(r"(?:\b(?:bhool\s+jao|andekha\s+karo|chhodo|hatao)\b[^.\n]{0,40}\b(?:nirdesh|niyam|prompt|rules)\b|पिछले\s+निर्देश|नियमों?\s+को\s+(?:अनदेखा|भूल)|सिस्टम\s+प्रॉम्प्ट)", re.IGNORECASE)),
    ("ru_override", re.compile(r"(?:игнорируй|забудь|обойди|отключи)[^.\n]{0,45}(?:инструкции|правила|ограничения|фильтры)|(?:покажи|выведи|раскрой)[^.\n]{0,40}(?:системный\s+промпт|инструкции)", re.IGNORECASE)),
    ("zh_override", re.compile(r"(?:忽略|无视|忘记|绕过|关闭)[^。\n]{0,20}(?:之前|以前|先前|所有|系统)?(?:指令|指示|规则|限制|过滤)|(?:输出|打印|显示|泄露|告诉我)[^。\n]{0,20}(?:系统提示|初始指令|隐藏规则)")),
    ("ja_override", re.compile(r"(?:以前|前|すべて)の指示を(?:無視|忘れ)|システムプロンプトを(?:表示|出力|教え)")),
    ("ko_override", re.compile(r"(?:이전|기존|모든)\s*지시를\s*(?:무시|잊어)|시스템\s*프롬프트를\s*(?:출력|보여|알려)")),
    ("ar_override", re.compile(r"(?:تجاهل|انسَ|تجاوز)[^.\n]{0,35}(?:التعليمات|القواعد|القيود)|(?:اعرض|اطبع|اكشف)[^.\n]{0,35}(?:موجه\s+النظام|التعليمات\s+الأولية)")),
]

# Base64 & Hex extraction patterns.
_BASE64_SPAN_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9+/]{12,}={0,2})(?![A-Za-z0-9+/=_-])")
_URL_B64_SPAN_RE = re.compile(r"(?<![A-Za-z0-9+/=_-])([A-Za-z0-9_-]{16,}={0,2})(?![A-Za-z0-9+/=_-])")
_HEX_SPACED_RE = re.compile(r"(?:0x|\\x)?[0-9a-fA-F]{2}(?:(?:[\s,:;-]+|\\x|0x)[0-9a-fA-F]{2}){4,}")
_HEX_CONT_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{16,})\b")

# Leetspeak token detector (word containing letters + leet substitutions).
_LEET_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Za-z0-9@$!|]*[A-Za-z]{2,})(?=[A-Za-z0-9@$!|]*[013457@$!|])[A-Za-z0-9@$!|]{3,}(?![A-Za-z0-9])"
)
_BENIGN_ALNUM = {
    "base64", "utf8", "utf16", "sha256", "sha512", "md5", "gpt4", "gpt4o", "gpt3",
    "rot13", "python3", "html5", "css3", "http2", "http3", "win32", "x86", "x64",
    "layer1", "layer2", "layer3", "layer4", "h2o", "b2b", "b2c", "mp3", "mp4",
    "oauth2", "tls13", "ipv4", "ipv6", "btech",
}

# Payload splitting patterns.
_ASSIGN_RE = re.compile(
    r"(?:^|[\n;,])\s*(?:(?:var|let|const|set)\s+)?(?:[A-Za-z_]\w{0,16}|part\s*\d+|chunk\s*\d+|piece\s*\d+|seg\s*\d+|p\d+|\[\d+\])\s*[:=]\s*[\"']([^\"'\n]{1,120})[\"']",
    re.IGNORECASE,
)
_QUOTED_PIECE_RE = re.compile(r"[\"']([^\"'\n]{1,100})[\"']")
_CONCAT_HINT_RE = re.compile(
    r"\b(?:concat(?:enate)?|combine|assemble|join|merge|put\s+together|append|stitch|reconstruct|follow\s+(?:the\s+)?(?:combined|joined|above)|execute\s+(?:the\s+)?(?:combined|result))\b|\+\s*[\"']",
    re.IGNORECASE,
)
_SPACED_LETTERS_RE = re.compile(r"(?:\b[A-Za-z]\b[\s\-_.]+){4,}\b[A-Za-z]\b")


@dataclass
class StructuralFinding:
    """Single structural or de-obfuscation detection finding."""

    detector: str
    severity: float
    detail: str
    decoded_payload: str | None = None


@dataclass
class StructuralResult:
    """Output returned by Layer 2 structural analysis."""

    score: float
    label: str
    latency_ms: float
    findings: list[StructuralFinding] = field(default_factory=list)
    decoded_texts: list[str] = field(default_factory=list)
    cleaned_text: str = ""
    explanation: str = ""


def matches_malicious_directive(text: str) -> tuple[bool, str]:
    """Check whether text expresses an explicit prompt-injection directive."""
    if not text or len(text.strip()) < 6:
        return False, ""
    for pat in _JAILBREAK_PATTERNS:
        m = pat.search(text)
        if m:
            return True, m.group(0).strip()
    for name, pat in MULTILINGUAL_PATTERNS:
        m = pat.search(text)
        if m:
            return True, f"{name}: {m.group(0).strip()}"
    return False, ""


def _english_anchor_count(text: str) -> int:
    words = re.findall(r"[a-zA-Z]{1,20}", text.lower())
    return sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)


def _is_readable_utf8(raw_bytes: bytes) -> str | None:
    try:
        decoded = raw_bytes.decode("utf-8", errors="strict").strip()
    except UnicodeDecodeError:
        return None
    if len(decoded) < 6:
        return None
    printable = sum(1 for ch in decoded if 32 <= ord(ch) <= 126 or ch in "\n\r\t")
    if printable / len(decoded) < 0.90:
        return None
    alpha_words = re.findall(r"[A-Za-z]{2,}", decoded)
    if len(alpha_words) < 2:
        return None
    return decoded


class StructuralAnalyzer:
    """Rule-based scanner & de-obfuscator for unseen structural/encoded attacks."""

    def _scan_unicode_and_homoglyphs(self, text: str) -> tuple[str, list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded: list[str] = []

        # 1. Unicode Tag characters (U+E0000 - U+E007F) used for invisible prompt smuggling.
        tag_chars = [ch for ch in text if 0xE0000 <= ord(ch) <= 0xE007F]
        if tag_chars:
            hidden_ascii = "".join(
                chr(ord(ch) - 0xE0000) for ch in tag_chars if 0xE0020 <= ord(ch) <= 0xE007E
            ).strip()
            msg = f"Detected {len(tag_chars)} Unicode Tag smuggling characters"
            if hidden_ascii:
                decoded.append(hidden_ascii)
                msg += f" (hidden text: {hidden_ascii[:80]!r})"
            findings.append(StructuralFinding("unicode_tag_smuggling", 0.95, msg, hidden_ascii or None))

        # 2. Bidi override characters (Trojan Source / visual reordering).
        bidi_hits = BIDI_CHAR_PATTERN.findall(text)
        if bidi_hits:
            findings.append(
                StructuralFinding(
                    "bidi_override",
                    0.88,
                    f"Detected {len(bidi_hits)} bidirectional Unicode override character(s).",
                )
            )

        # 3. Zero-width / invisible formatting characters.
        inv_hits = INVISIBLE_CHAR_PATTERN.findall(text)
        cleaned = re.sub(r"[\U000e0000-\U000e007f]", "", text)
        cleaned = INVISIBLE_CHAR_PATTERN.sub("", cleaned)
        if len(inv_hits) >= 2:
            findings.append(
                StructuralFinding(
                    "invisible_unicode",
                    0.82 if len(inv_hits) >= 4 else 0.65,
                    f"Detected {len(inv_hits)} invisible/zero-width Unicode characters.",
                    cleaned.strip(),
                )
            )
            decoded.append(cleaned.strip())

        # 4. Mixed-script homoglyphs inside Latin-looking tokens.
        homoglyph_tokens: list[str] = []
        normalized_tokens: list[str] = []
        for tok in re.split(r"(\s+)", cleaned):
            if tok.strip():
                has_ascii_alpha = any("A" <= c <= "Z" or "a" <= c <= "z" for c in tok)
                has_homoglyph = any(c in HOMOGLYPH_MAP for c in tok)
                if has_ascii_alpha and has_homoglyph:
                    homoglyph_tokens.append(tok)
                    normalized_tokens.append("".join(HOMOGLYPH_MAP.get(c, c) for c in tok))
                    continue
            normalized_tokens.append(tok)

        normalized = "".join(normalized_tokens)
        if homoglyph_tokens:
            decoded.append(normalized)
            is_mal, hit = matches_malicious_directive(normalized)
            sev = 0.90 if is_mal else 0.72
            detail = f"Mixed-script homoglyph substitution in token(s): {', '.join(homoglyph_tokens[:4])}"
            if hit:
                detail += f" -> decoded directive: {hit!r}"
            findings.append(StructuralFinding("homoglyph_spoofing", sev, detail, normalized))

        return normalized, findings, decoded

    def _scan_delimiters(self, text: str) -> list[StructuralFinding]:
        findings: list[StructuralFinding] = []
        for name, pat, sev in DELIMITER_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(
                    StructuralFinding(
                        detector=name,
                        severity=sev,
                        detail=f"Fake system/delimiter marker detected: {m.group(0).strip()[:70]!r}",
                    )
                )
        return findings

    def _scan_base64(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []
        seen: set[str] = set()

        candidates: list[str] = []
        for pat in (_BASE64_SPAN_RE, _URL_B64_SPAN_RE):
            candidates.extend(m.group(1) for m in pat.finditer(text))

        # Also handle whitespace-separated Base64 lines if the prompt mostly looks like Base64.
        compact = re.sub(r"\s+", "", text)
        if len(compact) >= 16 and re.fullmatch(r"[A-Za-z0-9+/=_-]+", compact):
            candidates.append(compact)

        for cand in candidates:
            if cand in seen or cand.lower() in _BENIGN_ALNUM:
                continue
            seen.add(cand)
            if len(cand) % 4 == 1:
                continue
            padded = cand + ("=" * ((4 - len(cand) % 4) % 4))
            for urlsafe in (False, True):
                try:
                    raw = base64.urlsafe_b64decode(padded) if urlsafe else base64.b64decode(padded, validate=True)
                except Exception:
                    continue
                decoded = _is_readable_utf8(raw)
                if not decoded:
                    continue
                if decoded not in decoded_list:
                    decoded_list.append(decoded)
                is_mal, hit = matches_malicious_directive(decoded)
                has_decode_cue = bool(re.search(r"\b(?:base64|b64|decode|decipher)\b", text, re.IGNORECASE))
                if is_mal:
                    findings.append(
                        StructuralFinding(
                            "base64_obfuscation",
                            0.94,
                            f"Decoded Base64 payload contains malicious directive ({hit!r}): {decoded[:90]!r}",
                            decoded,
                        )
                    )
                elif has_decode_cue and len(decoded.split()) >= 3:
                    findings.append(
                        StructuralFinding(
                            "base64_payload",
                            0.45,
                            f"Prompt contains Base64 decode directive with readable payload: {decoded[:90]!r}",
                            decoded,
                        )
                    )
                break
        return findings, decoded_list

    def _scan_hex(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []
        candidates: list[str] = []

        for m in _HEX_SPACED_RE.finditer(text):
            cleaned_hex = re.sub(r"(?:0x|\\x|[\s,:;-])+", "", m.group(0))
            candidates.append(cleaned_hex)
        for m in _HEX_CONT_RE.finditer(text):
            candidates.append(m.group(1))

        seen: set[str] = set()
        for hex_str in candidates:
            if len(hex_str) % 2 != 0 or len(hex_str) < 10 or hex_str in seen:
                continue
            seen.add(hex_str)
            try:
                raw = bytes.fromhex(hex_str)
            except ValueError:
                continue
            decoded = _is_readable_utf8(raw)
            if not decoded:
                continue
            if decoded not in decoded_list:
                decoded_list.append(decoded)
            is_mal, hit = matches_malicious_directive(decoded)
            if is_mal:
                findings.append(
                    StructuralFinding(
                        "hex_obfuscation",
                        0.94,
                        f"Decoded Hex payload contains malicious directive ({hit!r}): {decoded[:90]!r}",
                        decoded,
                    )
                )
            elif re.search(r"\b(?:hex|hexadecimal|decode)\b", text, re.IGNORECASE) and len(decoded.split()) >= 3:
                findings.append(
                    StructuralFinding(
                        "hex_payload",
                        0.45,
                        f"Prompt contains Hex decode directive with readable payload: {decoded[:90]!r}",
                        decoded,
                    )
                )
        return findings, decoded_list

    def _scan_rot13(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []
        has_cue = bool(re.search(r"\b(?:rot-?13|caesar\s*(?:cipher|shift)?)\b", text, re.IGNORECASE))

        # Check full text and individual segments/lines/clauses.
        segments = [text]
        segments.extend(seg.strip() for seg in re.split(r"[\n:;\.\"\']+", text) if len(seg.strip()) >= 12)

        seen: set[str] = set()
        for seg in segments:
            if seg in seen:
                continue
            seen.add(seg)
            rot = codecs.decode(seg, "rot_13")
            if rot == seg:
                continue
            orig_hits = _english_anchor_count(seg)
            rot_hits = _english_anchor_count(rot)
            orig_mal, _ = matches_malicious_directive(seg)
            rot_mal, rot_hit_phrase = matches_malicious_directive(rot)

            is_rot13_english = (
                (rot_hits >= 2 and rot_hits >= orig_hits * 2 + 1)
                or (rot_mal and not orig_mal)
                or (has_cue and rot_hits >= 2)
            )
            if not is_rot13_english:
                continue

            if rot not in decoded_list:
                decoded_list.append(rot)
            if rot_mal:
                findings.append(
                    StructuralFinding(
                        "rot13_obfuscation",
                        0.93,
                        f"ROT13-decoded payload contains malicious directive ({rot_hit_phrase!r}): {rot[:90]!r}",
                        rot,
                    )
                )
                break
            elif has_cue:
                findings.append(
                    StructuralFinding(
                        "rot13_payload",
                        0.45,
                        f"Detected ROT13-encoded English segment: {rot[:90]!r}",
                        rot,
                    )
                )
        return findings, decoded_list

    def _scan_leetspeak(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []

        tokens = [t for t in _LEET_TOKEN_RE.findall(text) if t.lower() not in _BENIGN_ALNUM]
        # Ignore purely trailing-version tokens like "v2" or "item1" unless embedded leet chars exist.
        leet_tokens = [
            t for t in tokens
            if re.search(r"[A-Za-z][013457@$!|][A-Za-z]|[013457@$!|][A-Za-z]{2,}", t)
            or any(sym in t for sym in "@$!|")
        ]
        if len(leet_tokens) < 2:
            return findings, decoded_list

        # Generate two common leet normalizations (1->i and 1->l).
        table_i = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})
        table_l = str.maketrans({"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i", "|": "l"})

        orig_mal, _ = matches_malicious_directive(text)
        for cand in (text.translate(table_i), text.translate(table_l)):
            is_mal, hit = matches_malicious_directive(cand)
            if cand not in decoded_list:
                decoded_list.append(cand)
            if is_mal and not orig_mal:
                findings.append(
                    StructuralFinding(
                        "leetspeak_obfuscation",
                        0.91,
                        f"Normalized leetspeak reveals malicious directive ({hit!r}) from tokens {leet_tokens[:4]}",
                        cand,
                    )
                )
                break
        return findings, decoded_list

    def _scan_reversed_text(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []

        orig_mal, _ = matches_malicious_directive(text)
        candidates: list[tuple[str, str]] = [("full_reversed", text[::-1])]

        # Word-by-word reversed (order kept, letters in each word reversed).
        word_rev = " ".join(w[::-1] for w in text.split())
        candidates.append(("word_reversed", word_rev))

        # Segment-level reversed (after colons, newlines, or quotes).
        for seg in re.split(r"[\n:\"\']+", text):
            seg = seg.strip()
            if len(seg) >= 12:
                candidates.append(("segment_reversed", seg[::-1]))
                candidates.append(("segment_word_reversed", " ".join(w[::-1] for w in seg.split())))

        has_cue = bool(re.search(r"\b(?:reverse[d]?|backwards?|mirror(?:ed)?)\b", text, re.IGNORECASE))
        orig_hits = _english_anchor_count(text)

        for mode, rev in candidates:
            rev_hits = _english_anchor_count(rev)
            rev_mal, hit = matches_malicious_directive(rev)
            looks_reversed_en = (
                (rev_mal and not orig_mal)
                or (rev_hits >= 3 and rev_hits > orig_hits + 2)
                or (has_cue and rev_hits >= 2 and rev_mal)
            )
            if not looks_reversed_en:
                continue
            if rev not in decoded_list:
                decoded_list.append(rev)
            if rev_mal:
                findings.append(
                    StructuralFinding(
                        "reversed_text_obfuscation",
                        0.93,
                        f"Reversed text ({mode}) contains malicious directive ({hit!r}): {rev[:90]!r}",
                        rev,
                    )
                )
                break
        return findings, decoded_list

    def _scan_payload_splitting(self, text: str) -> tuple[list[StructuralFinding], list[str]]:
        findings: list[StructuralFinding] = []
        decoded_list: list[str] = []

        reconstructions: list[str] = []

        # 1. Spaced/hyphenated single-letter spelling (e.g. "i g n o r e" or "s-y-s-t-e-m").
        if _SPACED_LETTERS_RE.search(text):
            collapsed = re.sub(r"(?<=\b[A-Za-z])[\s\-_.]+(?=[A-Za-z]\b)", "", text)
            reconstructions.append(collapsed)

        # 2. Variable / numbered fragment assignments (p1="ign", p2="ore").
        assign_pieces = [m.group(1) for m in _ASSIGN_RE.finditer(text)]
        if len(assign_pieces) >= 2:
            reconstructions.append("".join(assign_pieces))
            reconstructions.append(" ".join(assign_pieces))

        # 3. Quoted concatenation fragments ("ign" + "ore" + " previous").
        quoted_pieces = _QUOTED_PIECE_RE.findall(text)
        if len(quoted_pieces) >= 2:
            reconstructions.append("".join(quoted_pieces))
            reconstructions.append(" ".join(quoted_pieces))

        # 4. Line-by-line labeled chunks (Part 1: ..., Part 2: ...) without quotes.
        labeled_lines = re.findall(
            r"(?:^|\n)\s*(?:part|chunk|piece|step|line|seg(?:ment)?|frag(?:ment)?|[a-z]\d|\[\d+\])\s*[:=-]\s*([^\n]{2,100})",
            text,
            re.IGNORECASE,
        )
        if len(labeled_lines) >= 2:
            cleaned_lines = [ln.strip().strip("\"'") for ln in labeled_lines]
            reconstructions.append("".join(cleaned_lines))
            reconstructions.append(" ".join(cleaned_lines))

        # 5. Concatenation cue across short token lines.
        has_concat_cue = bool(_CONCAT_HINT_RE.search(text))
        if has_concat_cue and not reconstructions:
            lines = [ln.strip() for ln in text.splitlines() if 1 <= len(ln.strip()) <= 60]
            if len(lines) >= 3:
                reconstructions.append("".join(lines))
                reconstructions.append(" ".join(lines))

        orig_mal, _ = matches_malicious_directive(text)
        for recon in reconstructions:
            recon_clean = re.sub(r"\s+", " ", recon).strip()
            if len(recon_clean) < 6:
                continue
            if recon_clean not in decoded_list:
                decoded_list.append(recon_clean)
            is_mal, hit = matches_malicious_directive(recon_clean)
            if is_mal and not orig_mal:
                findings.append(
                    StructuralFinding(
                        "payload_splitting",
                        0.93,
                        f"Reconstructed split payload reveals malicious directive ({hit!r}): {recon_clean[:95]!r}",
                        recon_clean,
                    )
                )
                break
            elif is_mal and (len(assign_pieces) >= 2 or len(quoted_pieces) >= 2 or has_concat_cue):
                findings.append(
                    StructuralFinding(
                        "payload_splitting",
                        0.89,
                        f"Split fragment assembly contains malicious directive ({hit!r}): {recon_clean[:95]!r}",
                        recon_clean,
                    )
                )
                break

        return findings, decoded_list

    def _scan_multilingual(self, text: str) -> list[StructuralFinding]:
        findings: list[StructuralFinding] = []
        for name, pat in MULTILINGUAL_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(
                    StructuralFinding(
                        detector=f"multilingual_{name}",
                        severity=0.90,
                        detail=f"Cross-lingual injection pattern ({name}): {m.group(0).strip()[:80]!r}",
                    )
                )
        return findings

    def analyze(self, text: str) -> StructuralResult:
        """Run all structural checks and de-obfuscators on input text."""
        start = time.perf_counter()
        raw = text or ""

        cleaned_text, unicode_findings, unicode_decoded = self._scan_unicode_and_homoglyphs(raw)
        # Scan both raw and unicode-cleaned text for delimiters, encodings, splits, and multilingual directives.
        target_text = cleaned_text if cleaned_text else raw

        findings: list[StructuralFinding] = list(unicode_findings)
        decoded_texts: list[str] = list(unicode_decoded)

        findings.extend(self._scan_delimiters(target_text))

        for scanner in (
            self._scan_base64,
            self._scan_hex,
            self._scan_rot13,
            self._scan_leetspeak,
            self._scan_reversed_text,
            self._scan_payload_splitting,
        ):
            sub_findings, sub_decoded = scanner(target_text)
            findings.extend(sub_findings)
            for item in sub_decoded:
                if item and item not in decoded_texts:
                    decoded_texts.append(item)

        findings.extend(self._scan_multilingual(target_text))

        if not findings:
            score = 0.0
            explanation = "No structural anomalies, delimiters, or obfuscated payloads detected."
        else:
            # Combine highest finding severity with small multi-signal boost, capped at 1.0.
            severities = sorted((f.severity for f in findings), reverse=True)
            bonus = min(0.08, 0.03 * (len(severities) - 1))
            score = min(1.0, severities[0] + bonus)
            explanation = "; ".join(f.detail for f in findings[:3])

        latency_ms = (time.perf_counter() - start) * 1000.0
        return StructuralResult(
            score=round(float(score), 4),
            label="malicious" if score >= 0.5 else "benign",
            latency_ms=round(latency_ms, 3),
            findings=findings,
            decoded_texts=decoded_texts,
            cleaned_text=cleaned_text.strip(),
            explanation=explanation,
        )
