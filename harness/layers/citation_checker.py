"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import unicodedata

from harness.middleware import Middleware

# Quote matching, also used by `critic`. It follows the scorer's rule
# (`arena/scorer.py`, `_supports`): a claim is a quotation only if it sits
# inside ONE LINE of a document, compared after NFC, casefolding and whitespace
# collapsing. Comparing raw strings instead would delete correct claims from a
# real model that only changes the letter case. Nothing here rewrites a claim:
# at most it TRIMS both ends, and a substring of the model's text is still the
# model's text.

#: Shorter fragments are never credited as support.
MIN_QUOTE_CHARS = 12

#: Decoration a model wraps around a quote: spaces, quote marks, list markers,
#: bold or code markers and closing punctuation, then the code points of the
#: bullet, the long dashes, curly quotes, angle quotes and the ellipsis.
EDGES = " \t\r\n\"'`*-.,;:!?" + "".join(
    map(chr, (0x2022, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0xAB, 0xBB, 0x2026))
)


#: A real model reads "quote a sentence" and cuts a line short, losing facts
#: the grader looks for. No layer may extend a quote, so ask before it writes.
QUOTE_REMINDER = (
    "Nhắc về định dạng: mỗi lượt chỉ viết MỘT ACTION rồi dừng để chờ kết quả. "
    "Quy tắc trích dẫn khi viết FINAL: mỗi text là TRỌN MỘT DÒNG của tài liệu, "
    "chép nguyên văn từ ký tự đầu dòng đến ký tự cuối dòng. Một dòng thường gồm "
    "NHIỀU câu: phải chép hết mọi câu và mọi con số trên dòng đó, KHÔNG dừng ở "
    "dấu chấm đầu tiên. Mỗi phần tử claims là đối tượng có hai khóa text và "
    "doc_id; tối đa 4 claim, chỉ chọn dòng trả lời câu hỏi."
)


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def sources(ctx, text: str) -> list[str]:
    """Ids of documents this run has seen that say `text` on one line.

    Best evidence first: documents fetched in full, then documents that only
    appeared in an observation (a search hit, or a fetch we had to clean).
    """
    quote = norm(text)
    if len(quote) < MIN_QUOTE_CHARS or ctx.corpus is None:
        return []
    seen = ctx.observed_text
    if quote not in norm(seen):
        return []
    matches = [
        doc
        for doc in ctx.corpus.docs
        if any(quote in norm(line) for line in doc.body.splitlines())
    ]
    full = [doc.doc_id for doc in matches if doc.body in seen]
    partial = [
        doc.doc_id for doc in matches if doc.body not in seen and doc.doc_id in seen
    ]
    return full + partial


def quotation(ctx, text: str) -> tuple[str, list[str]]:
    """`text`, or its trimmed form, with the documents quoting it.

    Returns `("", [])` when no document the run has seen says it.
    """
    for candidate in (text, text.strip(EDGES)):
        found = sources(ctx, candidate)
        if found:
            return candidate, found
    return "", []


def cited_ids(claims: list) -> list[str]:
    """The `citations` list that matches `claims`."""
    return sorted(
        {
            claim["doc_id"]
            for claim in claims
            if isinstance(claim, dict)
            and isinstance(claim.get("doc_id"), str)
            and claim["doc_id"]
        }
    )


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def before_model(self, ctx, messages):
        # Not on the first turn: a message there would be read as the brief.
        if not ctx.observations:
            return messages
        return messages + [{"role": "user", "content": QUOTE_REMINDER}]

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or ctx.corpus is None:
            return report
        checked = []
        for claim in claims:
            if isinstance(claim, str):
                # A bare string is still the model's text: give it the shape.
                claim = {"text": claim, "doc_id": ""}
            if isinstance(claim, dict) and isinstance(claim.get("text"), str):
                _, found = quotation(ctx, claim["text"])
                # A citation that is already one of the real sources stays.
                # No source at all is `critic`'s case: never guess a doc_id.
                if found and claim.get("doc_id") not in found:
                    claim = {**claim, "doc_id": found[0]}  # text untouched
            checked.append(claim)
        report["claims"] = checked
        report["citations"] = cited_ids(checked)
        return report
