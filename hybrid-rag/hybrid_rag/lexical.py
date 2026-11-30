"""A small, inspectable BM25 inverted index with positive (Lucene-style) IDF."""

from collections import Counter, defaultdict
import math
import re
import unicodedata

STOPWORDS = set("a an and are as at be by can could do does for from how i in is it me my of on or our that the their this to was we what when where which who why will with would you your".split())


# Joined codes such as "cs301" -> "cs-301" (applied after casefolding).
_JOINED_CODE = re.compile(r"\b([^\W\d_]+)(\d+)\b")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")
_TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+(?:-[^\W_]+)*")
CODE = re.compile(r"[^\W\d_]+-\d+")


def tokenize(text: str) -> list[str]:
    """Lowercase terms without stop words; codes and decimals stay whole.

    CS-301, CS301 and cs301 all become the term "cs-301". A spaced form such as
    "CS 301" stays two terms here; merge_codes joins it only when the index knows
    the code, so "WEEK 8" or "GPA 3" is never turned into a fake code. Decimals
    ("2.5") and thousands ("1,200" -> "1200") stay single terms.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _JOINED_CODE.sub(r"\1-\2", _THOUSANDS.sub("", text))
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS]


def merge_codes(terms: list[str], vocabulary) -> list[str]:
    """Join adjacent word + number terms ("cs", "301") into a code the vocabulary knows.

    Only codes present in the vocabulary are joined, so "week 12" stays two terms.
    Applied to questions; documents should write codes with a hyphen (CS-301).
    """
    merged, i = [], 0
    while i < len(terms):
        if i + 1 < len(terms) and terms[i + 1].isdigit() and not any(c.isdigit() for c in terms[i]):
            code = f"{terms[i]}-{terms[i + 1]}"
            if code in vocabulary:
                merged.append(code)
                i += 2
                continue
        merged.append(terms[i])
        i += 1
    return merged


def query_codes(question: str, vocabulary) -> set[str]:
    """Policy codes in a question, including lowercase spaced forms the vocabulary knows."""
    return {t for t in merge_codes(tokenize(question), vocabulary) if CODE.fullmatch(t)}


class BM25:
    def __init__(self, lengths, postings, k1=1.2, b=0.75):
        if not lengths or sum(lengths) == 0:
            raise ValueError("BM25 requires a nonempty tokenized corpus.")
        self.lengths, self.postings, self.k1, self.b = lengths, postings, k1, b
        self.average_length = sum(lengths) / len(lengths)

    @classmethod
    def build(cls, texts):
        lengths, postings = [], defaultdict(list)
        for index, text in enumerate(texts):
            terms = tokenize(text)
            lengths.append(len(terms))
            for term, count in Counter(terms).items():
                postings[term].append([index, count])
        return cls(lengths, dict(postings))

    def query_terms(self, query: str) -> list[str]:
        return merge_codes(tokenize(query), self.postings)

    def scores(self, query: str) -> list[float]:
        n = len(self.lengths)
        scores = [0.0] * n
        for term in set(self.query_terms(query)):
            matches = self.postings.get(term, [])
            idf = math.log(1 + (n - len(matches) + 0.5) / (len(matches) + 0.5))
            for index, frequency in matches:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length)
                scores[index] += idf * frequency * (self.k1 + 1) / (frequency + norm)
        return scores

    def to_dict(self):
        return {"lengths": self.lengths, "postings": self.postings, "k1": self.k1, "b": self.b}
