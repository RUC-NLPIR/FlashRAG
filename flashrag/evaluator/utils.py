import re
import string
import unicodedata


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        # Also drop non-ASCII punctuation (Arabic ، ؟ « », CJK 。，、 etc.), otherwise
        # "北京。" never matches "北京"
        return "".join(
            ch for ch in text if ch not in exclude and not unicodedata.category(ch).startswith("P")
        )

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

