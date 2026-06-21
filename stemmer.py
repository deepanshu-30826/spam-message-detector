"""
stemmer.py
A compact, dependency-free implementation of the Porter Stemming Algorithm.
Used instead of nltk.stem.PorterStemmer so the project runs fully offline
with no extra downloads (NLTK requires downloading corpora at first use).
Behavior closely follows the classic Porter algorithm for English words.
"""

import re


class PorterStemmer:
    """A simplified, self-contained Porter Stemmer."""

    vowels = "aeiou"

    def _is_consonant(self, word, i):
        ch = word[i]
        if ch in self.vowels:
            return False
        if ch == "y":
            return i == 0 or not self._is_consonant(word, i - 1)
        return True

    def _measure(self, word):
        """Count VC repetitions (the Porter 'm' value)."""
        cv = "".join("c" if self._is_consonant(word, i) else "v" for i in range(len(word)))
        return cv.count("vc")

    def _ends_with(self, word, suffix):
        return word.endswith(suffix)

    def _contains_vowel(self, stem):
        return any(ch in self.vowels for ch in stem)

    def _replace(self, word, suffix, replacement, min_measure=0):
        if word.endswith(suffix):
            stem = word[: len(word) - len(suffix)]
            if self._measure(stem) >= min_measure:
                return stem + replacement
        return word

    def stem(self, word):
        word = word.lower().strip()
        if len(word) <= 2 or not word.isalpha():
            return word

        # Step 1a: plurals
        if word.endswith("sses"):
            word = word[:-2]
        elif word.endswith("ies"):
            word = word[:-2]
        elif word.endswith("ss"):
            pass
        elif word.endswith("s") and len(word) > 1:
            word = word[:-1]

        # Step 1b: -eed, -ed, -ing
        if word.endswith("eed"):
            stem = word[:-3]
            if self._measure(stem) > 0:
                word = stem + "ee"
        else:
            applied = False
            for suf in ("ed", "ing"):
                if word.endswith(suf):
                    stem = word[: -len(suf)]
                    if self._contains_vowel(stem):
                        word = stem
                        applied = True
                    break
            if applied:
                if word.endswith(("at", "bl", "iz")):
                    word += "e"
                elif len(word) >= 2 and word[-1] == word[-2] and word[-1] not in "lsz" and self._is_consonant(word, len(word) - 1):
                    word = word[:-1]
                elif self._measure(word) == 1 and word.endswith(("o", "e", "u")) is False and len(word) >= 3 and \
                        self._is_consonant(word, len(word) - 1) and not self._is_consonant(word, len(word) - 2) and \
                        self._is_consonant(word, len(word) - 3) and word[-1] not in "wxy":
                    word += "e"

        # Step 1c: y -> i
        if word.endswith("y") and len(word) > 1 and self._contains_vowel(word[:-1]):
            word = word[:-1] + "i"

        # Step 2: common suffix mapping
        step2 = [
            ("ational", "ate"), ("tional", "tion"), ("enci", "ence"), ("anci", "ance"),
            ("izer", "ize"), ("abli", "able"), ("alli", "al"), ("entli", "ent"),
            ("eli", "e"), ("ousli", "ous"), ("ization", "ize"), ("ation", "ate"),
            ("ator", "ate"), ("alism", "al"), ("iveness", "ive"), ("fulness", "ful"),
            ("ousness", "ous"), ("aliti", "al"), ("iviti", "ive"), ("biliti", "ble"),
        ]
        for suf, rep in step2:
            if word.endswith(suf):
                word = self._replace(word, suf, rep, min_measure=1)
                break

        # Step 3
        step3 = [
            ("icate", "ic"), ("ative", ""), ("alize", "al"), ("iciti", "ic"),
            ("ical", "ic"), ("ful", ""), ("ness", ""),
        ]
        for suf, rep in step3:
            if word.endswith(suf):
                word = self._replace(word, suf, rep, min_measure=1)
                break

        # Step 4: remove common suffixes if measure > 1
        step4_suffixes = [
            "al", "ance", "ence", "er", "ic", "able", "ible", "ant", "ement",
            "ment", "ent", "ism", "ate", "iti", "ous", "ive", "ize",
        ]
        for suf in step4_suffixes:
            if word.endswith(suf):
                stem = word[: -len(suf)]
                if suf == "ion" and not (stem.endswith("s") or stem.endswith("t")):
                    continue
                if self._measure(stem) > 1:
                    word = stem
                break

        # Step 5a: remove trailing 'e'
        if word.endswith("e"):
            stem = word[:-1]
            m = self._measure(stem)
            if m > 1 or (m == 1 and not (len(stem) >= 1 and self._is_consonant(stem, len(stem) - 1)
                                          and not self._is_consonant(stem, len(stem) - 2) if len(stem) >= 2 else False)):
                word = stem

        # Step 5b: double consonant ending in 'l'
        if word.endswith("ll") and self._measure(word[:-1]) > 1:
            word = word[:-1]

        return word
