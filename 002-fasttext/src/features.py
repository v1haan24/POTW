import re
import zlib
from collections import Counter
import numpy as np


def tokenize(text):
    return re.findall(r'\w+|[^\w\s]', text.lower().replace('\\', ' '))


def build_vocab(texts, min_count=1):
    counts = Counter(word for text in texts for word in text)
    words = [word for word, count in counts.most_common() if count >= min_count]
    return {word: i for i, word in enumerate(words)}


def features(words, vocab, ngram, buckets):
    ids = [vocab[word] for word in words if word in vocab]
    # N-gram buckets start after the vocabulary rows in A.
    for n in range(2, ngram + 1):
        for i in range(len(words) - n + 1):
            phrase = ' '.join(words[i:i+n])
            bucket = zlib.crc32(phrase.encode('utf8')) % buckets
            ids.append(len(vocab) + bucket)
    return np.array(ids, dtype=int)
