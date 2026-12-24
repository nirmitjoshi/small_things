import regex

PRE_TOKEN_REGEX = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    new_ids = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            new_ids.append(new_id)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids


class Tokenizer:
    def __init__(self, special_tokens: list[str] | None = None):
        self.special_tokens = special_tokens or []
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges: dict[tuple[int, int], int] = {}
        self.special_token_ids: dict[str, int] = {}
        for st in self.special_tokens:
            st_id = len(self.vocab)
            self.vocab[st_id] = st.encode("utf-8")
            self.special_token_ids[st] = st_id

    def train(self, path: str, vocab_size: int):
        with open(path, "r", encoding="utf-8") as f:
            corpus = f.read()

        if self.special_tokens:
            pattern = "|".join(regex.escape(st) for st in self.special_tokens)
            chunks = regex.split(pattern, corpus)
        else:
            chunks = [corpus]

        tokens = []
        for chunk in chunks:
            for token in regex.finditer(PRE_TOKEN_REGEX, chunk):
                tokens.append(list(token.group().encode("utf-8")))

        num_merges = vocab_size - len(self.vocab)
        for _ in range(num_merges):
            pair_freq: dict[tuple[int, int], int] = {}
            for token in tokens:
                for pair in zip(token, token[1:]):
                    pair_freq[pair] = pair_freq.get(pair, 0) + 1

            if not pair_freq:
                break

            max_tuple = max(pair_freq, key=lambda p: pair_freq[p])
            new_id = len(self.vocab)
            self.vocab[new_id] = self.vocab[max_tuple[0]] + self.vocab[max_tuple[1]]
            self.merges[max_tuple] = new_id

            tokens = [merge(token, max_tuple, new_id) for token in tokens]

    def encode(self, text: str) -> list[int]:
        if self.special_token_ids:
            pattern = "(" + "|".join(regex.escape(st) for st in self.special_token_ids) + ")"
            parts = regex.split(pattern, text)
        else:
            parts = [text]

        encoded = []
        for part in parts:
            if part in self.special_token_ids:
                encoded.append(self.special_token_ids[part])
            else:
                for match in regex.finditer(PRE_TOKEN_REGEX, part):
                    chunk = list(match.group().encode("utf-8"))
                    for pair, new_id in self.merges.items():
                        chunk = merge(chunk, pair, new_id)
                    encoded.extend(chunk)

        return encoded

    def decode(self, ids: list[int]) -> str:
        raw_bytes = b"".join(self.vocab[i] for i in ids)
        return raw_bytes.decode("utf-8", errors="replace")
