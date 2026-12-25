import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# DataLoader ----------------------------------------------------
class SlidingWindowDataset(Dataset):
    def __init__(self, token_ids: list[int], context_length: int, stride: int):
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.context_length = context_length
        self.stride = stride
        self.num_samples = len(range(0, len(self.tokens) - context_length, stride))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.num_samples
        if index < 0 or index >= self.num_samples:
            raise IndexError(f"index {index} out of range for dataset of length {self.num_samples}")
        start = index * self.stride
        input_chunk = self.tokens[start : start + self.context_length]
        target_chunk = self.tokens[start + 1 : start + 1 + self.context_length]
        return input_chunk, target_chunk


# Assumed input: token_ids from tokenizer.encode()
def create_dataloader(
    token_ids: list[int],
    context_length: int,
    batch_size: int,
    stride: int,
    drop_last: bool = True,
    shuffle: bool = True,
) -> DataLoader:
    dataset = SlidingWindowDataset(token_ids, context_length, stride)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
    )


# Embeddings ----------------------------------------------------
class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(vocab_size, embed_dim) * 0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]  # (B, T, D)


class PositionEmbedding(nn.Module):
    def __init__(self, context_length: int, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(context_length, embed_dim) * 0.02)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        seq_length = token_ids.shape[1]
        positions = torch.arange(seq_length, device=token_ids.device)
        return self.weight[positions]  # (T, D)


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size: int, context_length: int, embed_dim: int):
        super().__init__()
        self.token_embedding = TokenEmbedding(vocab_size, embed_dim)
        self.position_embedding = PositionEmbedding(context_length, embed_dim)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(token_ids) + self.position_embedding(token_ids)  # (B, T, D)
