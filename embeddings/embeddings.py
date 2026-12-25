import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# DataLoader ----------------------------------------------------
class SlidingWindowDataset(Dataset):
    def __init__(self, token_ids: list[int], context_length: int, stride: int):
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []

        for i in range(0, len(token_ids) - context_length, stride):
            input_chunk = token_ids[i : i + context_length]
            target_chunk = token_ids[i + 1 : i + 1 + context_length]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[index], self.target_ids[index]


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
