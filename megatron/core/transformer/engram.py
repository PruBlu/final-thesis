import torch
import torch.nn as nn


def hash_bigram(input_ids, num_slots):
    prev = torch.roll(input_ids, shifts=1, dims=1)
    prev[:, 0] = 0
    keys = (prev * 1000003 + input_ids) % num_slots
    return keys.long()


class EngramMemory(nn.Module):
    def __init__(
        self,
        hidden_size,
        num_slots=2_000_000,
        alpha_init=0.0,
    ):
        super().__init__()

        self.num_slots = num_slots

        self.table = nn.Embedding(num_slots, hidden_size)
        nn.init.normal_(self.table.weight, std=0.02)

        self.gate = nn.Linear(hidden_size, 1)

        self.alpha = nn.Parameter(torch.tensor(alpha_init))

    def forward(self, input_ids, hidden_states):
        """
        input_ids: [B, S]
        hidden_states: [B, S, H] or [S, B, H]
        """

        # Megatron often uses [S, B, H]
        is_seq_first = False
        if hidden_states.dim() == 3 and hidden_states.shape[0] == input_ids.shape[1]:
            is_seq_first = True
            hidden_states_bsh = hidden_states.transpose(0, 1).contiguous()
        else:
            hidden_states_bsh = hidden_states

        keys = hash_bigram(input_ids, self.num_slots)  # [B, S]

        mem = self.table(keys)  # [B, S, H]
        mem = mem.to(dtype=hidden_states_bsh.dtype, device=hidden_states_bsh.device)

        gate = torch.sigmoid(self.gate(hidden_states_bsh))
        gate = gate.to(dtype=hidden_states_bsh.dtype)

        alpha = self.alpha.to(dtype=hidden_states_bsh.dtype)

        output = hidden_states_bsh + alpha * gate * mem

        if is_seq_first:
            output = output.transpose(0, 1).contiguous()

        return output