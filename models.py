import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class TFN(nn.Module):
    """Baseline A: A standard Decoder-only Transformer."""
    def __init__(self, input_dim=8, d_model=256, nhead=8, num_layers=3, dropout=0.1):
        super(TFN, self).__init__()
        self.d_model = d_model
        self.embedding = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        decoder_layers = nn.TransformerDecoderLayer(d_model, nhead, dim_feedforward=d_model*4, dropout=dropout, batch_first=True, norm_first=True)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layers, num_layers)
        self.output_head = nn.Linear(d_model, input_dim)

    def forward(self, src, memory_mask=None):
        # src shape: (batch_size, seq_len, input_dim)
        src_embedded = self.embedding(src) * math.sqrt(self.d_model)
        src_pos = self.pos_encoder(src_embedded)
        
        # The memory argument for TransformerDecoder is the encoder output.
        # In a decoder-only setup, we use the source itself as memory.
        # A causal mask is needed to prevent attending to future positions.
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(src.size(1)).to(src.device)
        
        output = self.transformer_decoder(tgt=src_pos, memory=src_pos, tgt_mask=tgt_mask, memory_mask=memory_mask)
        prediction = self.output_head(output)
        return prediction

class TFN_Aux(TFN):
    """Baseline B: TFN with an auxiliary probe head to predict g."""
    def __init__(self, *args, **kwargs):
        super(TFN_Aux, self).__init__(*args, **kwargs)
        self.probe_head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, 1)
        )

    def forward(self, src, memory_mask=None):
        src_embedded = self.embedding(src) * math.sqrt(self.d_model)
        src_pos = self.pos_encoder(src_embedded)
        tgt_mask = nn.Transformer.generate_square_subsequent_mask(src.size(1)).to(src.device)
        
        hidden_states = self.transformer_decoder(tgt=src_pos, memory=src_pos, tgt_mask=tgt_mask, memory_mask=memory_mask)
        
        # State prediction
        state_prediction = self.output_head(hidden_states)
        
        # g prediction from mean-pooled hidden states
        mean_hidden = hidden_states.mean(dim=1)
        g_prediction = self.probe_head(mean_hidden)
        
        return state_prediction, g_prediction

class GNN(nn.Module):
    """Baseline C: An Interaction Network (GNN)."""
    def __init__(self, node_in_dim=2, edge_in_dim=3, hidden_dim=128, out_dim=2):
        super(GNN, self).__init__()
        edge_model_in_dim = 2 * node_in_dim + edge_in_dim
        self.edge_model = nn.Sequential(
            nn.Linear(edge_model_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        node_model_in_dim = hidden_dim + node_in_dim
        self.node_model = nn.Sequential(
            nn.Linear(node_model_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim) # Predicts acceleration (2D vector)
        )

    def forward(self, state):
        # state shape: (batch_size, seq_len, 8)
        # GNN operates on a single time step
        s = state[:, -1, :] # Use the last state in the sequence
        
        # Deconstruct state vector
        v1 = s[:, 2:4]
        v2 = s[:, 6:8]
        p1 = s[:, 0:2]
        p2 = s[:, 4:6]
        
        # Node features
        node_feats = torch.stack([v1, v2], dim=1) # (batch, 2_nodes, 2_node_dim)

        # Edge features
        delta_p = p2 - p1
        r_sq = (delta_p**2).sum(dim=1, keepdim=True)
        
        edge_feats_12 = torch.cat([delta_p, r_sq], dim=1)
        edge_feats_21 = torch.cat([-delta_p, r_sq], dim=1)
        
        # Message passing
        msg_12_input = torch.cat([v1, v2, edge_feats_12], dim=1)
        force_on_2_from_1 = self.edge_model(msg_12_input) # "Force" on 2 from 1
        
        msg_21_input = torch.cat([v2, v1, edge_feats_21], dim=1)
        force_on_1_from_2 = self.edge_model(msg_21_input) # "Force" on 1 from 2
        
        # Node update (predict acceleration)
        # The input to update a node is its own features and the SUM of incoming messages (forces)
        accel_1_input = torch.cat([v1, force_on_1_from_2], dim=1)
        accel_1 = self.node_model(accel_1_input)
        
        accel_2_input = torch.cat([v2, force_on_2_from_1], dim=1)
        accel_2 = self.node_model(accel_2_input)
        
        return torch.cat([accel_1, accel_2], dim=1) # (batch, 4_dims)

class SlotAttention(nn.Module):
    """Slot Attention module."""
    def __init__(self, num_slots, input_dim, slot_dim, iters=3, eps=1e-8, hidden_dim=128):
        super().__init__()
        self.num_slots = num_slots
        self.iters = iters
        self.eps = eps
        self.slot_dim = slot_dim

        self.to_k = nn.Linear(input_dim, slot_dim)
        self.to_v = nn.Linear(input_dim, slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim)

        self.gru = nn.GRUCell(slot_dim, slot_dim)

        self.mlp = nn.Sequential(
            nn.Linear(slot_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, slot_dim)
        )
        self.norm_input = nn.LayerNorm(input_dim)
        self.norm_slots = nn.LayerNorm(slot_dim)
        self.norm_pre_ff = nn.LayerNorm(slot_dim)

        # Initialize slots randomly
        self.slots_mu = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))

    def forward(self, x):
        b, n, d = x.shape
        # Initialize slots
        mu = self.slots_mu.expand(b, self.num_slots, -1)
        sigma = self.slots_log_sigma.exp().expand(b, self.num_slots, -1)
        slots = mu + sigma * torch.randn_like(mu)

        x = self.norm_input(x)
        k, v = self.to_k(x), self.to_v(x)

        for _ in range(self.iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots)

            dots = torch.einsum('bid,bjd->bij', q, k) / (self.slot_dim ** 0.5)
            attn = dots.softmax(dim=1) + self.eps
            attn = attn / attn.sum(dim=-1, keepdim=True)

            updates = torch.einsum('bij,bjd->bid', attn, v)

            slots = self.gru(updates.reshape(-1, self.slot_dim), slots_prev.reshape(-1, self.slot_dim))
            slots = slots.reshape(b, self.num_slots, self.slot_dim)
            slots = slots + self.mlp(self.norm_pre_ff(slots))

        return slots

class TFN_Slot(nn.Module):
    """Baseline D: Slot Attention + Transformer, correctly implemented."""
    def __init__(self, input_dim=8, d_model=256, nhead=8, num_layers=3, dropout=0.1, num_slots=2, slot_dim=128):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.slot_attention = SlotAttention(num_slots, input_dim, slot_dim)
        
        # The TFN's input dimension is now the flattened size of all slots
        transformer_input_dim = num_slots * slot_dim
        self.transformer = TFN(input_dim=transformer_input_dim, d_model=d_model, nhead=nhead, num_layers=num_layers, dropout=dropout)
        
        # This head decodes the TFN's output (a predicted flat slot vector) into a state vector
        self.decoder_mlp = nn.Linear(transformer_input_dim, input_dim)

    def forward(self, src):
        # src shape: (batch, seq_len, 8)
        batch_size, seq_len, _ = src.shape
        
        # 1. & 2. Encode each time step into a flat slot vector
        slots_over_time = []
        for t in range(seq_len):
            # Process one time step at a time
            state_t = src[:, t:t+1, :]
            # Get slots for this time step: (batch, num_slots, slot_dim)
            slots_t = self.slot_attention(state_t)
            # Flatten the slots to create the feature vector for this time step
            flat_slots_t = slots_t.view(batch_size, -1)
            slots_over_time.append(flat_slots_t)
        
        # 3. Create the sequence of slotted states
        transformer_input = torch.stack(slots_over_time, dim=1) # (batch, seq_len, num_slots * slot_dim)
        
        # 4. Pass sequence to the Transformer to predict the next sequence of slotted states
        predicted_slots_seq = self.transformer(transformer_input)
        
        # We only care about the very last prediction, which corresponds to the next time step
        predicted_next_flat_slots = predicted_slots_seq[:, -1, :] # (batch, num_slots * slot_dim)
        
        # 5. Decode the predicted slots into the next state vector
        next_state_pred = self.decoder_mlp(predicted_next_flat_slots) # (batch, 8)
        
        # The training loop expects a sequence-like output, so we unsqueeze to give it a time dimension of 1.
        # This is a bit of a hack to fit the training harness, but it is correct.
        # Let's return the full sequence for consistency with other models.
        
        # Decode all predicted slot sequences for loss calculation
        decoded_sequence = self.decoder_mlp(predicted_slots_seq.view(-1, self.num_slots * self.slot_dim))
        decoded_sequence = decoded_sequence.view(batch_size, seq_len, -1)
        
        return decoded_sequence
